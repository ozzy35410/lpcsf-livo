#include "visual/visual_manager.h"

#include <algorithm>
#include <chrono>
#include <cstdio>  // S27 stage note 001
#include <Eigen/Eigenvalues>  // S29 plan 001
#include <random>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <ros/console.h>

#include <cstdlib>
#include <iomanip>  // U5 stage note 001
#include <thread>  // U5S stage note 001
#include "visual/landmark_search.h"  // U3 stage note 002

namespace
{
constexpr int kImgBufLen = 12;   // ~0.3 s at 40 Hz

double msSince(const std::chrono::steady_clock::time_point &t0)
{
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0).count();
}
}

VisualManager::VisualManager(const VisualParams &p) : prm_(p)
{
  K_ = (cv::Mat_<double>(3, 3) << prm_.intrinsics[0], 0, prm_.intrinsics[2],
        0, prm_.intrinsics[1], prm_.intrinsics[3], 0, 0, 1);
  D_ = cv::Mat(prm_.distortion).clone();

  Eigen::Matrix4d T;
  for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++) T(r, c) = prm_.T_cam_imu[4 * r + c];
  R_cam_imu_ = T.block<3, 3>(0, 0);
  t_cam_imu_ = T.block<3, 1>(0, 3);
  R_imu_cam_ = R_cam_imu_.transpose();
  t_imu_cam_ = -R_imu_cam_ * t_cam_imu_;

  // Deterministic mode: OpenCV's internal parallel_for is the dominant
  // run-to-run variance source (keypoint order feeds retainBest). Process-
  // global, set before the first extraction.
  if (prm_.deterministic_en) cv::setNumThreads(1);

  extractor_ = makeExtractor(prm_);
  if (!extractor_ || !extractor_->ready())
  {
    if (!prm_.fallback_to_orb)
    {
      ROS_FATAL("[visual] extractor '%s' not available in this build and "
                "fallback_to_orb is false.", prm_.extractor.c_str());
      throw std::runtime_error("visual extractor unavailable");
    }
    ROS_WARN("[visual] extractor '%s' not available in this build, falling back to ORB. "
             "(ALIKED requires a VF_WITH_ONNX build; superpoint/rdd are stubs.)",
             prm_.extractor.c_str());
    prm_.extractor = "orb";
    extractor_ = makeExtractor(prm_);
  }

  // Descriptor-distance gate: explicit config wins; otherwise keep the
  // legacy max_hamming semantics for ORB and the extractor default elsewhere.
  if (prm_.max_desc_dist >= 0.0)      desc_gate_ = prm_.max_desc_dist;
  else if (prm_.extractor == "orb")   desc_gate_ = prm_.max_hamming;
  else                                desc_gate_ = extractor_->defaultDescGate();

  // U3 stage note 002: landmark search switch (environment; unset = the Stage 8 voxel scan, no index)
  const char *lm_s = std::getenv("LPCSF_LM_SEARCH");
  const char *lm_c = std::getenv("LPCSF_LM_CHECK");
  const std::string lm_mode = lm_s ? lm_s : "voxel";
  if (lm_mode == "ikdtree") lm_mode_ = 1;
  else if (lm_mode != "voxel") throw std::runtime_error("LPCSF_LM_SEARCH must be voxel or ikdtree");
  lm_check_ = lm_c != nullptr && std::string(lm_c) == "1";
  if (lm_mode_ == 1 || lm_check_) lm_index_.reset(new LandmarkIndex());
  ROS_INFO("[visual] landmark search %s, check %d", lm_mode_ == 1 ? "ikdtree" : "voxel", lm_check_ ? 1 : 0);
  // U5 stage note 001: switches (environment; unset = baseline)
  {
    auto on = [](const char *n) { const char *e = std::getenv(n); return e != nullptr && std::string(e) == "1"; };
    u5_gate_mode_ = on("LPCSF_GATE_MODE") ? 1 : 0;
    u5_lifecycle_ = on("LPCSF_LM_LIFECYCLE");
    u5_log_ = on("LPCSF_U5_LOG");
    ROS_INFO("[visual] U5 gate mode %d, lifecycle %d, log %d", u5_gate_mode_, u5_lifecycle_ ? 1 : 0, u5_log_ ? 1 : 0);
    // U5S stage note 001: image pairing mode and controlled load
    const char *s = std::getenv("LPCSF_IMG_SYNC");
    img_sync_log_ = s != nullptr;
    if (s)
    {
      const std::string m(s);
      if (m == "stamp") img_sync_mode_ = 1;
      else if (m != "arrival") throw std::runtime_error("LPCSF_IMG_SYNC must be arrival or stamp");
    }
    const char *vr = std::getenv("LPCSF_IMG_SYNC_VARIANT");  // U5S stage note 002
    if (vr)
    {
      const std::string v(vr);
      if (v == "past") img_sync_variant_ = 1;
      else if (v == "prev") img_sync_variant_ = 2;
      else if (v == "next") img_sync_variant_ = 3;
      else if (v != "closest") throw std::runtime_error("LPCSF_IMG_SYNC_VARIANT must be closest, past, prev or next");
      ROS_INFO("[visual] U5S image sync variant %s", v.c_str());
    }
    const char *dl = std::getenv("LPCSF_VIS_DELAY_MS");
    vis_delay_ms_ = dl ? std::atoi(dl) : 0;
    ROS_INFO("[visual] U5S image sync %s (log %d), delay %d ms", img_sync_mode_ == 1 ? "stamp" : "arrival", img_sync_log_ ? 1 : 0, vis_delay_ms_);
  }
  // S1 stage note 001: switches (environment; all unset = the u5s3 path)
  {
    auto env = [](const char *n) { const char *e = std::getenv(n); return std::string(e ? e : ""); };
    const std::string it = env("LPCSF_S1_IMGTIME"), dp = env("LPCSF_S1_DEPTH"), rs = env("LPCSF_S1_RESID"),
                      as = env("LPCSF_S1_ASSOC"), eg = env("LPCSF_S1_EDGE");
    if (!it.empty() && it != "1") throw std::runtime_error("LPCSF_S1_IMGTIME must be 1 or unset");
    if (!dp.empty() && dp != "map") throw std::runtime_error("LPCSF_S1_DEPTH must be map or unset");
    if (!rs.empty() && rs != "reproj") throw std::runtime_error("LPCSF_S1_RESID must be reproj or unset");
    if (!as.empty() && as != "proj") throw std::runtime_error("LPCSF_S1_ASSOC must be proj or unset");
    s1_imgtime_ = it == "1";
    s1_depth_map_ = dp == "map";
    s1_reproj_ = rs == "reproj";
    s1_assoc_proj_ = as == "proj";
    if (s1_depth_map_)
    {
      if (eg == "E0") s1_edge_rule_ = 0;
      else if (eg == "E1") s1_edge_rule_ = 1;
      else if (eg == "E2") s1_edge_rule_ = 2;
      else throw std::runtime_error("LPCSF_S1_DEPTH=map needs LPCSF_S1_EDGE=E0|E1|E2 (the S1.0 choice)");
    }
    else if (!eg.empty()) throw std::runtime_error("LPCSF_S1_EDGE is only used with LPCSF_S1_DEPTH=map");
    if (s1_assoc_proj_ && !s1_reproj_) throw std::runtime_error("LPCSF_S1_ASSOC=proj needs LPCSF_S1_RESID=reproj");
    const std::string vo = env("LPCSF_S3_VISONLY");  // S3 stage note 001
    if (!vo.empty() && vo != "1") throw std::runtime_error("LPCSF_S3_VISONLY must be 1 or unset");
    s3_visonly_ = vo == "1";
    if (s3_visonly_ && !s1_reproj_) throw std::runtime_error("LPCSF_S3_VISONLY=1 needs LPCSF_S1_RESID=reproj");
    if (s1Any() && prm_.distortion_model != "equidistant") throw std::runtime_error("S1 arms need the equidistant model");
    s1_cam_.fx = prm_.intrinsics[0]; s1_cam_.fy = prm_.intrinsics[1];
    s1_cam_.cx = prm_.intrinsics[2]; s1_cam_.cy = prm_.intrinsics[3];
    if (prm_.distortion.size() == 4)
    {
      s1_cam_.k1 = prm_.distortion[0]; s1_cam_.k2 = prm_.distortion[1];
      s1_cam_.k3 = prm_.distortion[2]; s1_cam_.k4 = prm_.distortion[3];
    }
    s1_tc_.R_ci = R_cam_imu_;
    s1_tc_.t_ci = t_cam_imu_;
    ROS_INFO("[S1] imgtime %d depth %s edge E%d resid %s assoc %s", s1_imgtime_ ? 1 : 0, s1_depth_map_ ? "map" : "scan",
             s1_edge_rule_, s1_reproj_ ? "reproj" : "3d", s1_assoc_proj_ ? "proj" : "3d");
    ROS_INFO("[S3] visonly %d", s3_visonly_ ? 1 : 0);
  }
  // S29 plan 001: switches (all unset = s27 behaviour)
  {
    const char *rf = std::getenv("LPCSF_S29_REFRESH");
    if (rf && *rf) { if (std::string(rf) != "1") throw std::runtime_error("LPCSF_S29_REFRESH must be 1 or unset"); s29_refresh_ = true; }
    const char *an = std::getenv("LPCSF_S29_ANCHOR");
    if (an && *an) { if (std::string(an) != "plane") throw std::runtime_error("LPCSF_S29_ANCHOR must be plane or unset"); s29_anchor_plane_ = true; }
    const char *rg = std::getenv("LPCSF_S29_REFRESH_GATE");
    if (rg && *rg) { if (std::string(rg) != "1") throw std::runtime_error("LPCSF_S29_REFRESH_GATE must be 1 or unset"); s29_refresh_gate_ = true; }
    const char *sa = std::getenv("LPCSF_S29_ANCHOR_SIGANG");
    if (sa && *sa) { char *e = nullptr; const double v = std::strtod(sa, &e); if (e == sa || *e != '\0' || !(v > 0.0)) throw std::runtime_error("LPCSF_S29_ANCHOR_SIGANG must be a positive number (degrees)"); s29_sig_ang_ = v * M_PI / 180.0; }
    if ((s29_refresh_gate_ && !s29_refresh_) || (s29_sig_ang_ > 0 && !s29_anchor_plane_)) throw std::runtime_error("S29 v2 switches need REFRESH / ANCHOR=plane");
    ROS_INFO("[S29] refresh %d anchor %s refresh_gate %d sigang %.2f deg", s29_refresh_ ? 1 : 0, s29_anchor_plane_ ? "plane" : "point",
             s29_refresh_gate_ ? 1 : 0, s29_sig_ang_ > 0 ? s29_sig_ang_ * 180.0 / M_PI : -1.0);
  }
  // S27 stage note 001: LPCSF_S27_LOG=t_snap:t_from:t_to (absolute), LPCSF_S27_REFPOSE=file "t px py pz qx qy qz qw"
  {
    const char *lg = std::getenv("LPCSF_S27_LOG");
    if (lg && *lg)
    {
      if (std::sscanf(lg, "%lf:%lf:%lf", &s27_t_snap_, &s27_t_from_, &s27_t_to_) != 3)
        throw std::runtime_error("LPCSF_S27_LOG must be t_snap:t_from:t_to");
      const char *rp = std::getenv("LPCSF_S27_REFPOSE");
      if (!rp || !*rp) throw std::runtime_error("LPCSF_S27_LOG needs LPCSF_S27_REFPOSE");
      std::ifstream f(rp);
      if (!f) throw std::runtime_error("LPCSF_S27_REFPOSE: cannot open file");
      double t, px, py, pz, qx, qy, qz, qw;
      while (f >> t >> px >> py >> pz >> qx >> qy >> qz >> qw)
        s27_ref_[std::llround(t * 1e4)] = {Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix(), Eigen::Vector3d(px, py, pz)};
      if (s27_ref_.empty()) throw std::runtime_error("LPCSF_S27_REFPOSE: no poses");
      s27_on_ = true;
      ROS_INFO("[S27] logger: snapshot after %.6f, window %.6f..%.6f, %zu reference poses", s27_t_snap_, s27_t_from_, s27_t_to_, s27_ref_.size());
    }
  }
}

void VisualManager::setIndexLog(const std::string &dir)
{
  if (s27_on_)  // S27 stage note 001
  {
    s27_snap_f_.open(dir + "s27_snap.csv");
    s27_snap_f_ << "gen,kx,ky,kz,px,py,pz,created_scan,created_t,last_matched_scan,last_matched_t,confidence,sigma_x,desc_hash\n";
    s27_feat_f_.open(dir + "s27_feat.csv");
    s27_feat_f_ << "t,pose,feat,u,v,n_snap,snap_gen,snap_d,snap_d2,snap_dist,snap_px_r,snap_bits,snap_alive,n_live,live_gen,live_d,live_d2,"
                   "live_dist,union_gen,union_from_snap,union_bits\n";
    s27_rec_f_.open(dir + "s27_rec.csv");
    s27_rec_f_ << "t,pose,gen,alive,u,v,z_rec,support,z_scan,n_kp3,n_kp8,d1,d2,d1_px,d1_depth,live_matched\n";
    s27_repl_f_.open(dir + "s27_repl.csv");
    s27_repl_f_ << "t,kx,ky,kz,old_gen,new_gen,by_matched,same_conf_higher\n";
  }
  if (s1Any())  // S1 stage note 001: per-frame record
  {
    s1_frame_f_.open(dir + "s1_frame.csv");
    s1_frame_f_ << "scan_end,img_stamp,img_dt_ms,relpose_ok,dR_x_deg,dR_y_deg,dR_z_deg,dR_deg,dp_x,dp_y,dp_z,keypoints,"
                   "cur_depth,map_any,map_used,edge_rej,depth_assoc,map_pts,map_rendered,lm_projected,proj_pairs,"
                   "pre_gate,px_gate_drop,matches,matches_nodepth,med_r_px_prior,ms_depth,ms_assoc,p_kp_cand,p_rej_desc,p_rej_ratio\n";
  }
  if (img_sync_log_)  // U5S stage note 001
  {
    pair_f_.open(dir + "vis_pairing.csv");
    pair_f_ << "scan_end,mode,chosen_stamp,dt_ms,b_stamp,a_stamp,wait_ms,pumps,ready,fallback,out_of_order_total,late_total,buffer,used\n";
  }
  if (u5_log_)  // U5 stage note 001
  {
    u5_gate_f_.open(dir + "u5_gate_events.csv");
    u5_gate_f_ << "time,scan_idx,u,v,cur_reason,gate_reason,cur_best_d,cur_second_d,gate_best_d,gate_second_d,cur_best_dist,"
                  "gate_best_dist,cur_second_dist,gate_second_dist,n_cand,n_gate,cur_age,gate_age,post_res_cur,post_res_gate\n";
    u5_frame_f_.open(dir + "u5_frame_stats.csv");
    u5_frame_f_ << "time,scan_idx,features,with_candidates,cur_accept,gate_accept,gate_only_resid,gate_only_ratio,gate_only_other,"
                   "cur_only,diff_landmark,post_res_med_accepted,post_res_med_gate_only,"
                   "reobs_same,reobs_other,unmatched,"
                   "cur_insert,cur_replace,cur_skip,cur_replace_reobs_self,cur_replace_reobs_otherlm,cur_replace_unmatched,"
                   "cur_replace_active,cur_replace_matched_now,cur_insert_reobs,"
                   "life_insert,life_skip,life_none,replaced_age_mean,replaced_disp_mean,replaced_disp_active_mean,map_size_before\n";
    u5_life_f_.open(dir + "u5_life_events.csv");
    u5_life_f_ << "time,scan_idx,class,age,since_matched,matched_now,disp,conf_old,conf_new\n";
  }
  if (!lm_index_) return;
  lm_stats_.open(dir + "lm_index_stats.csv");
  lm_stats_ << "scan_idx,mode,check,map_size,tree_points,stale_tracked,internal_rebuilds,full_rebuilds,"
               "features_checked,diffs_frame,diffs_total,cons_ok,cons_valid,cons_stale,cons_stale_expected,cons_dups,"
               "cons_missing,gather_voxel_ms,gather_tree_ms,consistency_ms,index_update_ms\n";
  if (lm_check_) lm_diffs_.open(dir + "lm_check_diffs.txt");
}

void VisualManager::lmCheckFeature(const VoxelKey &c, int R, size_t feat)
{
  auto t0 = std::chrono::steady_clock::now();
  lm_search::gatherVoxel(map_, c, R, lm_list_voxel_);
  lm_gather_voxel_ms_ += msSince(t0);
  t0 = std::chrono::steady_clock::now();
  lm_search::gatherTree(*lm_index_, map_, c, R, prm_.voxel_size, lm_hits_, lm_list_check_);
  lm_gather_tree_ms_ += msSince(t0);
  lm_frame_features_++;
  if (lm_search::sameList(lm_list_voxel_, lm_list_check_)) return;
  lm_frame_diffs_++;
  lm_total_diffs_++;
  if (lm_diffs_.is_open() && lm_diffs_written_ < 200)
  {
    lm_diffs_written_++;
    lm_diffs_ << "scan " << scan_idx_ << " feature " << feat << " cube " << c.x << " " << c.y << " " << c.z << "\n voxel";
    for (const auto &e : lm_list_voxel_) lm_diffs_ << " (" << e.first.x << "," << e.first.y << "," << e.first.z << ")";
    lm_diffs_ << "\n tree ";
    for (const auto &e : lm_list_check_) lm_diffs_ << " (" << e.first.x << "," << e.first.y << "," << e.first.z << ")";
    lm_diffs_ << "\n";
  }
}

void VisualManager::lmCheckConsistency()
{
  const auto t0 = std::chrono::steady_clock::now();
  const lm_search::Consistency r = lm_search::checkConsistency<VoxelKey>(*lm_index_, map_, lm_hits_, ++lm_check_stamp_);
  lm_consistency_ms_ = msSince(t0);
  lm_cons_valid_ = r.valid; lm_cons_stale_ = r.stale; lm_cons_dups_ = r.duplicates; lm_cons_missing_ = r.missing;
  lm_cons_stale_expected_ = lm_stale_;
  lm_cons_ok_ = (r.ok && r.stale == lm_stale_) ? 1 : 0;
}

void VisualManager::lmUpdateIndex()
{
  const auto t0 = std::chrono::steady_clock::now();
  lm_index_->flush();
  if (lm_stale_ > (long)map_.size())
  {
    std::vector<LmHit> live;
    live.reserve(map_.size());
    for (const auto &kv : map_)
      live.push_back({{kv.first.x, kv.first.y, kv.first.z}, kv.second.index_gen, (float)kv.second.p_world.x(),
                      (float)kv.second.p_world.y(), (float)kv.second.p_world.z()});
    lm_index_->rebuild(live);
    lm_stale_ = 0;
  }
  lm_index_update_ms_ = msSince(t0);
  if (lm_stats_.is_open())
    lm_stats_ << scan_idx_ << "," << (lm_mode_ == 1 ? "ikdtree" : "voxel") << "," << (lm_check_ ? 1 : 0) << ","
              << map_.size() << "," << lm_index_->size() << "," << lm_stale_ << "," << lm_index_->internalRebuilds() << ","
              << lm_index_->fullRebuilds() << "," << lm_frame_features_ << "," << lm_frame_diffs_ << "," << lm_total_diffs_ << ","
              << lm_cons_ok_ << "," << lm_cons_valid_ << "," << lm_cons_stale_ << "," << lm_cons_stale_expected_ << ","
              << lm_cons_dups_ << "," << lm_cons_missing_ << "," << lm_gather_voxel_ms_ << "," << lm_gather_tree_ms_ << ","
              << lm_consistency_ms_ << "," << lm_index_update_ms_ << "\n";
}

void VisualManager::setLidarExtrinsic(const Eigen::Matrix3d &R_imu_lidar,
                                      const Eigen::Vector3d &t_imu_lidar)
{
  R_cl_ = R_cam_imu_ * R_imu_lidar;
  t_cl_ = R_cam_imu_ * t_imu_lidar + t_cam_imu_;
  R_il_ = R_imu_lidar;  // S1 stage note 001
  t_il_ = t_imu_lidar;
  s1_Rcl_ = R_cl_;
  s1_tcl_ = t_cl_;
}

void VisualManager::addImage(const cv::Mat &gray, double stamp)
{
  std::lock_guard<std::mutex> lk(img_mtx_);
  if (img_sync_mode_ == 1)  // U5S: keep the buffer in stamp order; count out-of-order and late images
  {
    const double s = stamp + prm_.cam_time_offset;
    auto pos = img_buf_.end();
    while (pos != img_buf_.begin() && std::prev(pos)->first > s) --pos;
    if (pos != img_buf_.end()) img_out_of_order_++;
    if (s < img_last_bound_ || s <= img_last_decided_) img_late_++;  // a candidate for a scan already decided
    img_buf_.emplace(pos, s, gray);
  }
  else
    img_buf_.emplace_back(stamp + prm_.cam_time_offset, gray);
  if (img_sync_mode_ == 1)  // U5S v2: prune by time, never an image that a later scan may still need
  {
    while (!img_buf_.empty() && (img_buf_.front().first < img_last_decided_ - prm_.max_img_dt || img_buf_.size() > 400))
      img_buf_.pop_front();
    return;
  }
  while ((int)img_buf_.size() > kImgBufLen) img_buf_.pop_front();
}

bool VisualManager::getClosestImage(double stamp, cv::Mat &img, double &img_stamp)
{
  std::lock_guard<std::mutex> lk(img_mtx_);
  double best_dt = 1e9;
  for (const auto &e : img_buf_)
  {
    double dt = fabs(e.first - stamp);
    if (dt < best_dt) { best_dt = dt; img = e.second; img_stamp = e.first; }
  }
  return best_dt <= prm_.max_img_dt;
}

// U5S stage note 001: mode 1 pairs by stamp and waits (pumping callbacks) until an image after T has arrived or 0.5 s
// pass; mode 0 is the baseline choice among the buffered images (as getClosestImage), with the log only.
bool VisualManager::selectImage(double T, cv::Mat &img, double &img_stamp)
{
  const auto t0 = std::chrono::steady_clock::now();
  int pumps = 0;
  bool fallback = false, found = false;
  img_sync::Pick p;
  double b_st = -1.0, a_st = -1.0;
  size_t nbuf = 0;
  std::vector<double> st;
  while (true)
  {
    {
      std::lock_guard<std::mutex> lk(img_mtx_);
      st.clear();
      for (const auto &e : img_buf_) st.push_back(e.first);
      nbuf = st.size();
      p = img_sync::pick(st, T);
      if (img_sync_mode_ == 1 && img_sync_variant_ != 0)  // U5S stage note 002: a real frame chosen by the variant
      {
        bool rdy = false;
        const int j = img_sync::variantIndex(p, (int)st.size(), img_sync_variant_, rdy);
        p.chosen = j;
        p.ready = rdy;
      }
      if (img_sync_mode_ == 0)
      {
        double best = 1e9;
        int bi = -1;
        for (int i = 0; i < (int)st.size(); i++)
        {
          const double d = std::fabs(st[i] - T);
          if (d < best) { best = d; bi = i; }
        }
        p.chosen = bi;
        p.ready = true;
      }
      if (p.ready || !pump_ || msSince(t0) > 500.0)
      {
        fallback = !p.ready;
        b_st = p.b >= 0 ? st[p.b] : -1.0;
        a_st = p.a >= 0 ? st[p.a] : -1.0;
        if (p.chosen >= 0) { img = img_buf_[p.chosen].second; img_stamp = st[p.chosen]; found = true; }
        break;
      }
    }
    pump_();
    pumps++;
  }
  if (img_sync_mode_ == 1)
  {
    img_last_decided_ = T;
    img_last_bound_ = a_st >= 0.0 ? a_st : T;
    if (fallback) img_fallbacks_++;
  }
  const double dt = found ? img_stamp - T : 0.0;
  const bool ok = found && std::fabs(dt) <= prm_.max_img_dt;
  if (pair_f_.is_open())
    pair_f_ << std::fixed << std::setprecision(6) << T << "," << img_sync_mode_ << "," << (found ? img_stamp : -1.0) << ","
            << std::setprecision(3) << dt * 1000.0 << "," << std::setprecision(6) << b_st << "," << a_st << ","
            << std::setprecision(3) << msSince(t0) << "," << pumps << "," << (p.ready ? 1 : 0) << "," << (fallback ? 1 : 0) << ","
            << img_out_of_order_ << "," << img_late_ << "," << nbuf << "," << (ok ? 1 : 0) << "\n";
  return ok;
}

VisualManager::VoxelKey VisualManager::toKey(const Eigen::Vector3d &p) const
{
  return {(int)std::floor(p.x() / prm_.voxel_size),
          (int)std::floor(p.y() / prm_.voxel_size),
          (int)std::floor(p.z() / prm_.voxel_size)};
}

void VisualManager::projectScanDepth(const PointCloudXYZI::Ptr &scan,
                                     std::vector<cv::Point2f> &px,
                                     std::vector<Eigen::Vector3d> &p_cam)
{
  // LiDAR frame -> camera frame: p_c = R_cam_imu * (R_imu_lidar p_l + t_imu_lidar) + t_cam_imu.
  // The scan FAST-LIO hands us is in the LiDAR frame; the caller pre-composed
  // T_cam_lidar into R_cl_/t_cl_ terms here via the IMU chain.
  px.clear();
  p_cam.clear();
  std::vector<cv::Point3f> pts;
  pts.reserve(scan->size());
  std::vector<Eigen::Vector3d> cams;
  cams.reserve(scan->size());
  for (const auto &pt : scan->points)
  {
    Eigen::Vector3d p_l(pt.x, pt.y, pt.z);
    Eigen::Vector3d p_c = s1_Rcl_ * p_l + s1_tcl_;  // S1: = R_cl_ * p_l + t_cl_ unless arm T
    if (p_c.z() < prm_.depth_min || p_c.z() > prm_.depth_max) continue;
    // keep only points roughly inside the (fisheye) FOV cone to avoid
    // projecting points from behind/side
    if (p_c.z() < 0.25 * p_c.head<2>().norm()) continue;
    pts.emplace_back((float)p_c.x(), (float)p_c.y(), (float)p_c.z());
    cams.push_back(p_c);
  }
  if (pts.empty()) return;

  std::vector<cv::Point2f> proj;
  cv::Vec3d rvec(0, 0, 0), tvec(0, 0, 0);
  if (prm_.distortion_model == "equidistant")
    cv::fisheye::projectPoints(pts, proj, rvec, tvec, K_, D_);
  else
    cv::projectPoints(pts, rvec, tvec, K_, D_, proj);

  for (size_t i = 0; i < proj.size(); i++)
  {
    if (proj[i].x < 0 || proj[i].y < 0 || proj[i].x >= prm_.img_width || proj[i].y >= prm_.img_height)
      continue;
    px.push_back(proj[i]);
    p_cam.push_back(cams[i]);
  }
}

double VisualManager::computeSigma(float planarity, float confidence) const
{
  double f = 1.0 + prm_.lambda_planarity * (1.0 - planarity) +
             prm_.lambda_confidence * (1.0 - confidence);
  return prm_.sigma_base * f;
}

bool VisualManager::prepareFrame(double scan_end_time,
                                 const PointCloudXYZI::Ptr &scan_lidar_frame,
                                 const Eigen::Matrix3d &R_wb_prior,
                                 const Eigen::Vector3d &t_wb_prior,
                                 std::vector<VisualMatch> &matches)
{
  // S1 stage note 001: the u5s3 body is prepareFrameImpl; with any S1 switch set, one s1_frame.csv row per call
  s1_frame_valid_ = false;
  s1_img_stamp_ = -1.0;
  s1_relpose_ok_ = 0;
  s1_n_kp_ = s1_n_cur_ = s1_n_map_any_ = s1_n_map_used_ = s1_n_edge_rej_ = s1_n_render_ = 0;
  s1_n_lm_proj_ = s1_n_pairs_ = s1_n_pre_gate_ = s1_n_px_gate_ = s1_n_nodepth_ = 0;
  s1_med_r_px_ = -1.0;
  s1_ms_depth_ = s1_ms_assoc_ = 0.0;
  const bool ok = prepareFrameImpl(scan_end_time, scan_lidar_frame, R_wb_prior, t_wb_prior, matches);
  if (s1Any()) s1WriteFrame(scan_end_time);
  return ok;
}

bool VisualManager::prepareFrameImpl(double scan_end_time,
                                     const PointCloudXYZI::Ptr &scan_lidar_frame,
                                     const Eigen::Matrix3d &R_wb_prior,
                                     const Eigen::Vector3d &t_wb_prior,
                                     std::vector<VisualMatch> &matches)
{
  matches.clear();
  cur_feats_.clear();
  stat_num_features_ = stat_num_assoc_ = stat_num_matches_ = stat_num_inliers_ = 0;
  stat_prep_ms_ = stat_extract_ms_ = stat_assoc_ms_ = stat_match_ms_ = 0.0;
  scan_idx_++;
  s29_frame_visonly_ = s3_force_proj_;  // S29: this frame is a visual-only (LiDAR-skipped) frame
  s29_pending_.clear();
  if (s27_on_)  // S27 stage note 001: frame times; the snapshot is the store before this frame's matching
  {
    if ((int)s27_frame_t_.size() <= scan_idx_) s27_frame_t_.resize(scan_idx_ + 1, -1.0);
    s27_frame_t_[scan_idx_] = scan_end_time;
    s27_cur_t_ = scan_end_time;
    if (!s27_snapped_ && scan_end_time > s27_t_snap_) s27Snapshot(scan_end_time);
  }
  stat_rej_radius_ = stat_rej_desc_ = stat_rej_ratio_ = stat_rej_resid_ = 0;
  stat_age_mean_ = 0.0;
  reject_diag_.clear();
  lm_frame_features_ = lm_frame_diffs_ = 0;  // U3 stage note 002
  u5_t_ = scan_end_time;  // U5 stage note 001
  u5_events_.clear();
  u5_acc_.clear();
  u5_matched_.clear();
  u5_match_key_.clear();
  u5_n_cand_feats_ = u5_cur_acc_ = u5_gate_acc_ = u5_gate_only_resid_ = u5_gate_only_ratio_ = u5_gate_only_other_ = 0;
  u5_cur_only_ = u5_diff_lm_ = 0;
  lm_gather_voxel_ms_ = lm_gather_tree_ms_ = lm_consistency_ms_ = 0.0;
  lm_cons_ok_ = -1;
  stat_reloc_cands_ = stat_reloc_consensus_ = 0;
  stat_reloc_accept_ = false;
  stat_reloc_tnorm_ = stat_reloc_yaw_deg_ = 0.0;
  stat_reloc_confirm_ = 0;
  stat_anchor_retired_ = 0;
  if (pend_valid_ && ++pend_age_ > prm_.reloc_confirm_max_gap) pend_valid_ = false;
  const auto t_prep0 = std::chrono::steady_clock::now();

  // Re-acquisition gate state machine (inert when disabled: gate_scale_ stays 1)
  if (prm_.reacq_enable)
  {
    const bool lidar_starved = (lidar_budget_ >= 0 && lidar_budget_ < prm_.reacq_eff_thresh);
    const bool visual_lost = (ema_inliers_ >= 0.0 && ema_inliers_ < prm_.reacq_min_inliers &&
                              map_.size() > (size_t)prm_.reacq_min_map);
    if (lidar_starved || visual_lost)
    {
      const double max_scale = prm_.reacq_max_gate / prm_.match_search_radius;
      gate_scale_ = std::min(gate_scale_ * prm_.reacq_gate_scale, max_scale);
      reacq_hold_ = prm_.reacq_decay_frames;
    }
    else if (reacq_hold_ > 0)
    {
      reacq_hold_--;
    }
    else
    {
      gate_scale_ = std::max(1.0, gate_scale_ * 0.8);
      if (gate_scale_ < 1.01) gate_scale_ = 1.0;
    }
  }

  cv::Mat img;
  double img_stamp;
  if (vis_delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(vis_delay_ms_));  // U5S controlled load
  if (!(img_sync_log_ || img_sync_mode_ == 1 ? selectImage(scan_end_time, img, img_stamp)
                                             : getClosestImage(scan_end_time, img, img_stamp))) return false;
  last_img_stamp_ = img_stamp;

  // S1 stage note 001 (arm T): image-time IMU pose in the scan-end body frame, from the propagated IMU states
  s1_img_stamp_ = img_stamp;
  s1_tc_.R_d.setIdentity();
  s1_tc_.p_d.setZero();
  if (s1_imgtime_)
  {
    Eigen::Matrix3d Rd;
    Eigen::Vector3d pd;
    if (s1_rel_pose_fn_ && s1_rel_pose_fn_(img_stamp, Rd, pd))
    {
      s1_tc_.R_d = Rd;
      s1_tc_.p_d = pd;
      s1_relpose_ok_ = 1;
    }
    const Eigen::Matrix3d A = R_cam_imu_ * s1_tc_.R_d.transpose();  // p_c = R_ci R_d^T (R_il p_l + t_il - p_d) + t_ci
    s1_Rcl_ = A * R_il_;
    s1_tcl_ = A * (t_il_ - s1_tc_.p_d) + t_cam_imu_;
  }
  s1_frame_valid_ = true;

  // 1) keypoints + descriptors
  std::vector<cv::KeyPoint> kps;
  cv::Mat descs;
  const auto t_ext0 = std::chrono::steady_clock::now();
  extractor_->setImageStamp(img_stamp);   // Stage 4: no-op for live extractors
  extractor_->extract(img, kps, descs);   // responses arrive normalized to [0,1]
  stat_extract_ms_ = msSince(t_ext0);
  stat_num_features_ = (int)kps.size();
  s1_n_kp_ = (int)kps.size();
  if (kps.empty()) { stat_prep_ms_ = msSince(t_prep0); return false; }

  // 2) LiDAR depth: project the scan into the image, hash by pixel grid cell
  const auto t_assoc0 = std::chrono::steady_clock::now();
  std::vector<cv::Point2f> lpx;
  std::vector<Eigen::Vector3d> lp_cam;
  projectScanDepth(scan_lidar_frame, lpx, lp_cam);
  // S1: with map depth (D) or projection association (P) an empty scan projection does not end the frame
  if (lpx.empty() && !s1_depth_map_ && !projAssocNow()) { stat_prep_ms_ = msSince(t_prep0); return false; }

  const int cell = std::max(2, (int)std::ceil(prm_.depth_assoc_radius_px));
  const int gw = prm_.img_width / cell + 2, gh = prm_.img_height / cell + 2;
  std::vector<std::vector<int>> grid(gw * gh);
  for (size_t i = 0; i < lpx.size(); i++)
    grid[(int)(lpx[i].y / cell) * gw + (int)(lpx[i].x / cell)].push_back(i);

  // 3) undistort keypoints to normalized rays
  std::vector<cv::Point2f> kp_px(kps.size()), kp_norm;
  for (size_t i = 0; i < kps.size(); i++) kp_px[i] = kps[i].pt;
  if (prm_.distortion_model == "equidistant")
    cv::fisheye::undistortPoints(kp_px, kp_norm, K_, D_);
  else
    cv::undistortPoints(kp_px, kp_norm, K_, D_);

  // 4) associate depth (nearest projected LiDAR point in a radius; occlusion
  //    handled by taking the smallest depth among the near-candidates)
  std::vector<char> kp_assoc(kps.size(), 0);
  const double r2 = prm_.depth_assoc_radius_px * prm_.depth_assoc_radius_px;
  // S1 stage note 001 (arm D): the local map rendered into the camera at the image time with the prior pose
  std::vector<cv::Point2f> mpx;
  std::vector<double> mz;
  std::vector<std::vector<int>> mgrid;
  if (s1_depth_map_)
  {
    const auto t_d0 = std::chrono::steady_clock::now();
    const Eigen::Matrix3d A = s1_tc_.R_ci * s1_tc_.R_d.transpose() * R_wb_prior.transpose();
    const Eigen::Vector3d b = s1_tc_.R_ci * (s1_tc_.R_d.transpose() * (-(R_wb_prior.transpose() * t_wb_prior) - s1_tc_.p_d)) + s1_tc_.t_ci;
    mpx.reserve(s1_map_.size());
    mz.reserve(s1_map_.size());
    for (const auto &kv : s1_map_)
    {
      const Eigen::Vector3d pc = A * kv.second.p + b;
      if (pc.z() < prm_.depth_min || pc.z() > prm_.depth_max) continue;
      if (pc.z() < 0.25 * pc.head<2>().norm()) continue;  // the fork's view cone (projectScanDepth)
      Eigen::Vector2d uv;
      if (!s1_cam_.project(pc, uv)) continue;
      if (uv.x() < 0 || uv.y() < 0 || uv.x() >= prm_.img_width || uv.y() >= prm_.img_height) continue;
      mpx.emplace_back((float)uv.x(), (float)uv.y());
      mz.push_back(pc.z());
    }
    s1_n_render_ = (int)mpx.size();
    mgrid.assign(gw * gh, std::vector<int>());
    for (size_t j = 0; j < mpx.size(); j++)
      mgrid[(int)(mpx[j].y / cell) * gw + (int)(mpx[j].x / cell)].push_back((int)j);
    s1_ms_depth_ = msSince(t_d0);
  }
  std::vector<int> kp_feat(kps.size(), -1);  // S1 (arm P): index of the keypoint in cur_feats_, -1 without depth
  for (size_t i = 0; i < kps.size(); i++)
  {
    const cv::Point2f &uv = kps[i].pt;
    int cx = (int)(uv.x / cell), cy = (int)(uv.y / cell);
    double best_depth = -1.0;
    double best_d2 = r2;
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++)
      {
        int gx = cx + dx, gy = cy + dy;
        if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
        for (int idx : grid[gy * gw + gx])
        {
          double du = lpx[idx].x - uv.x, dv = lpx[idx].y - uv.y;
          double d2 = du * du + dv * dv;
          if (d2 > r2) continue;
          // prefer nearest in pixel space, but guard against occlusion edges:
          // among candidates within the radius keep the smallest depth if the
          // depth gap is large (> 0.5 m), else the pixel-nearest.
          double z = lp_cam[idx].z();
          if (best_depth < 0 || (z < best_depth - 0.5) || (d2 < best_d2 && z < best_depth + 0.5))
          {
            best_d2 = d2;
            best_depth = z;
          }
        }
      }
    // S1 stage note 001 (arm D): without a current-scan depth, the map depth by the same rule, unless the edge rule
    // rejects it (spread = max - min depth of the map points within the radius)
    if (s1_depth_map_)
    {
      double m_depth = -1.0, m_best_d2 = r2, z_lo = 1e300, z_hi = -1e300;
      bool any = false;
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
          int gx = cx + dx, gy = cy + dy;
          if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
          for (int idx : mgrid[gy * gw + gx])
          {
            double du = mpx[idx].x - uv.x, dv = mpx[idx].y - uv.y;
            double d2 = du * du + dv * dv;
            if (d2 > r2) continue;
            const double z = mz[idx];
            any = true;
            z_lo = std::min(z_lo, z);
            z_hi = std::max(z_hi, z);
            if (m_depth < 0 || (z < m_depth - 0.5) || (d2 < m_best_d2 && z < m_depth + 0.5))
            {
              m_best_d2 = d2;
              m_depth = z;
            }
          }
        }
      if (any) s1_n_map_any_++;
      if (best_depth > 0) s1_n_cur_++;
      else if (any)
      {
        const double spread = z_hi - z_lo;
        const bool edge = (s1_edge_rule_ == 1 && spread > 0.5) ||
                          (s1_edge_rule_ == 2 && spread > std::max(0.2, 0.1 * m_depth));
        if (edge) s1_n_edge_rej_++;
        else { best_depth = m_depth; s1_n_map_used_++; }
      }
    }
    else if (best_depth > 0) s1_n_cur_++;
    if (best_depth <= 0) continue;

    // back-project: ray (x, y, 1) scaled to the LiDAR z-depth
    Eigen::Vector3d p_c(kp_norm[i].x * best_depth, kp_norm[i].y * best_depth, best_depth);
    Eigen::Vector3d p_b = R_imu_cam_ * p_c + t_imu_cam_;
    if (s1_imgtime_) p_b = s1_tc_.R_d * p_b + s1_tc_.p_d;  // S1 (arm T): image-time body frame -> scan-end body frame

    VisualFeatureFrame f;
    f.p_body = p_b;
    f.desc = descs.row((int)i).clone();
    f.confidence = kps[i].response;
    f.uv = uv;
    kp_feat[i] = (int)cur_feats_.size();  // S1 (arm P)
    cur_feats_.push_back(f);
    kp_assoc[i] = 1;
  }
  // S10 stage note 001: on a visual-only frame, keypoints without depth are anchored to LiDAR map points projected at
  // the prior pose (image time); same pixel radius and occlusion rule as the scan depth; the landmark takes the point
  s10_n_map_feats_ = 0;
  s10_n_map_in_ = (int)s10_map_pts_.size();
  s10_n_map_proj_ = 0;
  s10_n_map_vis_ = 0;
  if (!s10_map_pts_.empty())
  {
    std::vector<cv::Point2f> qpx;
    std::vector<double> qz;
    std::vector<int> qi;
    for (size_t j = 0; j < s10_map_pts_.size(); j++)
    {
      const Eigen::Vector3d xc = s1_tc_.toCamera(s10_map_pts_[j], R_wb_prior, t_wb_prior);
      if (!(xc.z() > prm_.depth_min) || xc.z() > prm_.depth_max) continue;
      if (xc.z() < 0.25 * xc.head<2>().norm()) continue;
      Eigen::Vector2d uvp;
      if (!s1_cam_.project(xc, uvp)) continue;
      if (uvp.x() < 0 || uvp.y() < 0 || uvp.x() >= prm_.img_width || uvp.y() >= prm_.img_height) continue;
      qpx.emplace_back((float)uvp.x(), (float)uvp.y());
      qz.push_back(xc.z());
      qi.push_back((int)j);
    }
    s10_n_map_proj_ = (int)qpx.size();
    // S10-001: visibility. The map holds points behind walls; keep a point only if its depth is within 0.3 m of the
    // smallest depth projected into the 3x3 neighbourhood of its 16-px cell (a coarse z-buffer)
    {
      const int zc = s29_anchor_plane_ ? 8 : 16, zw = prm_.img_width / zc + 2, zh = prm_.img_height / zc + 2;  // S29: finer
      std::vector<double> zmin(zw * zh, 1e9);
      for (size_t j = 0; j < qpx.size(); j++)
      {
        double &z = zmin[(int)(qpx[j].y / zc) * zw + (int)(qpx[j].x / zc)];
        z = std::min(z, qz[j]);
      }
      std::vector<cv::Point2f> vpx;
      std::vector<double> vz;
      std::vector<int> vi;
      for (size_t j = 0; j < qpx.size(); j++)
      {
        const int cx = (int)(qpx[j].x / zc), cy = (int)(qpx[j].y / zc);
        double zn = 1e9;
        const int zr = s29_anchor_plane_ ? 0 : 1;  // S29: the point's own cell
        for (int dy = -zr; dy <= zr; dy++)
          for (int dx = -zr; dx <= zr; dx++)
          {
            const int gx = cx + dx, gy = cy + dy;
            if (gx < 0 || gy < 0 || gx >= zw || gy >= zh) continue;
            zn = std::min(zn, zmin[gy * zw + gx]);
          }
        if (qz[j] > zn + (s29_anchor_plane_ ? std::max(0.3, 0.08 * zn) : 0.3)) continue;
        vpx.push_back(qpx[j]);
        vz.push_back(qz[j]);
        vi.push_back(qi[j]);
      }
      qpx.swap(vpx);
      qz.swap(vz);
      qi.swap(vi);
      s10_n_map_vis_ = (int)qpx.size();
    }
    std::vector<std::vector<int>> qgrid(gw * gh);
    for (size_t j = 0; j < qpx.size(); j++) qgrid[(int)(qpx[j].y / cell) * gw + (int)(qpx[j].x / cell)].push_back((int)j);
    for (size_t i = 0; i < kps.size(); i++)
    {
      if (kp_feat[i] >= 0) continue;
      const cv::Point2f &uv = kps[i].pt;
      const int cx = (int)(uv.x / cell), cy = (int)(uv.y / cell);
      int best = -1;
      const double ra2 = s29_anchor_plane_ ? 225.0 : r2;  // S29: 15-px seed radius (the plane fit decides the point)
      const int rc0 = s29_anchor_plane_ ? (int)std::ceil(15.0 / cell) : 1;
      double best_z = -1.0, best_d2 = ra2;
      for (int dy = -rc0; dy <= rc0; dy++)
        for (int dx = -rc0; dx <= rc0; dx++)
        {
          const int gx = cx + dx, gy = cy + dy;
          if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
          for (int j : qgrid[gy * gw + gx])
          {
            const double du = qpx[j].x - uv.x, dv = qpx[j].y - uv.y, d2 = du * du + dv * dv;
            if (d2 > ra2) continue;
            const double z = qz[j];
            if (best < 0 || (z < best_z - 0.5) || (d2 < best_d2 && z < best_z + 0.5)) { best = j; best_z = z; best_d2 = d2; }
          }
        }
      if (best < 0) continue;
      Eigen::Vector3d anchor = s10_map_pts_[qi[best]];
      double anchor_sx = -1.0;  // S29 v2
      if (s29_anchor_plane_)
      {
        // S29: front-layer visible map points within 0.4 m (3D) of the keypoint's nearest visible map point, searched in
        //      the pixel radius that 0.4 m spans at that depth; plane by PCA; intersect the keypoint ray
        std::vector<Eigen::Vector3d> pts;
        const Eigen::Vector3d pb = s10_map_pts_[qi[best]];
        const double rpx = s1_cam_.fx * 0.4 / std::max(best_z, prm_.depth_min) + 2.0;
        const int rc = (int)std::ceil(rpx / cell);
        for (int dy = -rc; dy <= rc; dy++)
          for (int dx = -rc; dx <= rc; dx++)
          {
            const int gx = cx + dx, gy = cy + dy;
            if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
            for (int j : qgrid[gy * gw + gx])
              if ((s10_map_pts_[qi[j]] - pb).norm() <= 0.4) pts.push_back(s10_map_pts_[qi[j]]);
          }
        bool ok = pts.size() >= 5;
        if (ok)
        {
          Eigen::Vector3d c = Eigen::Vector3d::Zero();
          for (const auto &p : pts) c += p;
          c /= (double)pts.size();
          Eigen::Matrix3d Cv = Eigen::Matrix3d::Zero();
          for (const auto &p : pts) Cv += (p - c) * (p - c).transpose();
          Cv /= (double)pts.size();
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Cv);
          const Eigen::Vector3d ev = es.eigenvalues();  // ascending
          const Eigen::Vector3d n = es.eigenvectors().col(0);
          // ray of the keypoint in the world at the image time (inverse of ImageTimeCamera::toCamera)
          const Eigen::Matrix3d Aci = s1_tc_.R_ci * s1_tc_.R_d.transpose();
          const Eigen::Vector3d C = t_wb_prior + R_wb_prior * (s1_tc_.p_d - Aci.transpose() * s1_tc_.t_ci);
          const Eigen::Vector3d dcam(kp_norm[i].x, kp_norm[i].y, 1.0);
          const Eigen::Vector3d d = (R_wb_prior * (Aci.transpose() * dcam)).normalized();
          const double nd = n.dot(d);
          ok = std::sqrt(std::max(ev(0), 0.0)) <= 0.05 && std::sqrt(std::max(ev(1), 0.0)) >= 0.05 && std::fabs(nd) >= 0.3;
          if (ok)
          {
            const double sr = n.dot(c - C) / nd;
            const Eigen::Vector3d P = C + sr * d;
            ok = sr > prm_.depth_min && (P - c).norm() <= 0.4;
            if (ok) anchor = P;
            if (ok && s29_sig_ang_ > 0)  // S29 v2: allowance for the pose's attitude error, which slides the point along the plane
              anchor_sx = std::sqrt(s10_sigx_ * s10_sigx_ + std::pow(sr * s29_sig_ang_ / std::max(std::fabs(nd), 0.3), 2));
          }
        }
        if (!ok) { s29_n_plane_fail_++; continue; }
        s29_n_plane_ok_++;
      }
      VisualFeatureFrame f;
      f.has_world = true;
      f.p_world_fixed = anchor;
      f.s29_sx = anchor_sx;  // S29 v2 (-1: S10's fixed sigma_x)
      f.p_body = R_wb_prior.transpose() * (f.p_world_fixed - t_wb_prior);
      f.desc = descs.row((int)i).clone();
      f.confidence = kps[i].response;
      f.uv = uv;
      kp_feat[i] = (int)cur_feats_.size();
      cur_feats_.push_back(f);
      kp_assoc[i] = 1;
      s10_n_map_feats_++;
    }
    s10_map_pts_.clear();
  }
  stat_num_assoc_ = (int)cur_feats_.size();
  stat_assoc_ms_ = msSince(t_assoc0);

  // 5) match current features against the map around the predicted positions.
  //    Under re-acquisition (gate_scale_ > 1) the search radius and residual
  //    gate are inflated; the voxel-neighborhood search grows cubically with
  //    radius, so the inflated path uses a linear scan over the map instead
  //    (bounded by map size, transient, visible in match_ms).
  const auto t_match0 = std::chrono::steady_clock::now();
  const bool reacq_wide = (gate_scale_ > 1.01);
  const double gate_radius = prm_.match_search_radius * gate_scale_;
  const double gate_residual = prm_.max_residual * gate_scale_;
  const float sigma_inflate = reacq_wide ? (float)std::sqrt(gate_scale_) : 1.0f;
  std::vector<char> inlier_flag(cur_feats_.size(), 0);
  u5_matched_.assign(cur_feats_.size(), 0);  // U5 stage note 001
  u5_match_key_.assign(cur_feats_.size(), VoxelKey{0, 0, 0});

  // Verified relocalization: under sustained starvation (hysteresis), replace
  // this frame's matching with candidate retrieval + 3D-3D RANSAC; the frame
  // emits either a verified consensus or nothing (abstention).
  bool reloc_frame = false;
  if (prm_.reloc_enable)
  {
    const bool starved =
        (lidar_budget_ >= 0 && lidar_budget_ < prm_.reloc_eff_thresh) ||
        (ema_inliers_ >= 0.0 && ema_inliers_ < prm_.reloc_min_inliers &&
         map_.size() > (size_t)prm_.reacq_min_map);
    reloc_starved_count_ = starved ? reloc_starved_count_ + 1 : 0;
    reloc_active_ = (reloc_starved_count_ >= prm_.reloc_trigger_frames);
    if (!reloc_active_) reloc_cooldown_ = 0;
    reloc_frame = reloc_active_;
  }

  if (lm_check_) lmCheckConsistency();  // U3 stage note 002 (read-only)

  if (reloc_frame)
  {
    if (reloc_cooldown_ > 0)
      reloc_cooldown_--;                          // abstain quietly between attempts
    else
    {
      stat_reloc_accept_ = tryRelocalize(R_wb_prior, t_wb_prior, matches);
      reloc_cooldown_ = prm_.reloc_cooldown_frames;
    }
  }
  else if (projAssocNow() && !map_.empty())
  {
    // S1 stage note 001 (arm P): association by projection. Landmarks within 30 m of the camera at the image time
    // (prior pose) are projected; a keypoint's candidates are the landmarks within 8 px; best descriptor with the
    // usual gate and ratio test among the candidates; one-to-one, smallest distance first. No depth needed.
    const auto t_p0 = std::chrono::steady_clock::now();
    const double Wd = prm_.img_width, Hd = prm_.img_height;
    std::vector<const VisualFeatureMapPt *> lms;
    std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> luv;
    for (const auto &kv : map_)
    {
      const Eigen::Vector3d xc = s1_tc_.toCamera(kv.second.p_world, R_wb_prior, t_wb_prior);
      if (!(xc.z() > prm_.depth_min) || xc.norm() > 30.0) continue;
      Eigen::Vector2d uvp;
      if (!s1_cam_.project(xc, uvp)) continue;
      if (uvp.x() < 0 || uvp.y() < 0 || uvp.x() >= Wd || uvp.y() >= Hd) continue;
      lms.push_back(&kv.second);
      luv.push_back(uvp);
    }
    s1_n_lm_proj_ = (int)lms.size();
    s10_n_kp_cand_ = s10_n_rej_desc_ = s10_n_rej_ratio_ = 0;  // S10-001 diagnostics
    const int pc = 8;
    const double pr2 = 8.0 * 8.0;
    const int pgw = prm_.img_width / pc + 2, pgh = prm_.img_height / pc + 2;
    std::vector<std::vector<int>> pgrid(pgw * pgh);
    for (size_t j = 0; j < lms.size(); j++) pgrid[(int)(luv[j].y() / pc) * pgw + (int)(luv[j].x() / pc)].push_back((int)j);
    struct S1Pair { double d; int kp; int lm; };
    std::vector<S1Pair> pairs;
    for (size_t i = 0; i < kps.size(); i++)
    {
      const double ux = kps[i].pt.x, vy = kps[i].pt.y;
      const int cx = (int)(ux / pc), cy = (int)(vy / pc);
      const VisualFeatureMapPt *best = nullptr, *second = nullptr;
      int bj = -1;
      double bd = 1e9, sd = 1e9;
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
          const int gx = cx + dx, gy = cy + dy;
          if (gx < 0 || gy < 0 || gx >= pgw || gy >= pgh) continue;
          for (int j : pgrid[gy * pgw + gx])
          {
            const double du = luv[j].x() - ux, dv = luv[j].y() - vy;
            if (du * du + dv * dv > pr2) continue;
            const double d = cv::norm(descs.row((int)i), lms[j]->desc, extractor_->normType());
            if (d < bd) { sd = bd; second = best; bd = d; best = lms[j]; bj = j; }
            else if (d < sd) { sd = d; second = lms[j]; }
          }
        }
      if (!best) continue;
      s10_n_kp_cand_++;  // S10-001 diagnostics
      if (bd > desc_gate_) { stat_rej_desc_++; s10_n_rej_desc_++; continue; }
      if (second && bd > prm_.ratio_thresh * sd) { stat_rej_ratio_++; s10_n_rej_ratio_++; continue; }
      pairs.push_back({bd, (int)i, bj});
    }
    s1_n_pairs_ = (int)pairs.size();
    std::sort(pairs.begin(), pairs.end(), [](const S1Pair &a, const S1Pair &b) {
      if (a.d != b.d) return a.d < b.d;
      if (a.kp != b.kp) return a.kp < b.kp;
      return a.lm < b.lm;
    });
    std::vector<char> used_kp(kps.size(), 0), used_lm(lms.size(), 0);
    for (const auto &pr : pairs)
    {
      if (used_kp[pr.kp] || used_lm[pr.lm]) continue;
      used_kp[pr.kp] = 1;
      used_lm[pr.lm] = 1;
      stat_num_matches_++;
      const VisualFeatureMapPt *lm = lms[pr.lm];
      const int fi = kp_feat[pr.kp];
      if (fi >= 0 && cur_feats_[fi].has_world) cur_feats_[fi].s10_skip = true;  // S10-001: no duplicate of a tracked feature
      VisualMatch m;
      m.p_world = lm->p_world;
      m.s8_sigma_x = lm->sigma_x;  // S8
      m.uv = kps[pr.kp].pt;
      m.s1_uv = Eigen::Vector2d(m.uv.x, m.uv.y);
      m.s1_has_depth = fi >= 0;
      m.p_body = fi >= 0 ? cur_feats_[fi].p_body : Eigen::Vector3d::Zero();
      m.sigma = computeSigma(lm->planarity, 0.5f * (lm->confidence + kps[pr.kp].response));
      m.landmark_age = scan_idx_ - lm->created_scan;
      lm->last_matched_scan = scan_idx_;
      if (fi < 0) s1_n_nodepth_++;
      if (s29_refresh_ && s29_frame_visonly_) { m.s29_lm = lm; m.s29_desc = descs.row(pr.kp).clone(); }  // S29
      matches.push_back(m);
    }
    s1_ms_assoc_ = msSince(t_p0);
  }
  else if (!map_.empty())
  {
    const int R = std::max(1, (int)std::ceil(prm_.match_search_radius / prm_.voxel_size));
    for (size_t i = 0; i < cur_feats_.size(); i++)
    {
      Eigen::Vector3d p_w_pred = R_wb_prior * cur_feats_[i].p_body + t_wb_prior;

      const VisualFeatureMapPt *best = nullptr, *second = nullptr;
      double best_d = 1e9, second_d = 1e9;
      VoxelKey best_key{0, 0, 0};  // key of `best` (GA lifecycle retirement)
      // U5 stage note 001: the other gate rule, tracked only for the comparison logger
      u5::Best2<VisualFeatureMapPt, VoxelKey> u5_alt;
      int u5_n_cand = 0, u5_n_gate = 0;
      auto consider = [&](const VoxelKey &key, const VisualFeatureMapPt &mp)
      {
        const double dist = (mp.p_world - p_w_pred).norm();
        if (dist > gate_radius) { stat_rej_radius_++; return; }
        double d = cv::norm(cur_feats_[i].desc, mp.desc, extractor_->normType());
        const bool in_gate = dist <= gate_residual;  // U5: inside the 3D residual gate
        if (u5_log_)
        {
          u5_n_cand++;
          if (in_gate) u5_n_gate++;
          if (u5_gate_mode_ == 1 || in_gate) u5_alt.offer(&mp, key, d, dist);  // all candidates, or in-gate ones
        }
        if (u5_gate_mode_ == 1 && !in_gate) return;  // U5 candidate G
        if (d < best_d) { second_d = best_d; second = best; best_d = d; best = &mp; best_key = key; }
        else if (d < second_d) { second_d = d; second = &mp; }
      };
      if (reacq_wide)
      {
        for (const auto &kv : map_) consider(kv.first, kv.second);
      }
      else
      {
        VoxelKey c = toKey(p_w_pred);
        if (lm_check_) lmCheckFeature(c, R, i);  // U3 stage note 002 (read-only)
        if (lm_mode_ == 1)  // U3: same landmarks, same order, the unchanged consider()
        {
          lm_search::gatherTree(*lm_index_, map_, c, R, prm_.voxel_size, lm_hits_, lm_list_tree_);
          for (const auto &e : lm_list_tree_) consider(e.first, *e.second);
        }
        else
        for (int dx = -R; dx <= R; dx++)
          for (int dy = -R; dy <= R; dy++)
            for (int dz = -R; dz <= R; dz++)
            {
              auto it = map_.find({c.x + dx, c.y + dy, c.z + dz});
              if (it == map_.end()) continue;
              consider(it->first, it->second);
            }
      }
      if (u5_log_) u5Compare(i, p_w_pred, best, second, best_d, second_d, best_key, u5_alt, u5_n_cand, u5_n_gate,
                             gate_residual);  // U5 stage note 001 (read-only)
      if (!best || best_d > desc_gate_)
      {
        if (best) { stat_rej_desc_++;
                    if (stat_rej_desc_ % 10 == 1) reject_diag_.push_back({1, cur_feats_[i].uv}); }
        continue;
      }
      if (second && best_d > prm_.ratio_thresh * second_d)
      {
        stat_rej_ratio_++;
        if (stat_rej_ratio_ % 10 == 1) reject_diag_.push_back({2, cur_feats_[i].uv});
        continue;
      }
      stat_num_matches_++;

      if ((best->p_world - p_w_pred).norm() > gate_residual)
      {
        stat_rej_resid_++;
        if (stat_rej_resid_ % 10 == 1) reject_diag_.push_back({3, cur_feats_[i].uv});
        continue;
      }

      // GA shared lifecycle: a matched anchored landmark is periodically
      // re-validated against the LiDAR map; if its plane support vanished or
      // moved beyond tolerance it is retired and does not constrain this
      // frame. Erase invalidates only the erased element's references.
      if (prm_.anchor_en && anchor_fn_ && best->anchored &&
          scan_idx_ - best->last_validated_scan >= prm_.anchor_revalidate_every)
      {
        Eigen::Vector3d snapped, nrm;
        const double d = anchor_fn_(best->p_world, snapped, nrm);
        if (d < 0.0 || d > prm_.anchor_retire_dist)
        {
          map_.erase(best_key);
          if (lm_index_) lm_stale_++;  // U3: its tree point is now stale
          stat_anchor_retired_++;
          continue;
        }
        best->last_validated_scan = scan_idx_;
      }

      VisualMatch m;
      m.p_body = cur_feats_[i].p_body;
      m.p_world = best->p_world;
      m.s8_sigma_x = best->sigma_x;  // S8
      m.sigma = sigma_inflate *
                computeSigma(best->planarity, 0.5f * (best->confidence + cur_feats_[i].confidence));
      m.uv = cur_feats_[i].uv;
      m.landmark_age = scan_idx_ - best->created_scan;
      best->last_matched_scan = scan_idx_;
      u5_matched_[i] = 1;  // U5 stage note 001
      u5_match_key_[i] = best_key;
      if (u5_log_) u5_acc_.push_back({cur_feats_[i].p_body, best->p_world});
      stat_age_mean_ += m.landmark_age;
      matches.push_back(m);
      inlier_flag[i] = 1;
    }
  }
  // S1 stage note 001 (arm R): pixel observation and noise; matches beyond max(8 px, 3 sigma) at the prior are dropped
  if (s1_reproj_)
  {
    std::vector<VisualMatch> kept;
    std::vector<double> rr;
    kept.reserve(matches.size());
    double age_sum = 0.0;
    for (auto &m : matches)
    {
      if (!projAssocNow()) m.s1_uv = Eigen::Vector2d(m.uv.x, m.uv.y);
      s1_n_pre_gate_++;
      const Eigen::Vector3d xc = s1_tc_.toCamera(m.p_world, R_wb_prior, t_wb_prior);
      Eigen::Vector2d uvp;
      if (!(xc.z() > prm_.depth_min) || !s1_cam_.project(xc, uvp)) { s1_n_px_gate_++; continue; }
      const double fs = s1_cam_.fx * m.s8_sigma_x / xc.norm();  // sigma_X of the landmark (0.03 m unless S8) at its range
      const double sig = std::sqrt(1.5 * 1.5 + fs * fs);         // sigma_px = 1.5 px
      const double r = (uvp - m.s1_uv).norm();
      if (r > std::max(8.0, 3.0 * sig)) { s1_n_px_gate_++; continue; }
      m.s1_sigma_px = sig;
      rr.push_back(r);
      age_sum += m.landmark_age;
      kept.push_back(m);
    }
    matches.swap(kept);
    stat_age_mean_ = age_sum;
    if (!rr.empty())
    {
      std::nth_element(rr.begin(), rr.begin() + rr.size() / 2, rr.end());
      s1_med_r_px_ = rr[rr.size() / 2];
    }
  }
  else if (projAssocNow())
    for (const auto &m : matches) stat_age_mean_ += m.landmark_age;
  if (!matches.empty()) stat_age_mean_ /= (double)matches.size();
  stat_num_inliers_ = (int)matches.size();
  // recent-inlier EMA feeds the re-acquisition trigger on the next frame
  ema_inliers_ = (ema_inliers_ < 0.0) ? (double)stat_num_inliers_
                                      : 0.7 * ema_inliers_ + 0.3 * (double)stat_num_inliers_;
  stat_match_ms_ = msSince(t_match0);
  stat_prep_ms_ = msSince(t_prep0);

  // 6) debug image: gray keypoints = no depth, blue = depth associated,
  //    green = matched inlier; red dots = projected LiDAR points (sparse)
  if (prm_.debug_pub)
  {
    cv::cvtColor(img, debug_img_, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < lpx.size(); i += 7)
      cv::circle(debug_img_, lpx[i], 1, cv::Scalar(0, 0, 200), -1);
    for (size_t i = 0; i < kps.size(); i++)
      if (!kp_assoc[i]) cv::circle(debug_img_, kps[i].pt, 3, cv::Scalar(160, 160, 160), 1);
    size_t fi = 0;
    for (size_t i = 0; i < kps.size(); i++)
    {
      if (!kp_assoc[i]) continue;
      cv::Scalar col = inlier_flag[fi] ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 128, 0);
      cv::circle(debug_img_, kps[i].pt, 4, col, inlier_flag[fi] ? 2 : 1);
      fi++;
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "kp %d | depth %d | match %d | inlier %d | map %zu",
             stat_num_features_, stat_num_assoc_, stat_num_matches_, stat_num_inliers_, map_.size());
    cv::putText(debug_img_, buf, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                cv::Scalar(0, 255, 255), 1);
  }

  if (prm_.verbose)
    ROS_INFO("[visual] kp=%d depth=%d match=%d inlier=%d map=%zu",
             stat_num_features_, stat_num_assoc_, stat_num_matches_, stat_num_inliers_, map_.size());

  if (s29_refresh_ && s29_frame_visonly_)  // S29: refreshed in updateMap, which runs only after an update
    for (const auto &m : matches)
      if (m.s29_lm) s29_pending_.push_back({m.s29_lm, m.s29_desc, Eigen::Vector2d(m.s1_uv.x(), m.s1_uv.y()), m.s1_sigma_px});
  if (s27_on_ && s27_snapped_ && scan_end_time >= s27_t_from_ && scan_end_time <= s27_t_to_)  // S27 (logging only)
    s27Log(scan_end_time, kps, descs, lpx, lp_cam, R_wb_prior, t_wb_prior, matches);
  return (int)matches.size() >= prm_.min_matches;
}

bool VisualManager::tryRelocalize(const Eigen::Matrix3d &R_wb_prior,
                                  const Eigen::Vector3d &t_wb_prior,
                                  std::vector<VisualMatch> &matches)
{
  matches.clear();
  if (cur_feats_.empty() || map_.empty()) return false;

  // --- candidate retrieval: per feature, up to k best-Hamming map entries
  //     within the wide radius. Candidates are hypotheses, not matches.
  struct Cand { int feat; const VisualFeatureMapPt *mp; double d; };
  std::vector<Cand> cands;
  cands.reserve(cur_feats_.size() * prm_.reloc_cands_per_feat);
  for (size_t i = 0; i < cur_feats_.size(); i++)
  {
    Eigen::Vector3d p_pred = R_wb_prior * cur_feats_[i].p_body + t_wb_prior;
    std::vector<Cand> local;
    for (const auto &kv : map_)
    {
      if ((kv.second.p_world - p_pred).norm() > prm_.reloc_search_radius) continue;
      double d = cv::norm(cur_feats_[i].desc, kv.second.desc, extractor_->normType());
      if (d > desc_gate_) continue;
      local.push_back({(int)i, &kv.second, d});
    }
    if ((int)local.size() > prm_.reloc_cands_per_feat)
    {
      std::partial_sort(local.begin(), local.begin() + prm_.reloc_cands_per_feat,
                        local.end(), [](const Cand &a, const Cand &b) { return a.d < b.d; });
      local.resize(prm_.reloc_cands_per_feat);
    }
    cands.insert(cands.end(), local.begin(), local.end());
  }
  if ((int)cands.size() > prm_.reloc_max_candidates)
  {
    std::partial_sort(cands.begin(), cands.begin() + prm_.reloc_max_candidates,
                      cands.end(), [](const Cand &a, const Cand &b) { return a.d < b.d; });
    cands.resize(prm_.reloc_max_candidates);
  }
  stat_reloc_cands_ = (int)cands.size();
  if ((int)cands.size() < prm_.reloc_min_consensus) return false;

  // index candidates per feature (for one-vote-per-feature scoring)
  std::vector<std::vector<int>> by_feat(cur_feats_.size());
  for (size_t c = 0; c < cands.size(); c++) by_feat[cands[c].feat].push_back((int)c);
  std::vector<int> feats_with_cands;
  for (size_t i = 0; i < by_feat.size(); i++)
    if (!by_feat[i].empty()) feats_with_cands.push_back((int)i);
  if ((int)feats_with_cands.size() < 3) return false;

  // --- 3D-3D RANSAC pose voting
  static std::mt19937 rng(42);
  // Deterministic mode: reseed per scan so a replayed scan draws the same
  // sample sequence regardless of how many attempts preceded it.
  if (prm_.deterministic_en) rng.seed(42u + (unsigned)scan_idx_);
  std::uniform_int_distribution<int> pick_feat(0, (int)feats_with_cands.size() - 1);
  const double cos_max = std::cos(prm_.reloc_max_jump_deg * M_PI / 180.0);
  int best_score = 0;
  Eigen::Matrix3d best_R;
  Eigen::Vector3d best_t;
  std::vector<int> best_votes;  // candidate index per voting feature

  for (int it = 0; it < prm_.reloc_ransac_iters; it++)
  {
    int f[3];
    f[0] = feats_with_cands[pick_feat(rng)];
    f[1] = feats_with_cands[pick_feat(rng)];
    f[2] = feats_with_cands[pick_feat(rng)];
    if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) continue;
    Eigen::Matrix3d src, dst;
    for (int k = 0; k < 3; k++)
    {
      const auto &opts = by_feat[f[k]];
      std::uniform_int_distribution<int> pick_c(0, (int)opts.size() - 1);
      const Cand &c = cands[opts[pick_c(rng)]];
      src.col(k) = cur_feats_[f[k]].p_body;
      dst.col(k) = c.mp->p_world;
    }
    // degeneracy guards: spread + non-collinearity
    if ((src.col(0) - src.col(1)).norm() < 0.5 || (src.col(1) - src.col(2)).norm() < 0.5 ||
        (src.col(0) - src.col(2)).norm() < 0.5) continue;
    if (((src.col(1) - src.col(0)).cross(src.col(2) - src.col(0))).norm() < 0.05) continue;

    Eigen::Matrix4d T = Eigen::umeyama(src, dst, false);
    Eigen::Matrix3d R_h = T.block<3, 3>(0, 0);
    Eigen::Vector3d t_h = T.block<3, 1>(0, 3);

    // plausibility vs the prior: bounded jump only
    if ((t_h - t_wb_prior).norm() > prm_.reloc_max_jump_t) continue;
    Eigen::Matrix3d Rd = R_h * R_wb_prior.transpose();
    if (0.5 * (Rd.trace() - 1.0) < cos_max) continue;

    // score: one vote per feature (its best candidate under the hypothesis)
    int score = 0;
    std::vector<int> votes(cur_feats_.size(), -1);
    for (int fi : feats_with_cands)
    {
      Eigen::Vector3d p_h = R_h * cur_feats_[fi].p_body + t_h;
      double best_d = prm_.reloc_ransac_thresh;
      for (int ci : by_feat[fi])
      {
        double d = (cands[ci].mp->p_world - p_h).norm();
        if (d < best_d) { best_d = d; votes[fi] = ci; }
      }
      if (votes[fi] >= 0) score++;
    }
    if (score > best_score)
    {
      best_score = score;
      best_R = R_h;
      best_t = t_h;
      best_votes = votes;
    }
  }

  stat_reloc_consensus_ = best_score;
  if (best_score < prm_.reloc_min_consensus) return false;

  // --- temporal consistency: with confirm_attempts >= 2 a consensus is only
  //     injected if the previous attempt found an agreeing correction; the
  //     first of a pair is stored as pending and this frame abstains.
  const Eigen::Vector3d cur_dt = best_t - t_wb_prior;
  const Eigen::Matrix3d cur_dR = best_R * R_wb_prior.transpose();
  if (prm_.reloc_confirm_attempts >= 2)
  {
    bool confirmed = false;
    if (pend_valid_)
    {
      const double dt_diff = (cur_dt - pend_dt_).norm();
      const Eigen::Matrix3d Rrel = cur_dR * pend_dR_.transpose();
      const double ang = std::acos(std::min(1.0, std::max(-1.0, 0.5 * (Rrel.trace() - 1.0))))
                         * 180.0 / M_PI;
      confirmed = (dt_diff < prm_.reloc_confirm_thresh_t &&
                   ang < prm_.reloc_confirm_thresh_deg);
    }
    if (!confirmed)
    {
      pend_valid_ = true;
      pend_age_ = 0;
      pend_dt_ = cur_dt;
      pend_dR_ = cur_dR;
      stat_reloc_confirm_ = 1;   // pending — abstain this frame
      return false;
    }
    pend_valid_ = false;
    stat_reloc_confirm_ = 2;     // confirmed — inject below
  }

  // --- accept: emit ONLY the consensus inliers, with conservative covariance.
  //     These matches intentionally bypass the max_residual prior gate — their
  //     validity comes from mutual geometric consistency, not prior proximity.
  for (size_t fi = 0; fi < best_votes.size(); fi++)
  {
    if (best_votes[fi] < 0) continue;
    const Cand &c = cands[best_votes[fi]];
    VisualMatch m;
    m.p_body = cur_feats_[fi].p_body;
    m.p_world = c.mp->p_world;
    m.sigma = prm_.reloc_sigma_factor *
              computeSigma(c.mp->planarity, 0.5f * (c.mp->confidence + cur_feats_[fi].confidence));
    m.uv = cur_feats_[fi].uv;
    matches.push_back(m);
  }
  stat_reloc_tnorm_ = (best_t - t_wb_prior).norm();
  Eigen::Matrix3d Rd = best_R * R_wb_prior.transpose();
  stat_reloc_yaw_deg_ = std::atan2(Rd(1, 0), Rd(0, 0)) * 180.0 / M_PI;
  if (prm_.verbose)
    ROS_INFO("[visual] RELOC accept: cands=%d consensus=%d jump=%.2fm yaw=%.1fdeg",
             stat_reloc_cands_, stat_reloc_consensus_, stat_reloc_tnorm_, stat_reloc_yaw_deg_);
  return true;
}

void VisualManager::updateMap(const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb,
                              const std::function<float(const Eigen::Vector3d &)> &planarity_fn)
{
  const auto t_upd0 = std::chrono::steady_clock::now();
  stat_update_map_ms_ = 0.0;
  lm_index_update_ms_ = 0.0;  // U3
  stat_anchor_created_ = stat_anchor_rejected_ = 0;
  if (u5_log_) u5WriteFrame(R_wb, t_wb);  // U5 stage note 001 (gate events with posterior residuals)
  if (!s29_pending_.empty())  // S29: descriptor refresh of landmarks matched on this visual-only frame
  {
    for (auto &pd : s29_pending_)
    {
      if (s29_refresh_gate_)  // S29 v2: the posterior must agree with the match
      {
        const Eigen::Vector3d xc = s1_tc_.toCamera(pd.lm->p_world, R_wb, t_wb);
        Eigen::Vector2d uvp;
        if (!(xc.z() > prm_.depth_min) || !s1_cam_.project(xc, uvp) || (uvp - pd.uv).norm() > std::max(3.0, 2.0 * pd.sig_px))
        { s29_n_gate_rej_++; continue; }
      }
      const_cast<VisualFeatureMapPt *>(pd.lm)->desc = pd.desc;
      s29_n_refreshed_++;
    }
    s29_pending_.clear();
  }
  long u5c[32] = {0};
  double u5_age_sum = 0.0, u5_disp_sum = 0.0, u5_disp_act_sum = 0.0;
  const size_t u5_map_before = map_.size();
  if (map_.size() >= (size_t)prm_.max_map_features) return;
  if (!s5_create_) { stat_update_map_ms_ = msSince(t_upd0); return; }  // S5 stage note 001: LiDAR-weak scan, no creation
  for (size_t u5j = 0; u5j < cur_feats_.size(); u5j++)
  {
    const auto &f = cur_feats_[u5j];
    if (f.s10_skip) continue;  // S10-001
    Eigen::Vector3d p_w = f.has_world ? f.p_world_fixed : Eigen::Vector3d(R_wb * f.p_body + t_wb);  // S10: map-anchored

    // GA anchoring: snap the candidate onto the local LiDAR map plane and
    // validate; candidates without valid, near, well-viewed support are
    // dropped entirely (no unanchored fallback when anchor_en).
    Eigen::Vector3d anchor_normal = Eigen::Vector3d::Zero();
    bool anchored = false;
    if (prm_.anchor_en)
    {
      if (!anchor_fn_) continue;
      Eigen::Vector3d snapped;
      const double d = anchor_fn_(p_w, snapped, anchor_normal);
      const Eigen::Vector3d view = p_w - t_wb;
      const bool view_ok = view.norm() > 1e-6 &&
          std::fabs(view.normalized().dot(anchor_normal)) >= prm_.anchor_view_cos_min;
      if (d < 0.0 || d > prm_.anchor_max_snap || !view_ok)
      {
        stat_anchor_rejected_++;
        continue;
      }
      p_w = snapped;
      anchored = true;
    }

    VoxelKey k = toKey(p_w);
    auto it = map_.find(k);
    // U5 stage note 001: lifecycle classes and outcomes under both rules
    const bool u5m = u5j < u5_matched_.size() && u5_matched_[u5j];
    const bool u5_same = u5m && u5_match_key_[u5j] == k;
    const bool u5_occ = it != map_.end();
    const int cur_out = !u5_occ ? 0 : (it->second.confidence >= f.confidence ? 2 : 1);   // insert / replace / skip
    const int life_out = u5m ? 3 : (u5_occ ? 2 : 0);                                       // none / skip / insert
    if (u5_log_)
    {
      u5c[u5m ? (u5_same ? 0 : 1) : 2]++;
      u5c[3 + cur_out]++;
      if (cur_out == 0 && u5m) u5c[11]++;
      if (cur_out == 1)
      {
        const VisualFeatureMapPt &old = it->second;
        const int cls = u5m ? (u5_same ? 0 : 1) : 2;
        u5c[6 + cls]++;
        const bool active = old.last_matched_scan >= 0 && scan_idx_ - old.last_matched_scan <= 10;
        if (active) u5c[9]++;
        if (old.last_matched_scan == scan_idx_) u5c[10]++;
        const double disp = (p_w - old.p_world).norm();
        u5_age_sum += scan_idx_ - old.created_scan;
        u5_disp_sum += disp;
        if (active)
        {
          u5_disp_act_sum += disp;
          u5_life_f_ << std::fixed << std::setprecision(6) << u5_t_ << "," << scan_idx_ << "," << cls << ","
                     << scan_idx_ - old.created_scan << "," << scan_idx_ - old.last_matched_scan << ","
                     << (old.last_matched_scan == scan_idx_ ? 1 : 0) << "," << std::setprecision(4) << disp << ","
                     << old.confidence << "," << f.confidence << "\n";
        }
      }
      u5c[12 + (life_out == 3 ? 2 : (life_out == 2 ? 1 : 0))]++;
    }
    if (u5_lifecycle_)  // U5 candidate L
    {
      if (life_out != 0) continue;
    }
    else if (it != map_.end() && it->second.confidence >= f.confidence) continue;

    VisualFeatureMapPt mp;
    mp.p_world = p_w;
    mp.desc = f.desc;
    mp.confidence = f.confidence;
    mp.planarity = planarity_fn ? planarity_fn(p_w) : 0.5f;
    mp.created_scan = scan_idx_;
    mp.normal = anchor_normal;
    mp.anchored = anchored;
    mp.last_validated_scan = scan_idx_;
    mp.sigma_x = f.has_world ? (f.s29_sx > 0 ? f.s29_sx : s10_sigx_) : s8_create_sigma_x_;  // S8; S10: map-anchored; S29 v2
    if (anchored) stat_anchor_created_++;
    if (lm_index_)  // U3 stage note 002: new identity; a replaced landmark's point becomes stale
    {
      mp.index_gen = lm_gen_next_++;
      if (it != map_.end()) lm_stale_++;
      lm_index_->add({k.x, k.y, k.z}, p_w, mp.index_gen);
    }
    if (s27_on_ && s27_snapped_ && it != map_.end())  // S27 stage note 001: a record is replaced (logging only)
      s27_repl_f_ << std::fixed << std::setprecision(6) << s27_cur_t_ << "," << k.x << "," << k.y << "," << k.z << ","
                  << it->second.index_gen << "," << mp.index_gen << "," << (u5m ? 1 : 0) << ","
                  << (mp.confidence > it->second.confidence ? 1 : 0) << "\n";
    map_[k] = std::move(mp);
  }
  if (u5_log_)  // U5 stage note 001: per-frame row
  {
    std::vector<double> pa, pg;
    for (const auto &a : u5_acc_) pa.push_back((R_wb * a.first + t_wb - a.second).norm());
    for (const auto &e : u5_events_)
      if (e.gate_reason == u5::ACCEPT && e.cur_reason != u5::ACCEPT) pg.push_back((R_wb * e.p_body + t_wb - e.p_gate).norm());
    auto med = [](std::vector<double> v) { if (v.empty()) return -1.0; std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
    const long nrep = u5c[4];
    u5_frame_f_ << std::fixed << std::setprecision(6) << u5_t_ << "," << scan_idx_ << "," << cur_feats_.size() << ","
                << u5_n_cand_feats_ << "," << u5_cur_acc_ << "," << u5_gate_acc_ << "," << u5_gate_only_resid_ << ","
                << u5_gate_only_ratio_ << "," << u5_gate_only_other_ << "," << u5_cur_only_ << "," << u5_diff_lm_ << ","
                << std::setprecision(4) << med(pa) << "," << med(pg) << "," << u5c[0] << "," << u5c[1] << "," << u5c[2] << ","
                << u5c[3] << "," << u5c[4] << "," << u5c[5] << "," << u5c[6] << "," << u5c[7] << "," << u5c[8] << ","
                << u5c[9] << "," << u5c[10] << "," << u5c[11] << "," << u5c[12] << "," << u5c[13] << "," << u5c[14] << ","
                << (nrep ? u5_age_sum / nrep : -1.0) << "," << (nrep ? u5_disp_sum / nrep : -1.0) << ","
                << (u5c[9] ? u5_disp_act_sum / u5c[9] : -1.0) << "," << u5_map_before << "\n";
  }
  if (lm_index_) lmUpdateIndex();  // U3 stage note 002
  stat_update_map_ms_ = msSince(t_upd0);
}

// U5 stage note 001: compare the driving decision with the other gate rule for one feature (read-only)
void VisualManager::u5Compare(size_t i, const Eigen::Vector3d &p_w_pred, const VisualFeatureMapPt *best,
                              const VisualFeatureMapPt *second, double best_d, double second_d, const VoxelKey &best_key,
                              const u5::Best2<VisualFeatureMapPt, VoxelKey> &alt, int n_cand, int n_gate, double gate_residual)
{
  if (n_cand == 0) return;
  u5_n_cand_feats_++;
  const double best_dist = best ? (best->p_world - p_w_pred).norm() : -1.0;
  const double second_dist = second ? (second->p_world - p_w_pred).norm() : -1.0;
  const int drv = u5::decide(best != nullptr, best_d, second != nullptr, second_d, best_dist, desc_gate_, prm_.ratio_thresh, gate_residual);
  const int oth = u5::decide(alt, desc_gate_, prm_.ratio_thresh, gate_residual);
  // name by rule: cur = all candidates inside the search radius (baseline); gate = in-gate candidates only (G)
  const bool g = u5_gate_mode_ == 1;
  const int cur = g ? oth : drv, gte = g ? drv : oth;
  if (cur == u5::ACCEPT) u5_cur_acc_++;
  if (gte == u5::ACCEPT) u5_gate_acc_++;
  const VisualFeatureMapPt *cb = g ? alt.best : best, *gb = g ? best : alt.best;
  if (gte == u5::ACCEPT && cur != u5::ACCEPT)
  {
    if (cur == u5::RESIDUAL_GATE) u5_gate_only_resid_++; else if (cur == u5::RATIO) u5_gate_only_ratio_++; else u5_gate_only_other_++;
  }
  if (cur == u5::ACCEPT && gte != u5::ACCEPT) u5_cur_only_++;
  if (cur == u5::ACCEPT && gte == u5::ACCEPT && cb != gb) u5_diff_lm_++;
  if (cur == gte && cb == gb) return;
  U5Event e;
  e.feat = (int)i; e.cur_reason = cur; e.gate_reason = gte; e.n_cand = n_cand; e.n_gate = n_gate;
  e.cur_best_d = g ? alt.best_d : best_d;     e.cur_second_d = g ? alt.second_d : second_d;
  e.gate_best_d = g ? best_d : alt.best_d;    e.gate_second_d = g ? second_d : alt.second_d;
  e.cur_best_dist = g ? alt.best_dist : best_dist;  e.cur_second_dist = g ? alt.second_dist : second_dist;
  e.gate_best_dist = g ? best_dist : alt.best_dist; e.gate_second_dist = g ? second_dist : alt.second_dist;
  e.has_cur = cb != nullptr; e.has_gate = gb != nullptr;
  e.cur_age = cb ? scan_idx_ - cb->created_scan : -1; e.gate_age = gb ? scan_idx_ - gb->created_scan : -1;
  e.p_body = cur_feats_[i].p_body;
  e.p_cur = cb ? cb->p_world : Eigen::Vector3d::Zero(); e.p_gate = gb ? gb->p_world : Eigen::Vector3d::Zero();
  (void)best_key;
  u5_events_.push_back(e);
}

// U5 stage note 001: write the frame's gate events with residuals at the posterior pose (a plausibility proxy only)
void VisualManager::u5WriteFrame(const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb)
{
  for (const auto &e : u5_events_)
  {
    const Eigen::Vector3d q = R_wb * e.p_body + t_wb;
    u5_gate_f_ << std::fixed << std::setprecision(6) << u5_t_ << "," << scan_idx_ << "," << (int)cur_feats_[e.feat].uv.x << ","
               << (int)cur_feats_[e.feat].uv.y << "," << e.cur_reason << "," << e.gate_reason << "," << std::setprecision(4)
               << e.cur_best_d << "," << e.cur_second_d << "," << e.gate_best_d << "," << e.gate_second_d << ","
               << e.cur_best_dist << "," << e.gate_best_dist << "," << e.cur_second_dist << "," << e.gate_second_dist << ","
               << e.n_cand << "," << e.n_gate << "," << e.cur_age << "," << e.gate_age << ","
               << (e.has_cur ? (q - e.p_cur).norm() : -1.0) << "," << (e.has_gate ? (q - e.p_gate).norm() : -1.0) << "\n";
  }
}

void VisualManager::mapCloud(pcl::PointCloud<pcl::PointXYZI> &cloud) const
{
  cloud.clear();
  cloud.reserve(map_.size());
  for (const auto &kv : map_)
  {
    pcl::PointXYZI p;
    p.x = kv.second.p_world.x();
    p.y = kv.second.p_world.y();
    p.z = kv.second.p_world.z();
    p.intensity = kv.second.planarity;
    cloud.push_back(p);
  }
}

// S1 stage note 001 (arm D): add a deskewed scan (LiDAR frame at the scan end) at the posterior IMU pose to the local
// map: one point per 5-cm voxel (the latest), a voxel is dropped 10 s after its last hit (deviation S1-001).
void VisualManager::s1AddScan(const PointCloudXYZI::Ptr &scan_lidar, const Eigen::Matrix3d &R_wb,
                              const Eigen::Vector3d &t_wb, double t_end)
{
  if (!s1_depth_map_ || !scan_lidar) return;
  std::vector<VoxelKey> keys;
  keys.reserve(scan_lidar->size());
  for (const auto &pt : scan_lidar->points)
  {
    const Eigen::Vector3d p_w = R_wb * (R_il_ * Eigen::Vector3d(pt.x, pt.y, pt.z) + t_il_) + t_wb;
    const VoxelKey k{(int)std::floor(p_w.x() / 0.05), (int)std::floor(p_w.y() / 0.05), (int)std::floor(p_w.z() / 0.05)};
    s1_map_[k] = S1MapPt{p_w, t_end};
    keys.push_back(k);
  }
  s1_map_scans_.emplace_back(t_end, std::move(keys));
  while (!s1_map_scans_.empty() && s1_map_scans_.front().first < t_end - 10.0)
  {
    const double ts = s1_map_scans_.front().first;
    for (const auto &k : s1_map_scans_.front().second)
    {
      auto it = s1_map_.find(k);
      if (it != s1_map_.end() && it->second.t == ts) s1_map_.erase(it);
    }
    s1_map_scans_.pop_front();
  }
}

bool VisualManager::s1Reprojection(const VisualMatch &m, const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb,
                                   Eigen::Vector2d &z, Eigen::Matrix<double, 2, 6> *H) const
{
  return s1_tc_.reprojection(s1_cam_, m.p_world, m.s1_uv, R_wb, t_wb, 0.5 * prm_.depth_min, z, H);
}

void VisualManager::s1WriteFrame(double scan_end_time)
{
  if (!s1_frame_f_.is_open()) return;
  const Eigen::AngleAxisd aa(s1_tc_.R_d);
  const Eigen::Vector3d rv = aa.angle() * aa.axis() * 180.0 / M_PI;
  s1_frame_f_ << std::fixed << std::setprecision(6) << scan_end_time << "," << s1_img_stamp_ << ","
              << std::setprecision(3) << (s1_frame_valid_ ? 1000.0 * (s1_img_stamp_ - scan_end_time) : 0.0) << ","
              << s1_relpose_ok_ << "," << std::setprecision(6) << rv.x() << "," << rv.y() << "," << rv.z() << ","
              << rv.norm() << "," << s1_tc_.p_d.x() << "," << s1_tc_.p_d.y() << "," << s1_tc_.p_d.z() << ","
              << s1_n_kp_ << "," << s1_n_cur_ << "," << s1_n_map_any_ << "," << s1_n_map_used_ << "," << s1_n_edge_rej_
              << "," << cur_feats_.size() << "," << s1_map_.size() << "," << s1_n_render_ << "," << s1_n_lm_proj_ << ","
              << s1_n_pairs_ << "," << s1_n_pre_gate_ << "," << s1_n_px_gate_ << "," << stat_num_inliers_ << ","
              << s1_n_nodepth_ << "," << std::setprecision(3) << s1_med_r_px_ << "," << s1_ms_depth_ << ","
              << s1_ms_assoc_ << "," << s10_n_kp_cand_ << "," << s10_n_rej_desc_ << "," << s10_n_rej_ratio_ << "\n";  // S10-001
}

// S26 stage note 001 (logging only): order-independent FNV-1a hash of the landmark store
// (voxel key, position, confidence, planarity, sigma_x, creation and last-match scan, descriptor bytes).
uint64_t VisualManager::s26StoreHash() const
{
  uint64_t sum = 0, x = 0;
  for (const auto &kv : map_)
  {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void *p, size_t n) {
      const unsigned char *b = static_cast<const unsigned char *>(p);
      for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    };
    mix(&kv.first.x, sizeof(int)); mix(&kv.first.y, sizeof(int)); mix(&kv.first.z, sizeof(int));
    const VisualFeatureMapPt &m = kv.second;
    mix(m.p_world.data(), 3 * sizeof(double));
    mix(&m.confidence, sizeof(float)); mix(&m.planarity, sizeof(float)); mix(&m.sigma_x, sizeof(double));
    mix(&m.created_scan, sizeof(int)); mix(&m.last_matched_scan, sizeof(int));
    if (!m.desc.empty())
    {
      const cv::Mat d = m.desc.isContinuous() ? m.desc : m.desc.clone();
      mix(d.data, d.total() * d.elemSize());
    }
    sum += h; x ^= h;
  }
  return sum ^ (x * 0x9E3779B97F4A7C15ULL);
}

// ---------------------------------------------------------------------------------------------------------------
// S27 stage note 001 (logging only): landmark-record logger. Nothing here changes matching, the store or the
// estimate; every quantity is recomputed on copies. Pose 0 = the run's prior at this scan; pose 1 = the reference
// run's (S26C) posterior at the same scan end time (not ground truth).
static uint64_t s27Fnv(const cv::Mat &m)
{
  uint64_t h = 1469598103934665603ULL;
  const cv::Mat c = m.isContinuous() ? m : m.clone();
  const unsigned char *p = c.ptr<unsigned char>();
  for (size_t i = 0; i < c.total() * c.elemSize(); i++) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

void VisualManager::s27Snapshot(double t)
{
  s27_snap_.clear();
  s27_grid_.clear();
  for (const auto &kv : map_)
    s27_snap_.push_back({kv.second.index_gen, kv.first, kv.second.p_world, kv.second.desc.clone(), kv.second.created_scan,
                         kv.second.last_matched_scan, kv.second.confidence, kv.second.sigma_x});
  std::sort(s27_snap_.begin(), s27_snap_.end(), [](const S27Rec &a, const S27Rec &b) { return a.gen < b.gen; });
  auto ft = [&](int sc) { return (sc >= 0 && sc < (int)s27_frame_t_.size()) ? s27_frame_t_[sc] : -1.0; };
  for (size_t j = 0; j < s27_snap_.size(); j++)
  {
    const auto &r = s27_snap_[j];
    s27_grid_[{(int)std::floor(r.p.x()), (int)std::floor(r.p.y()), (int)std::floor(r.p.z())}].push_back((int)j);
    s27_snap_f_ << r.gen << "," << r.key.x << "," << r.key.y << "," << r.key.z << "," << std::fixed << std::setprecision(4)
                << r.p.x() << "," << r.p.y() << "," << r.p.z() << "," << r.created_scan << "," << std::setprecision(6)
                << ft(r.created_scan) << "," << r.last_matched_scan << "," << ft(r.last_matched_scan) << ","
                << std::setprecision(4) << r.confidence << "," << r.sigma_x << "," << s27Fnv(r.desc) << "\n";
  }
  s27_snap_f_.flush();
  s27_snapped_ = true;
  ROS_INFO("[S27] snapshot of %zu records at %.6f", s27_snap_.size(), t);
}

void VisualManager::s27Log(double t, const std::vector<cv::KeyPoint> &kps, const cv::Mat &descs,
                           const std::vector<cv::Point2f> &lpx, const std::vector<Eigen::Vector3d> &lp_cam,
                           const Eigen::Matrix3d &R_pr, const Eigen::Vector3d &t_pr, const std::vector<VisualMatch> &matches)
{
  Eigen::Matrix3d Rs[2] = {R_pr, R_pr};
  Eigen::Vector3d ts[2] = {t_pr, t_pr};
  int n_pose = 1;
  for (long long d : {0LL, -1LL, 1LL})
  {
    auto it = s27_ref_.find(std::llround(t * 1e4) + d);
    if (it != s27_ref_.end()) { Rs[1] = it->second.first; ts[1] = it->second.second; n_pose = 2; break; }
  }
  const int nt = extractor_->normType();
  const double radius = prm_.match_search_radius * gate_scale_;
  const double gate_res = prm_.max_residual * gate_scale_;
  auto alive = [&](const S27Rec &r) { auto it = map_.find(r.key); return it != map_.end() && it->second.index_gen == r.gen; };
  std::vector<char> is_alive(s27_snap_.size());
  for (size_t j = 0; j < s27_snap_.size(); j++) is_alive[j] = alive(s27_snap_[j]) ? 1 : 0;
  // final (post-gate) matches of this frame, identified by landmark position
  auto pkey = [](const Eigen::Vector3d &p) { return std::to_string(std::llround(p.x() * 1e5)) + "_" + std::to_string(std::llround(p.y() * 1e5)) + "_" + std::to_string(std::llround(p.z() * 1e5)); };
  std::unordered_map<std::string, int> final_p;
  for (const auto &m : matches) final_p[pkey(m.p_world)] = 1;
  // gates of one candidate under pose X, for the feature at uv: bit0 desc, bit1 ratio, bit2 3D residual, bit3 pixel
  auto bits = [&](double d, double d2, bool has2, double dist, const Eigen::Vector3d &p, double sx, const cv::Point2f &uv,
                  int x, double &r_px) {
    int b = 0;
    if (d <= desc_gate_) b |= 1;
    if (!has2 || d <= prm_.ratio_thresh * d2) b |= 2;
    if (dist <= gate_res) b |= 4;
    r_px = -1.0;
    const Eigen::Vector3d xc = s1_tc_.toCamera(p, Rs[x], ts[x]);
    Eigen::Vector2d uvp;
    if (xc.z() > prm_.depth_min && s1_cam_.project(xc, uvp))
    {
      const double fs = s1_cam_.fx * sx / xc.norm();
      const double sig = std::sqrt(1.5 * 1.5 + fs * fs);
      r_px = (uvp - Eigen::Vector2d(uv.x, uv.y)).norm();
      if (r_px <= std::max(8.0, 3.0 * sig)) b |= 8;
    }
    return b;
  };
  const int R = std::max(1, (int)std::ceil(radius / prm_.voxel_size));
  s27_feat_f_ << std::fixed;
  for (int x = 0; x < n_pose; x++)
    for (size_t i = 0; i < cur_feats_.size(); i++)
    {
      const auto &f = cur_feats_[i];
      const Eigen::Vector3d p = Rs[x] * f.p_body + ts[x];
      // frozen snapshot candidates
      int ns = 0, sb = -1; double sd = 1e9, sd2 = 1e9, sdist = 0;
      const int cx = (int)std::floor(p.x()), cy = (int)std::floor(p.y()), cz = (int)std::floor(p.z());
      for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) for (int dz = -1; dz <= 1; dz++)
      {
        auto g = s27_grid_.find({cx + dx, cy + dy, cz + dz});
        if (g == s27_grid_.end()) continue;
        for (int j : g->second)
        {
          const double dist = (s27_snap_[j].p - p).norm();
          if (dist > radius) continue;
          ns++;
          const double d = cv::norm(f.desc, s27_snap_[j].desc, nt);
          if (d < sd) { sd2 = sd; sd = d; sb = j; sdist = dist; } else if (d < sd2) sd2 = d;
        }
      }
      // live store candidates, as the matcher gathers them (voxel cube, then the radius)
      int nl = 0; const VisualFeatureMapPt *lb = nullptr; double ld = 1e9, ld2 = 1e9, ldist = 0;
      const VoxelKey c = toKey(p);
      for (int dx = -R; dx <= R; dx++) for (int dy = -R; dy <= R; dy++) for (int dz = -R; dz <= R; dz++)
      {
        auto it = map_.find({c.x + dx, c.y + dy, c.z + dz});
        if (it == map_.end()) continue;
        const double dist = (it->second.p_world - p).norm();
        if (dist > radius) continue;
        nl++;
        const double d = cv::norm(f.desc, it->second.desc, nt);
        if (d < ld) { ld2 = ld; ld = d; lb = &it->second; ldist = dist; } else if (d < ld2) ld2 = d;
      }
      // union: live store plus the frozen copies of replaced snapshot records (alive ones are already in the store)
      double ud = ld, ud2 = ld2, udist = ldist; uint32_t ugen = lb ? lb->index_gen : 0; bool ufrom = false;
      Eigen::Vector3d up = lb ? lb->p_world : Eigen::Vector3d::Zero(); double usx = lb ? lb->sigma_x : 0.03;
      for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) for (int dz = -1; dz <= 1; dz++)
      {
        auto g = s27_grid_.find({cx + dx, cy + dy, cz + dz});
        if (g == s27_grid_.end()) continue;
        for (int j : g->second)
        {
          if (is_alive[j]) continue;
          const double dist = (s27_snap_[j].p - p).norm();
          if (dist > radius) continue;
          const double d = cv::norm(f.desc, s27_snap_[j].desc, nt);
          if (d < ud) { ud2 = ud; ud = d; ugen = s27_snap_[j].gen; ufrom = true; udist = dist; up = s27_snap_[j].p; usx = s27_snap_[j].sigma_x; }
          else if (d < ud2) ud2 = d;
        }
      }
      if (!ufrom && lb)
      {
        auto it = std::lower_bound(s27_snap_.begin(), s27_snap_.end(), lb->index_gen, [](const S27Rec &r, uint32_t g) { return r.gen < g; });
        ufrom = it != s27_snap_.end() && it->gen == lb->index_gen;
      }
      double spx = -1, upx = -1;
      const int sbits = sb >= 0 ? bits(sd, sd2, ns > 1, sdist, s27_snap_[sb].p, s27_snap_[sb].sigma_x, f.uv, x, spx) : 0;
      const int ubits = (lb || ufrom) && ud < 1e8 ? bits(ud, ud2, ud2 < 1e8, udist, up, usx, f.uv, x, upx) : 0;
      s27_feat_f_ << std::setprecision(6) << t << "," << x << "," << i << "," << std::setprecision(1) << f.uv.x << "," << f.uv.y << ","
                  << ns << "," << (sb >= 0 ? (long)s27_snap_[sb].gen : -1L) << "," << std::setprecision(4) << (sb >= 0 ? sd : -1.0) << ","
                  << (ns > 1 ? sd2 : -1.0) << "," << (sb >= 0 ? sdist : -1.0) << "," << std::setprecision(2) << spx << "," << sbits << ","
                  << (sb >= 0 ? (int)is_alive[sb] : -1) << "," << nl << "," << (lb ? (long)lb->index_gen : -1L) << "," << std::setprecision(4)
                  << (lb ? ld : -1.0) << "," << (nl > 1 ? ld2 : -1.0) << "," << (lb ? ldist : -1.0) << "," << (long)ugen << ","
                  << (ufrom ? 1 : 0) << "," << ubits << "\n";
    }
  // per snapshot record: image, surface support, keypoints in a window, live outcome
  const int pc = 8;
  const int gw = prm_.img_width / pc + 2, gh = prm_.img_height / pc + 2;
  std::vector<std::vector<int>> kg(gw * gh), lg(gw * gh);
  for (size_t k = 0; k < kps.size(); k++) kg[(int)(kps[k].pt.y / pc) * gw + (int)(kps[k].pt.x / pc)].push_back((int)k);
  for (size_t k = 0; k < lpx.size(); k++) lg[(int)(lpx[k].y / pc) * gw + (int)(lpx[k].x / pc)].push_back((int)k);
  std::unordered_map<long long, int> feat_px;
  for (const auto &f : cur_feats_) feat_px[std::llround(f.uv.x * 10) * 100000 + std::llround(f.uv.y * 10)] = 1;
  s27_rec_f_ << std::fixed;
  for (int x = 0; x < n_pose; x++)
    for (size_t j = 0; j < s27_snap_.size(); j++)
    {
      const auto &r = s27_snap_[j];
      const Eigen::Vector3d xc = s1_tc_.toCamera(r.p, Rs[x], ts[x]);
      Eigen::Vector2d uv;
      if (!(xc.z() > prm_.depth_min) || !s1_cam_.project(xc, uv)) continue;
      if (uv.x() < 0 || uv.y() < 0 || uv.x() >= prm_.img_width || uv.y() >= prm_.img_height) continue;
      const int gx = (int)(uv.x() / pc), gy = (int)(uv.y() / pc);
      const double zr = xc.z(), tol = std::max(0.3, 0.05 * zr);
      bool sup = false, any = false; double zmin = 1e9;
      int n3 = 0, n8 = 0, kb = -1; double d1 = 1e9, d2 = 1e9, d1px = -1;
      for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++)
      {
        const int cxg = gx + dx, cyg = gy + dy;
        if (cxg < 0 || cyg < 0 || cxg >= gw || cyg >= gh) continue;
        for (int k : lg[cyg * gw + cxg])
        {
          const double du = lpx[k].x - uv.x(), dv = lpx[k].y - uv.y();
          if (du * du + dv * dv > 9.0) continue;
          any = true;
          const double z = lp_cam[k].z();
          zmin = std::min(zmin, z);
          if (std::fabs(z - zr) <= tol) sup = true;
        }
        for (int k : kg[cyg * gw + cxg])
        {
          const double du = kps[k].pt.x - uv.x(), dv = kps[k].pt.y - uv.y();
          const double q = du * du + dv * dv;
          if (q > 64.0) continue;
          n8++;
          if (q <= 9.0) n3++;
          const double d = cv::norm(descs.row(k), r.desc, nt);
          if (d < d1) { d2 = d1; d1 = d; kb = k; d1px = std::sqrt(q); } else if (d < d2) d2 = d;
        }
      }
      const int support = !any ? 0 : (sup ? 1 : (zmin < zr - tol ? 2 : 3));
      const int d1dep = kb >= 0 ? (feat_px.count(std::llround(kps[kb].pt.x * 10) * 100000 + std::llround(kps[kb].pt.y * 10)) ? 1 : 0) : -1;
      const int lm = is_alive[j] && final_p.count(pkey(r.p)) ? 1 : 0;
      s27_rec_f_ << std::setprecision(6) << t << "," << x << "," << r.gen << "," << (int)is_alive[j] << "," << std::setprecision(1)
                 << uv.x() << "," << uv.y() << "," << std::setprecision(2) << zr << "," << support << "," << (any ? zmin : -1.0) << ","
                 << n3 << "," << n8 << "," << std::setprecision(4) << (kb >= 0 ? d1 : -1.0) << "," << (n8 > 1 ? d2 : -1.0) << ","
                 << std::setprecision(1) << d1px << "," << d1dep << "," << lm << "\n";
    }
  s27_feat_f_.flush();
  s27_rec_f_.flush();
  s27_repl_f_.flush();
}
