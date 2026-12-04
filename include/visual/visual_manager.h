// FAST-LIO-VF: sparse visual feature module.
//
// Extracts visual keypoints (ORB baseline), associates them with LiDAR depth
// by projecting the current scan into the image, maintains a sparse voxel-hash
// map of 3D visual features, and provides 3D point-to-point matches that are
// added as extra residuals to the FAST-LIO2 ESIKF update.
#ifndef FAST_LIO_VISUAL_MANAGER_H
#define FAST_LIO_VISUAL_MANAGER_H

#include <cmath>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "visual/base_extractor.h"
#include "visual/landmark_index.h"  // U3 stage note 002
#include "visual/u5_match.h"  // U5 stage note 001
#include "visual/img_sync.h"  // U5S stage note 001
#include "visual/img_sync_variant.h"  // U5S stage note 002
#include "visual/s1_camera.h"  // S1 stage note 001
#include <fstream>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

struct VisualParams
{
  bool        enable = false;
  std::string extractor = "orb";        // "orb" | "aliked" (needs VF_WITH_ONNX build) | "superpoint_stub" | "rdd_stub"
  bool        fallback_to_orb = true;   // unavailable extractor -> ORB + warning (false: fatal)
  std::string image_topic = "/camera/image_raw";
  int         img_width = 720, img_height = 540;
  std::vector<double> intrinsics;       // fx fy cx cy
  std::vector<double> distortion;       // k1 k2 k3 k4 (equidistant) or k1 k2 p1 p2 (radtan)
  std::string distortion_model = "equidistant";
  std::vector<double> T_cam_imu;        // 4x4 row-major, camera <- IMU
  double      cam_time_offset = 0.0;    // t_imu = t_cam + offset [s]
  double      max_img_dt = 0.06;        // max |image stamp - scan end| [s]

  int    max_features = 600;
  double depth_assoc_radius_px = 3.0;
  double depth_min = 0.5, depth_max = 60.0;

  // GA round: deterministic visual pipeline — single-threaded OpenCV,
  // canonical keypoint ordering, per-scan reseeded reloc RNG. Removes the
  // dominant run-to-run variance source (multithreaded ORB keypoint order);
  // ROS playback timing remains an irreducible residual.
  bool   deterministic_en = false;

  // ORB front-end options (all default-off / at the original hardcoded
  // values: with these defaults the extraction pipeline is unchanged).
  bool   orb_clahe = false;             // CLAHE contrast normalization before detection
  int    orb_grid_cols = 0;             // >0 with rows: bucketed keypoint retention
  int    orb_grid_rows = 0;
  bool   orb_grid_soft = false;         // soft quota: top up budget from strongest leftovers
  double orb_detect_mult = 0.0;         // detection budget multiplier; 0 = auto (2x if grid)
  int    orb_fast_threshold = 10;       // was hardcoded
  int    orb_n_levels = 8;              // was hardcoded
  double orb_scale_factor = 1.2;        // was hardcoded
  bool   orb_adaptive = false;          // starved-frame retry with halved threshold

  // ALIKED options (consumed only in a VF_WITH_ONNX build; otherwise the
  // "aliked" extractor is unavailable and the fallback policy applies).
  std::string aliked_model_path = "";   // .onnx file; empty => not ready
  double aliked_score_thresh = 0.2;
  bool   aliked_use_gpu = false;
  int    aliked_input_width = 640;      // inference width (keypoints rescaled back)

  double voxel_size = 0.2;
  double match_search_radius = 1.0;     // [m] around predicted feature position
  double max_hamming = 64.0;            // ORB descriptor distance gate (back-compat)
  std::string cache_path;               // Stage 4: feature cache for extractor "cached"
  double cache_min_score = 0.0;         // Stage 5: drop cached keypoints with raw score below this
  bool   cache_normalize_scores = true; // Stage 5: false = raw score as confidence (clipped to [0,1])
  double max_desc_dist = -1.0;          // generic gate; <0 = max_hamming (orb) or extractor default
  double ratio_thresh = 0.8;            // Lowe ratio test
  double max_residual = 0.5;            // [m] 3D residual gate
  int    min_matches = 5;               // skip visual update below this
  double visual_weight = 1.0;           // global residual weight

  double sigma_base = 0.05;             // baseline 3D noise [m]
  double lambda_planarity = 1.0;
  double lambda_confidence = 1.0;

  int    max_map_features = 300000;     // safety cap
  bool   debug_pub = true;
  bool   verbose = false;

  // Re-acquisition: temporarily inflate the matching gates when the LiDAR
  // constraint budget collapses and/or the visual channel loses map lock, so
  // the channel can re-lock after drift exceeds the nominal gate. Logging-
  // observable; identical behavior to before when reacq_enable=false.
  bool   reacq_enable = false;
  int    reacq_eff_thresh = 200;        // trigger: prev-scan effct_feat_num below this
  int    reacq_min_inliers = 5;         // trigger: recent-inlier EMA below this (map must be warm)
  double reacq_gate_scale = 1.5;        // multiplicative gate growth per starved frame
  double reacq_max_gate = 3.0;          // [m] absolute cap on the inflated search radius
  int    reacq_decay_frames = 10;       // hold frames after recovery before decaying
  int    reacq_min_map = 500;           // inlier trigger only once the map has this many features

  // Verified relocalization (successor to the rejected gate inflation, see
  // REACQUISITION_EXPERIMENT.md): under sustained starvation, retrieve
  // wide-radius descriptor candidates and accept them ONLY if a 3D-3D RANSAC
  // consensus exists; otherwise emit zero visual matches (abstention).
  // DEFAULT OFF; behavior is identical to before when disabled.
  bool   reloc_enable = false;
  int    reloc_eff_thresh = 200;        // starvation: prev-scan effct_feat_num below this
  int    reloc_min_inliers = 5;         // starvation: inlier EMA below this (warm map)
  int    reloc_trigger_frames = 5;      // consecutive starved frames before activating (hysteresis)
  int    reloc_cooldown_frames = 10;    // frames between verification attempts
  double reloc_search_radius = 5.0;     // [m] candidate retrieval radius
  int    reloc_max_candidates = 600;    // total candidate cap
  int    reloc_cands_per_feat = 3;      // best-Hamming candidates kept per feature
  int    reloc_ransac_iters = 200;
  double reloc_ransac_thresh = 0.3;     // [m] inlier distance for consensus voting
  int    reloc_min_consensus = 8;       // accept only at/above this consensus size
  double reloc_max_jump_t = 15.0;       // [m] plausibility gate vs prior translation
  double reloc_max_jump_deg = 30.0;     // [deg] plausibility gate vs prior rotation
  double reloc_sigma_factor = 2.0;      // conservative covariance for accepted matches

  // Temporal consistency (answer to the exp11 aliasing failure, see
  // VERIFIED_RELOCALIZATION_EXPERIMENT.md): a consensus is only injected if
  // the previous verification attempt found an agreeing correction.
  // confirm_attempts=1 reproduces the round-3 behavior exactly.
  int    reloc_confirm_attempts = 1;    // 2 = require one agreeing prior attempt
  double reloc_confirm_thresh_t = 1.0;  // [m] max correction difference between attempts
  double reloc_confirm_thresh_deg = 10.0; // [deg] max rotation difference
  int    reloc_confirm_max_gap = 25;    // [frames] pending hypothesis lifetime

  // GA round: geometric anchoring — landmarks are snapped to the LiDAR map
  // surface at creation (plane fit supplied by laserMapping via anchor_fn),
  // validated geometrically, and share the map's lifecycle: matched anchored
  // landmarks are periodically re-validated and retired when their support
  // vanishes. DEFAULT OFF; with anchor_en=false behavior is identical.
  bool   anchor_en = false;
  double anchor_max_snap = 0.3;         // [m] max creation snap distance to the plane
  double anchor_view_cos_min = 0.34;    // min |cos(view ray, plane normal)| (~70 deg)
  int    anchor_revalidate_every = 20;  // [scans] matched-landmark recheck period
  double anchor_retire_dist = 0.5;      // [m] retire when plane support beyond this
};

// A 3D visual feature in the current frame (body/IMU frame at scan end).
struct VisualFeatureFrame
{
  Eigen::Vector3d p_body;   // back-projected keypoint, IMU frame
  cv::Mat         desc;     // 1xD descriptor row (CV_8U ORB, CV_32F learned)
  float           confidence;   // normalized detector response [0,1]
  cv::Point2f     uv;       // pixel (for debug drawing)
  // S10 stage note 001: a feature anchored to a LiDAR map point (visual-only frames); its landmark takes that position
  bool            has_world = false;
  Eigen::Vector3d p_world_fixed = Eigen::Vector3d::Zero();
  bool            s10_skip = false;  // deviation S10-001: its keypoint matched an existing landmark, so no new landmark
  double          s29_sx = -1.0;     // S29 v2: sigma_x of a map-anchored landmark from its creation geometry
};

// A stored map feature (world frame).
struct VisualFeatureMapPt
{
  Eigen::Vector3d p_world;
  cv::Mat         desc;
  float           confidence;
  float           planarity;    // s_p in [0,1], from LiDAR local surface PCA
  // error-analysis bookkeeping (logging only; mutable so the const-ref
  // matching path can stamp last_matched without restructuring)
  int             created_scan = 0;
  mutable int     last_matched_scan = -1;
  // GA anchoring: creation-time LiDAR plane normal + shared-lifecycle stamp
  // (mutable for the same const-ref matching-path reason as above)
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  bool            anchored = false;
  mutable int     last_validated_scan = -1;
  // U3 (stage note 002): identity in the landmark index; consistency-check stamp
  uint32_t        index_gen = 0;
  mutable int     index_seen = -1;
  double          sigma_x = 0.03;  // S8 stage note 001: position allowance of the reprojection residual [m]
};

// One accepted 3D-3D match used in the ESIKF update.
struct VisualMatch
{
  Eigen::Vector3d p_body;    // current feature, IMU frame
  Eigen::Vector3d p_world;   // matched map feature, world frame
  double          sigma;     // per-match std dev [m] from the uncertainty model
  cv::Point2f     uv;        // current pixel (debug)
  int             landmark_age = 0;  // scans since the map feature was created (EA logging)
  // S1 stage note 001 (arms R, P): pixel observation, pixel noise, whether the keypoint has a depth
  Eigen::Matrix<double, 2, 1, Eigen::DontAlign> s1_uv = Eigen::Vector2d::Zero();  // unaligned: VisualMatch lives in std::vector
  double          s1_sigma_px = 0.0;
  bool            s1_has_depth = true;
  double          s8_sigma_x = 0.03;  // S8 stage note 001: the matched landmark's sigma_x
  const VisualFeatureMapPt *s29_lm = nullptr;  // S29: the matched landmark (projection association)
  cv::Mat         s29_desc;                     // S29: the current keypoint's descriptor
};

// Sampled rejected match candidate (error-analysis logging only).
struct RejectDiag
{
  int         stage;  // 0=radius 1=descriptor 2=ratio 3=residual-gate
  cv::Point2f uv;
};

class VisualManager
{
public:
  using PointCloudXYZI = pcl::PointCloud<pcl::PointXYZINormal>;

  explicit VisualManager(const VisualParams &p);

  // Must be called once with FAST-LIO's LiDAR-IMU extrinsic (p_imu = R p_lidar + t)
  // so the LiDAR->camera chain T_cam_lidar = T_cam_imu * T_imu_lidar can be formed.
  void setLidarExtrinsic(const Eigen::Matrix3d &R_imu_lidar, const Eigen::Vector3d &t_imu_lidar);

  // Image callback (any thread): keep a short buffer of recent images.
  void addImage(const cv::Mat &gray, double stamp);
  void setPump(std::function<void()> f) { pump_ = std::move(f); }  // U5S: runs pending callbacks while waiting for an image

  // Per-scan step 1 (before the ESIKF update): pick the image closest to the
  // scan end, extract keypoints, associate LiDAR depth (scan in LiDAR frame),
  // and match against the map using the IMU-propagated prior pose.
  // Fills `matches` (fixed correspondences for the whole iterated update).
  // Returns false when the visual channel has nothing to contribute.
  bool prepareFrame(double scan_end_time,
                    const PointCloudXYZI::Ptr &scan_lidar_frame,
                    const Eigen::Matrix3d &R_wb_prior,
                    const Eigen::Vector3d &t_wb_prior,
                    std::vector<VisualMatch> &matches);

  // Per-scan step 2 (after the update): insert the current frame's features
  // into the voxel map using the posterior pose. `planarity_fn` computes s_p
  // from the LiDAR map around a world point (supplied by laserMapping, which
  // owns the ikd-tree).
  void updateMap(const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb,
                 const std::function<float(const Eigen::Vector3d &)> &planarity_fn);

  // GA anchoring: LiDAR-map plane query supplied by laserMapping (owner of
  // the ikd-tree). Given a world point, fills the plane-projected point and
  // unit normal; returns |plane distance|, or <0 when no valid local plane.
  using AnchorFn = std::function<double(const Eigen::Vector3d &,
                                        Eigen::Vector3d &, Eigen::Vector3d &)>;
  void setAnchorFn(const AnchorFn &f) { anchor_fn_ = f; }
  // per-scan anchoring counters (vf_stats)
  int  anchorCreated() const { return stat_anchor_created_; }
  int  anchorRejected() const { return stat_anchor_rejected_; }
  int  anchorRetired() const { return stat_anchor_retired_; }

  // Debug accessors
  const cv::Mat &debugImage() const { return debug_img_; }
  bool  hasDebugImage() const { return !debug_img_.empty(); }
  void  mapCloud(pcl::PointCloud<pcl::PointXYZI> &cloud) const;
  int   lastNumFeatures() const { return stat_num_features_; }
  int   lastNumAssociated() const { return stat_num_assoc_; }
  int   lastNumMatches() const { return stat_num_matches_; }
  int   lastNumInliers() const { return stat_num_inliers_; }
  size_t mapSize() const { return map_.size(); }
  // S26 stage note 001 (logging only): order-independent FNV-1a hash of the landmark store
  uint64_t s26StoreHash() const;
  void setIndexLog(const std::string &dir);  // U3 stage note 002: opens the index logs (index modes only)
  double lastImageStamp() const { return last_img_stamp_; }
  double lastPrepMs() const { return stat_prep_ms_; }
  double lastExtractMs() const { return stat_extract_ms_; }
  double lastAssocMs() const { return stat_assoc_ms_; }
  double lastMatchMs() const { return stat_match_ms_; }
  double lastUpdateMapMs() const { return stat_update_map_ms_; }
  // Re-acquisition observability + trigger input
  void  setLidarBudget(int effct_feat_num) { lidar_budget_ = effct_feat_num; }
  bool  reacqActive() const { return gate_scale_ > 1.01; }
  double currentGateM() const { return prm_.match_search_radius * gate_scale_; }
  // Verified-relocalization observability
  bool   relocActive() const { return reloc_active_; }
  int    relocCandidates() const { return stat_reloc_cands_; }
  int    relocConsensus() const { return stat_reloc_consensus_; }
  bool   relocAccepted() const { return stat_reloc_accept_; }
  double relocTransformNorm() const { return stat_reloc_tnorm_; }
  double relocYawDeg() const { return stat_reloc_yaw_deg_; }
  int    relocConfirmState() const { return stat_reloc_confirm_; }  // 0 none, 1 pending, 2 confirmed

  // --- error-analysis accessors (logging only) ---
  int    rejRadius() const { return stat_rej_radius_; }
  int    rejDesc() const { return stat_rej_desc_; }
  int    rejRatio() const { return stat_rej_ratio_; }
  int    rejResid() const { return stat_rej_resid_; }
  double matchedAgeMean() const { return stat_age_mean_; }
  const std::vector<RejectDiag> &rejectDiags() const { return reject_diag_; }
  int    scanIdx() const { return scan_idx_; }

  const VisualParams &params() const { return prm_; }

  // S1 stage note 001: switches (environment; all unset = the u5s3 path)
  bool s1ImgTime() const { return s1_imgtime_; }
  bool s1DepthMap() const { return s1_depth_map_; }
  bool s1Reproj() const { return s1_reproj_; }
  bool s1AssocProj() const { return s1_assoc_proj_; }
  bool s1Any() const { return s1_imgtime_ || s1_depth_map_ || s1_reproj_ || s1_assoc_proj_; }
  // S3 stage note 001: visual-only update on LiDAR-skipped scans (LPCSF_S3_VISONLY=1, needs LPCSF_S1_RESID=reproj);
  // such a frame uses association by projection (arm P) whatever LPCSF_S1_ASSOC says
  bool s3VisOnly() const { return s3_visonly_; }
  // S5 stage note 001: landmark-creation guard; false = updateMap inserts or replaces no landmark this scan
  void s5SetCreate(bool v) { s5_create_ = v; }
  // S8 stage note 001: sigma_x given to landmarks created (or replacing) in this scan
  void s8SetCreateSigmaX(double v) { s8_create_sigma_x_ = v; }
  // S10 stage note 001: LiDAR map points (world) for the next frame; map-anchored landmarks get sigma_x s10_sigx_
  void s10SetMapPoints(std::vector<Eigen::Vector3d> &&pts) { s10_map_pts_ = std::move(pts); }
  void s10SetSigmaX(double v) { s10_sigx_ = v; }
  int  s10LastMapFeats() const { return s10_n_map_feats_; }
  int  s10LastMapIn() const { return s10_n_map_in_; }      // S10 diagnostics (deviation S10-001)
  int  s10LastMapProj() const { return s10_n_map_proj_; }
  int  s10LastMapVis() const { return s10_n_map_vis_; }
  void s29DropPending() { s29_pending_.clear(); }  // S29: no refresh without an update
  long s29Refreshed() const { return s29_n_refreshed_; }
  long s29PlaneOk() const { return s29_n_plane_ok_; }
  long s29PlaneFail() const { return s29_n_plane_fail_; }
  long s29GateRejected() const { return s29_n_gate_rej_; }
  bool s5Create() const { return s5_create_; }
  void s3SetForceProj(bool v) { s3_force_proj_ = v; }
  using RelPoseFn = std::function<bool(double, Eigen::Matrix3d &, Eigen::Vector3d &)>;
  void setRelPoseFn(const RelPoseFn &f) { s1_rel_pose_fn_ = f; }
  // arm D: add the deskewed scan (LiDAR frame at the scan end) at the posterior IMU pose to the local map
  void s1AddScan(const PointCloudXYZI::Ptr &scan_lidar, const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb,
                 double t_end);
  // arms R, P: z = pi(X_c) - u_obs at the IMU pose (R_wb, t_wb) of the scan end, camera at the image time;
  // H = dz / d(dp, dtheta). False if the landmark is not in front of the camera.
  bool s1Reprojection(const VisualMatch &m, const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb,
                      Eigen::Vector2d &z, Eigen::Matrix<double, 2, 6> *H) const;

private:
  struct VoxelKey
  {
    int x, y, z;
    bool operator==(const VoxelKey &o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct VoxelKeyHash
  {
    size_t operator()(const VoxelKey &k) const
    {
      return ((size_t)k.x * 73856093) ^ ((size_t)k.y * 19349669) ^ ((size_t)k.z * 83492791);
    }
  };

  VoxelKey toKey(const Eigen::Vector3d &p) const;
  // Wide-radius retrieval + 3D-3D RANSAC verification; fills `matches` only on
  // an accepted consensus (else leaves it empty = abstain). Returns accept flag.
  bool tryRelocalize(const Eigen::Matrix3d &R_wb_prior, const Eigen::Vector3d &t_wb_prior,
                     std::vector<VisualMatch> &matches);
  bool getClosestImage(double stamp, cv::Mat &img, double &img_stamp);
  void projectScanDepth(const PointCloudXYZI::Ptr &scan,
                        std::vector<cv::Point2f> &px, std::vector<Eigen::Vector3d> &p_cam);
  double computeSigma(float planarity, float confidence) const;

  VisualParams prm_;

  // camera model
  cv::Mat K_, D_;
  Eigen::Matrix3d R_cam_imu_;  Eigen::Vector3d t_cam_imu_;
  Eigen::Matrix3d R_imu_cam_;  Eigen::Vector3d t_imu_cam_;
  Eigen::Matrix3d R_cl_ = Eigen::Matrix3d::Identity();  // camera <- lidar
  Eigen::Vector3d t_cl_ = Eigen::Vector3d::Zero();

  std::unique_ptr<BaseExtractor> extractor_;
  double desc_gate_ = 64.0;    // resolved descriptor-distance gate (see ctor)

  std::mutex img_mtx_;
  std::deque<std::pair<double, cv::Mat>> img_buf_;
  // U5S stage note 001: scan-image pairing
  int img_sync_mode_ = 0;       // 0 arrival (baseline choice), 1 stamp
  int img_sync_variant_ = 0;    // U5S note 002: 0 closest, 1 past, 2 prev, 3 next
  bool img_sync_log_ = false;   // pairing log (LPCSF_IMG_SYNC set)
  int vis_delay_ms_ = 0;        // controlled load for tests
  std::function<void()> pump_;
  double img_last_decided_ = -1e300, img_last_bound_ = -1e300;  // last scan end decided; A stamp used (or T)
  long img_out_of_order_ = 0, img_late_ = 0, img_fallbacks_ = 0;
  std::ofstream pair_f_;
  bool selectImage(double T, cv::Mat &img, double &img_stamp);

  std::unordered_map<VoxelKey, VisualFeatureMapPt, VoxelKeyHash> map_;

  // U3 (stage note 002): landmark search switch. LPCSF_LM_SEARCH=voxel|ikdtree, LPCSF_LM_CHECK=0|1.
  // Default (voxel, no check): no index, the original voxel loop.
  typedef std::vector<std::pair<VoxelKey, const VisualFeatureMapPt *>> LmList;
  int  lm_mode_ = 0;      // 0 voxel scan, 1 ikd-Tree
  bool lm_check_ = false; // read-only comparison of both gathers at every feature
  std::unique_ptr<LandmarkIndex> lm_index_;
  uint32_t lm_gen_next_ = 1;
  // S29 plan 001: tracking through LiDAR outages (switches default off; active only on visual-only frames)
  bool s29_refresh_ = false;     // LPCSF_S29_REFRESH=1: a landmark matched on a visual-only frame takes the keypoint's
                                 // descriptor (position, identity and creation time unchanged)
  bool s29_anchor_plane_ = false;  // LPCSF_S29_ANCHOR=plane: map-anchored keypoints take the intersection of their ray
                                   // with a plane fitted to the visible map points around them (instead of the nearest point)
  bool s29_frame_visonly_ = false;
  struct S29Pending { const VisualFeatureMapPt *lm; cv::Mat desc; Eigen::Vector2d uv; double sig_px; };
  std::vector<S29Pending> s29_pending_;
  bool s29_refresh_gate_ = false;  // S29 v2, LPCSF_S29_REFRESH_GATE=1: refresh only if the posterior reprojection
                                   // residual of the match is <= max(3 px, 2 sigma_px) (the update agrees with it)
  double s29_sig_ang_ = -1.0;      // S29 v2, LPCSF_S29_ANCHOR_SIGANG=<deg>: sigma_x of a map-anchored landmark =
                                   // sqrt(sigx^2 + (range * ang / max(|cos incidence|, 0.3))^2)
  long s29_n_gate_rej_ = 0;
  long s29_n_refreshed_ = 0, s29_n_plane_ok_ = 0, s29_n_plane_fail_ = 0;
  // S27 stage note 001 (logging only; no effect on matching, the store or the estimate): landmark-record logger
  struct S27Rec
  {
    uint32_t gen; VoxelKey key; Eigen::Vector3d p; cv::Mat desc; int created_scan; int last_matched_scan;
    float confidence; double sigma_x;
  };
  bool s27_on_ = false, s27_snapped_ = false;
  double s27_t_snap_ = 0.0, s27_t_from_ = 0.0, s27_t_to_ = 0.0, s27_cur_t_ = 0.0;
  std::vector<S27Rec> s27_snap_;
  std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash> s27_grid_;  // 1-m cells -> snapshot indices
  std::unordered_map<long long, std::pair<Eigen::Matrix3d, Eigen::Vector3d>> s27_ref_;  // round(t * 1e4) -> reference pose
  std::vector<double> s27_frame_t_;  // scan end time per scan_idx_
  std::ofstream s27_snap_f_, s27_feat_f_, s27_rec_f_, s27_repl_f_;
  void s27Snapshot(double t);
  void s27Log(double t, const std::vector<cv::KeyPoint> &kps, const cv::Mat &descs, const std::vector<cv::Point2f> &lpx,
              const std::vector<Eigen::Vector3d> &lp_cam, const Eigen::Matrix3d &R_pr, const Eigen::Vector3d &t_pr,
              const std::vector<VisualMatch> &matches);
  long lm_stale_ = 0;     // tree points of replaced or erased landmarks since the last full rebuild
  int  lm_check_stamp_ = 0;
  long lm_frame_features_ = 0, lm_frame_diffs_ = 0, lm_total_diffs_ = 0, lm_diffs_written_ = 0;
  long lm_cons_valid_ = -1, lm_cons_stale_ = -1, lm_cons_dups_ = -1, lm_cons_missing_ = -1, lm_cons_stale_expected_ = -1;
  int  lm_cons_ok_ = -1;
  double lm_gather_voxel_ms_ = 0.0, lm_gather_tree_ms_ = 0.0, lm_consistency_ms_ = 0.0, lm_index_update_ms_ = 0.0;
  std::vector<LmHit> lm_hits_;
  LmList lm_list_voxel_, lm_list_tree_, lm_list_check_;
  std::ofstream lm_stats_, lm_diffs_;
  void lmCheckFeature(const VoxelKey &c, int R, size_t feat);
  void lmCheckConsistency();
  void lmUpdateIndex();
  // U5 stage note 001 (read-only comparison logger)
  void u5Compare(size_t i, const Eigen::Vector3d &p_w_pred, const VisualFeatureMapPt *best, const VisualFeatureMapPt *second,
                 double best_d, double second_d, const VoxelKey &best_key,
                 const u5::Best2<VisualFeatureMapPt, VoxelKey> &alt, int n_cand, int n_gate, double gate_residual);
  void u5WriteFrame(const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb);

  // current frame (between prepareFrame and updateMap)
  std::vector<VisualFeatureFrame> cur_feats_;

  // S1 stage note 001: state of the four arms (all inert unless their switch is set)
  bool prepareFrameImpl(double scan_end_time, const PointCloudXYZI::Ptr &scan_lidar_frame,
                        const Eigen::Matrix3d &R_wb_prior, const Eigen::Vector3d &t_wb_prior,
                        std::vector<VisualMatch> &matches);
  void s1WriteFrame(double scan_end_time);
  bool s1_imgtime_ = false, s1_depth_map_ = false, s1_reproj_ = false, s1_assoc_proj_ = false;
  bool s3_visonly_ = false, s3_force_proj_ = false;  // S3 stage note 001
  bool s5_create_ = true;  // S5 stage note 001
  double s8_create_sigma_x_ = 0.03;  // S8 stage note 001
  std::vector<Eigen::Vector3d> s10_map_pts_;  // S10 stage note 001
  double s10_sigx_ = 0.10;
  int    s10_n_map_feats_ = 0;
  int    s10_n_map_in_ = 0, s10_n_map_proj_ = 0, s10_n_map_vis_ = 0;
  int    s10_n_kp_cand_ = 0, s10_n_rej_desc_ = 0, s10_n_rej_ratio_ = 0;  // S10-001 diagnostics (P branch)
  bool projAssocNow() const { return s1_assoc_proj_ || s3_force_proj_; }
  int  s1_edge_rule_ = 0;  // 0 E0 none, 1 E1 spread > 0.5 m, 2 E2 spread > max(0.2 m, 0.1 d)  (LPCSF_S1_EDGE)
  RelPoseFn s1_rel_pose_fn_;
  s1::Fisheye s1_cam_;
  s1::ImageTimeCamera s1_tc_;  // camera at the image time (R_d, p_d of this frame; identity unless arm T)
  Eigen::Matrix3d R_il_ = Eigen::Matrix3d::Identity();  // imu <- lidar
  Eigen::Vector3d t_il_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d s1_Rcl_ = Eigen::Matrix3d::Identity();  // camera <- lidar used by projectScanDepth (= R_cl_ unless T)
  Eigen::Vector3d s1_tcl_ = Eigen::Vector3d::Zero();
  struct S1MapPt { Eigen::Vector3d p; double t; };
  std::unordered_map<VoxelKey, S1MapPt, VoxelKeyHash> s1_map_;            // arm D: one point per 5-cm voxel
  std::deque<std::pair<double, std::vector<VoxelKey>>> s1_map_scans_;      // keys written per scan (expiry)
  std::ofstream s1_frame_f_;
  bool   s1_frame_valid_ = false;
  double s1_img_stamp_ = -1.0;
  int    s1_relpose_ok_ = 0;
  int    s1_n_kp_ = 0, s1_n_cur_ = 0, s1_n_map_any_ = 0, s1_n_map_used_ = 0, s1_n_edge_rej_ = 0, s1_n_render_ = 0;
  int    s1_n_lm_proj_ = 0, s1_n_pairs_ = 0, s1_n_pre_gate_ = 0, s1_n_px_gate_ = 0, s1_n_nodepth_ = 0;
  double s1_med_r_px_ = -1.0, s1_ms_depth_ = 0.0, s1_ms_assoc_ = 0.0;

  // U5 stage note 001: switches and the read-only comparison logger
  int  u5_gate_mode_ = 0;        // 1: best/second and ratio only among in-gate candidates (candidate G)
  bool u5_lifecycle_ = false;    // candidate L (no insertion for accepted matches; never overwrite)
  bool u5_log_ = false;
  double u5_t_ = 0.0;
  std::vector<char> u5_matched_;          // per current feature: accepted as a match this frame
  std::vector<VoxelKey> u5_match_key_;    // key of the matched landmark
  struct U5Event { int feat; int cur_reason, gate_reason; double cur_best_d, cur_second_d, gate_best_d, gate_second_d,
                   cur_best_dist, gate_best_dist, cur_second_dist, gate_second_dist; int n_cand, n_gate, cur_age, gate_age;
                   Eigen::Vector3d p_body, p_cur, p_gate; bool has_cur, has_gate; };
  std::vector<U5Event> u5_events_;
  std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> u5_acc_;   // driving accepts: p_body, landmark p_world
  long u5_n_cand_feats_ = 0, u5_cur_acc_ = 0, u5_gate_acc_ = 0, u5_gate_only_resid_ = 0, u5_gate_only_ratio_ = 0,
       u5_gate_only_other_ = 0, u5_cur_only_ = 0, u5_diff_lm_ = 0;
  std::ofstream u5_gate_f_, u5_frame_f_, u5_life_f_;

  cv::Mat debug_img_;
  double last_img_stamp_ = -1.0;
  int stat_num_features_ = 0, stat_num_assoc_ = 0, stat_num_matches_ = 0, stat_num_inliers_ = 0;
  // wall-time of the last prepareFrame (total + stages) and updateMap, in ms
  double stat_prep_ms_ = 0.0, stat_extract_ms_ = 0.0, stat_assoc_ms_ = 0.0,
         stat_match_ms_ = 0.0, stat_update_map_ms_ = 0.0;

  // re-acquisition state (all inert unless prm_.reacq_enable)
  int    lidar_budget_ = -1;    // previous scan's effct_feat_num (set externally)
  double ema_inliers_ = -1.0;   // EMA of recent inlier counts (alpha 0.3)
  double gate_scale_ = 1.0;     // current gate inflation factor (>=1)
  int    reacq_hold_ = 0;       // frames to hold the gate after recovery

  // verified-relocalization state (all inert unless prm_.reloc_enable)
  bool   reloc_active_ = false;      // currently in starvation/verify mode
  int    reloc_starved_count_ = 0;   // consecutive starved frames (hysteresis)
  int    reloc_cooldown_ = 0;        // frames until the next verification attempt
  int    stat_reloc_cands_ = 0;
  int    stat_reloc_consensus_ = 0;
  bool   stat_reloc_accept_ = false;
  double stat_reloc_tnorm_ = 0.0;
  double stat_reloc_yaw_deg_ = 0.0;
  int    stat_reloc_confirm_ = 0;

  // GA anchoring state
  AnchorFn anchor_fn_;
  int    stat_anchor_created_ = 0;   // per updateMap call
  int    stat_anchor_rejected_ = 0;  // per updateMap call
  int    stat_anchor_retired_ = 0;   // per prepareFrame call

  // --- error-analysis state (logging only) ---
  int    scan_idx_ = 0;             // prepareFrame counter (landmark age unit)
  int    stat_rej_radius_ = 0;      // candidate-level: outside gate radius
  int    stat_rej_desc_ = 0;        // feature-level: best descriptor over gate
  int    stat_rej_ratio_ = 0;       // feature-level: Lowe ratio failed
  int    stat_rej_resid_ = 0;       // feature-level: 3D residual gate failed
  double stat_age_mean_ = 0.0;      // mean landmark age of accepted matches
  std::vector<RejectDiag> reject_diag_;  // 1-in-10 sampled rejects (per frame)

  // pending hypothesis for temporal-consistency confirmation (correction form:
  // dt = t_hyp - t_prior, dR = R_hyp * R_prior^T — comparable across attempts)
  bool            pend_valid_ = false;
  int             pend_age_ = 0;
  Eigen::Vector3d pend_dt_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d pend_dR_ = Eigen::Matrix3d::Identity();
};

#endif  // FAST_LIO_VISUAL_MANAGER_H
