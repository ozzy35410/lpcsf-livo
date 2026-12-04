// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <cctype>
#include <cstdlib>  // U3 stage note 003: getenv
#include <lpcsf_vupd.h>  // U3 stage note 005
#include <csignal>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <ros/callback_queue.h>  // U5S stage note 001
#include <Eigen/Core>
#include "IMU_Processing.hpp"
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <livox_ros_driver/CustomMsg.h>
#include "preprocess.h"
#include <deque>  // S5 stage note 001
#include <ikd-Tree/ikd_Tree.h>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/Image.h>
#include "visual/visual_manager.h"
#include "dcreg/dcreg_diagnostics.h"

#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)

/*** S1b stage note 001 (S1B_STAGE_NOTE_001.md): two LiDAR switches, both off by default.
     LPCSF_S1B_PLANE_THR=<m>  plane-fit threshold of the LiDAR point-to-plane association (default 0.1f; the two
                              visual-anchoring esti_plane calls keep 0.1f).
     LPCSF_S1B_NOISE=ptpl     per-row noise sigma^2 = LASER_POINT_COV + n^T Sigma_p n + s^2, rows whitened by
                              sqrt(LASER_POINT_COV / sigma^2): Sigma_p from 2 cm range and 0.05 deg bearing noise
                              (FAST-LIVO2 HILTI22 dept_err/beam_err; s1b_calc_body_cov follows its calcBodyCov),
                              rotated to the world; s^2 = mean squared distance of the 5 neighbours to their plane.
     With both unset the code path and all values are those of u5s3.
     S1b stage note 003: LPCSF_S1B_RENORM=1 (needs LPCSF_S1B_NOISE=ptpl) rescales the row weights of each update call so
     that their mean square over the effective rows is 1 (relative weighting kept, total weight that of equal rows).
     Unset = the S1b build. ***/
static bool  s1b_noise_en = false;
static bool  s1b_renorm_en = false;
static float s1b_plane_thr = 0.1f;
static std::vector<double> s1b_w_point, s1b_w_row;
static void s1b_calc_body_cov(const Eigen::Vector3d &pb_in, double range_inc, double degree_inc, Eigen::Matrix3d &cov)
{
    Eigen::Vector3d pb = pb_in;
    if (pb[2] == 0) pb[2] = 0.0001;
    const double range = pb.norm();
    const double range_var = range_inc * range_inc;
    const double s = std::sin(degree_inc * M_PI / 180.0);
    Eigen::Matrix2d direction_var;
    direction_var << s * s, 0, 0, s * s;
    Eigen::Vector3d direction = pb.normalized();
    Eigen::Matrix3d direction_hat;
    direction_hat << 0, -direction(2), direction(1), direction(2), 0, -direction(0), -direction(1), direction(0), 0;
    Eigen::Vector3d base_vector1(1, 1, -(direction(0) + direction(1)) / direction(2));
    base_vector1.normalize();
    Eigen::Vector3d base_vector2 = base_vector1.cross(direction);
    base_vector2.normalize();
    Eigen::Matrix<double, 3, 2> N;
    N << base_vector1(0), base_vector2(0), base_vector1(1), base_vector2(1), base_vector1(2), base_vector2(2);
    Eigen::Matrix<double, 3, 2> A = range * direction_hat * N;
    cov = direction * range_var * direction.transpose() + A * direction_var * A.transpose();
}
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
int lidar_type;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::Quaternion geoQuat;
geometry_msgs::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());

/*** FAST-LIO-VF: visual feature channel ***/
shared_ptr<VisualManager> p_vis = nullptr;
bool vis_en = false;
std::vector<VisualMatch> vis_matches;   // fixed correspondences for the current iterated update
std::ofstream fout_vf_stats;

/*** Error-analysis logging (all inert unless error_analysis/log_en or
     error_analysis/lidar_stats is set; diagnostics are computed on the FIRST
     h_share_model call per scan only, i.e. with the PRIOR state/covariance —
     the prior-P NIS convention). ***/
bool ea_log_en = false;         // per-match diagnostics + vf_stats extras
bool lidar_stats_en = false;    // LiDAR-only I_L logging (works with vis off)
bool ea_first_call = false;     // set true per scan before the iterated update
std::ofstream fout_ea_match, fout_lidar_stats;
/*** Stage 6: covariance and LiDAR-information logging (default OFF, logging only;
     nothing here feeds back into the estimator). ***/
bool cov_log_en = false;
bool cov_first_call = false;
int  cov_first_effct = -1;
Eigen::Matrix<double, 6, 6> cov_IL = Eigen::Matrix<double, 6, 6>::Zero();
std::ofstream fout_cov;
double ea_nis_mean = 0, ea_nis_max = 0, ea_geom_mean = 0, ea_upd_norm = 0;
double ea_il_eigmin = 0, ea_il_effrank = 0, ea_iv_eigmax = 0, ea_iv_along_weak = 0;
double ea_il_pos_eigmin = 0, ea_iv_pos_eigmin = 0;
// U3 stage note 003: information logger (LPCSF_INFO_LOG=1). Reads h_x and h only; first and last valid call.
bool info_log_en = false;
std::ofstream fout_info;
int info_calls = 0, info_nl_first = 0, info_nv_first = 0, info_nl_last = 0, info_nv_last = 0;
Eigen::Matrix<double, 6, 6> info_IL_first, info_IV_first, info_IL_last, info_IV_last;
Eigen::Matrix<double, 6, 1> info_gL_first, info_gV_first, info_gL_last, info_gV_last;
// U3 stage note 005: velocity-update decomposition logger (LPCSF_VUPD_LOG=1)
bool vupd_log_en = false;
std::ofstream fout_vupd_iter, fout_vupd_scan;
Eigen::Vector3d vupd_p_prior, vupd_v_prior;

/*** LPCSF Step-1 DCReg diagnostics. This path is default OFF and observation
     only: none of its outputs feed correspondence selection or the ESIKF. ***/
bool dcreg_log_en = false;
bool dcreg_first_call = false;
std::uint64_t dcreg_scan_index = 0;
std::uint64_t dcreg_current_scan_index = 0;
std::size_t dcreg_current_raw_count = 0;
int dcreg_model_call_index = 0;
std::vector<dcreg::CandidateObservation> dcreg_candidates;
std::vector<int> dcreg_accepted_indices;
dcreg::CsvLogger dcreg_logger;
std::string dcreg_source_sha256 = "UNSPECIFIED";
std::string dcreg_config_sha256 = "UNSPECIFIED";
std::string dcreg_binary_sha256 = "UNSPECIFIED";
std::string dcreg_launch_sha256 = "UNSPECIFIED";
bool dcreg_candidate_sidecar_en = false;
double dcreg_bag_start_time_s = std::numeric_limits<double>::quiet_NaN();
double dcreg_bag_duration_s = std::numeric_limits<double>::quiet_NaN();
double dcreg_candidate_window_start_s = 0.0;
double dcreg_candidate_window_end_s = 0.0;

static dcreg::ScanContext make_dcreg_context(const state_ikfom &state,
                                              std::size_t raw_count,
                                              std::size_t downsampled_count)
{
    dcreg::ScanContext context;
    context.scan_index = dcreg_current_scan_index;
    context.sensor_time = Measures.lidar_end_time;
    context.bag_start_time = dcreg_bag_start_time_s;
    context.bag_duration = dcreg_bag_duration_s;
    context.bag_relative_time = Measures.lidar_end_time - dcreg_bag_start_time_s;
    context.raw_deskewed_count = raw_count;
    context.downsampled_count = downsampled_count;
    context.R_WI = state.rot.toRotationMatrix();
    context.t_WI = state.pos;
    context.R_IL = state.offset_R_L_I.toRotationMatrix();
    context.t_IL = state.offset_T_L_I;
    context.extrinsic_estimation_enabled = extrinsic_est_en;
    return context;
}

static bool is_sha256_hex(const std::string &value)
{
    if (value.size() != 64)
        return false;
    for (char character : value)
        if (!std::isxdigit(static_cast<unsigned char>(character)))
            return false;
    return true;
}

/*** Design-validation candidates (config-gated, default OFF; see
     PLAN_POST_ERROR_ANALYSIS_DESIGN.md).
     A: frame-level NIS abstention — mean per-match NIS (NOMINAL sigma,
        prior P, first call per scan) > thresh  =>  drop ALL visual rows
        this scan. Pre-registered thresh 5.5 (exp01 frame-level p97.5).
     B: conservative sparse visual update — keep 1..(min_matches-1)
        matches with sigma inflated by sqrt(min_matches/n) (total visual
        information scales as n^2/min_matches nominal-match units);
        a VISUAL-ONLY update (effct<1) additionally requires A enabled,
        frame not abstained, and >= sparse_solo_min kept matches. ***/
bool   nis_gate_en = false;
double nis_gate_frame_thresh = 5.5;
bool   sparse_update_en = false;
int    sparse_solo_min = 3;
bool   dv_first_call = false;         // set per scan before the update
bool   dv_frame_abstain = false;      // A's decision (cached across iterations)
int    dv_n_vis_eff = 0;              // visual rows used this scan
double dv_sigma_scale = 1.0;          // B's inflation factor
std::vector<double> dv_nis_cache;     // per-match NIS from the pre-pass
/*** S3 stage note 001: with LPCSF_S3_VISONLY=1 (visual manager switch), a scan that the LiDAR path would skip
     (empty after preprocessing, or fewer than 5 points after downsampling) becomes a visual-only update when the
     map exists and association by projection finds at least min_matches landmarks; otherwise it is skipped as
     before. No LiDAR rows, no LiDAR map insertion on such a scan. Unset = the s1 build. ***/
bool   s3_visonly_scan = false;       // this scan is a visual-only update
/*** S5 stage note 001 (both default off):
     LPCSF_S5_GUARD=create  a scan is LiDAR-weak if its first-call LiDAR position information after eliminating rotation
                            (smallest eigenvalue, rows / LASER_POINT_COV as cov_stats IL) is below 0.3 x the median over
                            the preceding 120 s (at least 50 scans; scans without LiDAR rows are not counted); on a
                            LiDAR-weak scan the visual map creates and replaces no landmark (matching is unchanged).
     LPCSF_S5_HUBER=<nis>   sets visual/match_huber_nis (per-match sigma inflation sqrt(NIS / nis) above it). ***/
/*** S10 stage note 001 (all default off; need LPCSF_S3_VISONLY=1):
     LPCSF_S10_MAPLM=1    on a visual-only (LiDAR-skipped) scan, LiDAR map points within 20 m of the IMU position are
                          given to the visual manager; keypoints without depth are anchored to them (landmark at the map
                          point), also when the scan is then skipped for lack of matches
     LPCSF_S10_SIGX=<m>   sigma_x of map-anchored landmarks (default 0.10 m)
     LPCSF_S10_MINM=<n>   minimum matches for a visual-only update (default: visual/min_matches) ***/
/*** S26 stage note 001 (all default off):
     LPCSF_S26_VISW0=<a>:<b>  on scans whose lidar_end_time is in [a, b) (absolute seconds) the visual rows of the
                              update carry zero information (H and z rows set to zero). Image pairing, extraction,
                              matching, gates, NIS, logging and landmark maintenance run unchanged.
     LPCSF_S26_STATELOG=1     s26_state.csv, one row per scan (logging only): prior and posterior full state (%.17g),
                              FNV-1a hashes of the full prior and posterior covariance, of the landmark store after
                              its update and of the points added to the LiDAR map in the scan. ***/
bool     s26_w0_set = false;
double   s26_w0_a = 0.0, s26_w0_b = 0.0;
bool     s26_vis_off = false;        // per scan
bool     s26_log_en = false;
uint64_t s26_map_hash = 0;           // points added to the LiDAR map in this scan
int      s26_map_added = 0;
std::ofstream fout_s26;
static inline void s26_mix(uint64_t &h, const void *p, size_t n)
{
    const unsigned char *b = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
}
bool   s10_maplm = false;
int    s10_raw_matches = 0;   // S10-001 diagnostics: matches before the minimum is applied
int    s10_minm = 0;
bool   s10_sigx_set = false;
double s10_sigx_val = 0.10;
int    s5_guard_mode = 0;
bool   s5_first_call = false;
double s5_lambda = -1.0;
std::deque<std::pair<double, double>> s5_hist;
std::ofstream fout_s5;
std::ofstream fout_s3;                // s3_frames.csv (only with the switch)

/*** GA round (all default OFF; defaults are bit-compatible):
     per-match robust NIS down-weighting — bounded influence instead of the
        frame gate's all-or-nothing trigger (sigma *= sqrt(nis/thresh) above
        the threshold; NIS itself stays nominal);
     bounded degeneracy-aware directional weighting — visual rows are boosted
        only along the LiDAR position-information's weak eigen-directions,
        capped, zero effect in healthy geometry. ***/
double match_huber_nis = 0.0;         // >0 enables the per-match robust gate
bool   degen_weight_en = false;
double degen_eig_floor = 0.0;         // weak dir: LiDAR pos-info eigenvalue below this
double degen_boost_cap = 3.0;         // max information boost along a weak direction
std::vector<double> dv_huber_scale;   // per-match sigma inflation (pre-pass, cached)
int    dv_huber_hits = 0;             // matches down-weighted this scan
M3D    dv_degen_Wsqrt = M3D::Identity();  // sqrt of the directional weight (per scan)
int    dv_degen_weak = 0;             // weak-direction count this scan
double dv_degen_boost_max = 1.0;      // largest boost applied this scan

/*** GA divergence brake (safety layer, default OFF; latched, no state reset).
     OFF in all scientific arms — dedicated comparison only. ***/
bool   brake_en = false;
double brake_rate_mps = 6.0;          // sustained path-rate trigger (frozen at GA-5)
int    brake_frames = 10;             // consecutive scans above rate to latch
bool   brake_active = false;
int    brake_over_count = 0;
V3D    brake_last_pos = V3D::Zero();
double brake_last_time = -1.0;

// nearest-plane distance of a world point in the ikd-tree (EA logging)
static double ea_nearest_plane_dist(const V3D &p_w);
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(msg->header.stamp.toSec());
    last_timestamp_lidar = msg->header.stamp.toSec();
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver::CustomMsg::ConstPtr &msg) 
{
    mtx_buffer.lock();
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }
    last_timestamp_lidar = msg->header.stamp.toSec();
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);
    
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in) 
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    msg->header.stamp = ros::Time().fromSec(msg_in->header.stamp.toSec() - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    double timestamp = msg->header.stamp.toSec();

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

/*** FAST-LIO-VF: camera image callback ***/
void img_cbk(const sensor_msgs::Image::ConstPtr &msg)
{
    if (!vis_en || !p_vis) return;
    cv_bridge::CvImageConstPtr cv_ptr;
    try
    {
        cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::MONO8);
    }
    catch (const cv_bridge::Exception &e)
    {
        ROS_WARN_THROTTLE(5.0, "[visual] cv_bridge failed on %s: %s", msg->encoding.c_str(), e.what());
        return;
    }
    p_vis->addImage(cv_ptr->image.clone(), msg->header.stamp.toSec());
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();


        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            ROS_WARN("Too few input point cloud!\n");
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }
        if(lidar_type == MARSIM)
            lidar_end_time = meas.lidar_beg_time;

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = imu_buffer.front()->header.stamp.toSec();
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = imu_buffer.front()->header.stamp.toSec();
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    if (s26_log_en)  // S26 stage note 001 (logging only): the points given to the LiDAR map, in order
    {
        uint64_t h = 1469598103934665603ULL;
        for (const auto &pt : PointToAdd) { s26_mix(h, &pt.x, sizeof(float)); s26_mix(h, &pt.y, sizeof(float)); s26_mix(h, &pt.z, sizeof(float)); }
        h ^= 0xA5A5A5A5ULL;
        for (const auto &pt : PointNoNeedDownsample) { s26_mix(h, &pt.x, sizeof(float)); s26_mix(h, &pt.y, sizeof(float)); s26_mix(h, &pt.z, sizeof(float)); }
        s26_map_hash = h;
        s26_map_added = (int)(PointToAdd.size() + PointNoNeedDownsample.size());
    }
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher & pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull.publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(const ros::Publisher & pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect.publish(laserCloudFullRes3);
}

void publish_map(const ros::Publisher & pubLaserCloudMap)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const ros::Publisher & pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);// ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform                   transform;
    tf::Quaternion                  q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, \
                                    odomAftMapped.pose.pose.position.y, \
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "body" ) );
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    const int dcreg_call_index = dcreg_log_en ? dcreg_model_call_index++ : -1;
    const bool dcreg_fresh_association = ekfom_data.converge;
    const bool dcreg_now = dcreg_log_en && dcreg_first_call
                            && dcreg_fresh_association;
    if (dcreg_log_en)
        dcreg_accepted_indices.clear();
    if (dcreg_now)
    {
        dcreg_first_call = false;
        dcreg_candidates.assign(feats_down_size, dcreg::CandidateObservation());
    }
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0; 
    if (s1b_noise_en) s1b_w_point.assign(feats_down_size, 1.0);  // S1b

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
            if (dcreg_now)
            {
                dcreg::CandidateObservation &observation = dcreg_candidates[i];
                observation.neighbor_count = static_cast<int>(points_near.size());
                if (points_near.size() < NUM_MATCH_POINTS)
                {
                    observation.stage = dcreg::CandidateStage::NN_COUNT;
                }
                else
                {
                    observation.farthest_sq_distance =
                        static_cast<double>(pointSearchSqDis[NUM_MATCH_POINTS - 1]);
                    if (pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5)
                        observation.stage = dcreg::CandidateStage::NN_DISTANCE;
                }
            }
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, s1b_plane_thr))  // S1b: 0.1f unless LPCSF_S1B_PLANE_THR is set
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float score = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (dcreg_now)
            {
                dcreg::CandidateObservation &observation = dcreg_candidates[i];
                const V3D normal_world(pabcd(0), pabcd(1), pabcd(2));
                const V3D point_imu = s.offset_R_L_I * p_body + s.offset_T_L_I;
                const V3D lever_world = s.rot * point_imu;
                observation.stage = dcreg::CandidateStage::SCORE;
                observation.signed_residual = static_cast<double>(pd2);
                observation.score = static_cast<double>(score);
                observation.lever_world = lever_world;
                observation.normal_world = normal_world;
                observation.jacobian_world.head<3>() = lever_world.cross(normal_world);
                observation.jacobian_world.tail<3>() = normal_world;
            }

            if (score > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
                if (s1b_noise_en)  // S1b noise model: weight of this row
                {
                    const V3D n_w(pabcd(0), pabcd(1), pabcd(2));
                    double s2 = 0.0;
                    for (int j = 0; j < NUM_MATCH_POINTS; j++)
                    {
                        const double dj = pabcd(0) * points_near[j].x + pabcd(1) * points_near[j].y + pabcd(2) * points_near[j].z + pabcd(3);
                        s2 += dj * dj;
                    }
                    s2 /= NUM_MATCH_POINTS;
                    M3D cov_l;
                    s1b_calc_body_cov(p_body, 0.02, 0.05, cov_l);
                    const V3D n_l = (s.rot * s.offset_R_L_I).conjugate() * n_w;
                    const double sigma2 = LASER_POINT_COV + n_l.dot(cov_l * n_l) + s2;
                    s1b_w_point[i] = std::sqrt(LASER_POINT_COV / sigma2);
                }
                if (dcreg_now)
                    dcreg_candidates[i].stage = dcreg::CandidateStage::ACCEPTED;
            }
        }
        else if (dcreg_now)
        {
            dcreg_candidates[i].stage = dcreg::CandidateStage::PLANE_FIT;
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            if (dcreg_log_en)
                dcreg_accepted_indices.push_back(i);
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            if (s1b_noise_en) { if ((int)s1b_w_row.size() <= effct_feat_num) s1b_w_row.resize(effct_feat_num + 1); s1b_w_row[effct_feat_num] = s1b_w_point[i]; }  // S1b
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }
    if (s1b_noise_en && s1b_renorm_en && effct_feat_num > 0)  // S1b note 003: mean squared row weight = 1
    {
        double m2 = 0.0;
        for (int k = 0; k < effct_feat_num; k++) m2 += s1b_w_row[k] * s1b_w_row[k];
        m2 /= effct_feat_num;
        if (m2 > 0.0)
        {
            const double c = 1.0 / std::sqrt(m2);
            for (int k = 0; k < effct_feat_num; k++) s1b_w_row[k] *= c;
        }
    }
    const double dcreg_association_elapsed_ms =
        dcreg_now ? 1000.0 * (omp_get_wtime() - match_start) : 0.0;

    /*** DV pre-pass (first call per scan, prior state/P): per-match NIS with
         NOMINAL sigma; candidate A's frame-level abstention decision; B's
         sparse sigma scale. Cached across the iterated update so the row
         layout stays fixed. Runs when a candidate or EA logging needs it. ***/
    const int n_vis_raw = vis_en ? (int)vis_matches.size() : 0;
    if (dv_first_call)
    {
        dv_first_call = false;
        dv_frame_abstain = false;
        dv_sigma_scale = 1.0;
        dv_nis_cache.assign(n_vis_raw, -1.0);
        dv_huber_scale.assign(n_vis_raw, 1.0);
        dv_huber_hits = 0;
        if (n_vis_raw > 0 && (nis_gate_en || ea_log_en || match_huber_nis > 0.0))
        {
            const M3D R_wb0 = s.rot.toRotationMatrix();
            Eigen::Matrix<double, 6, 6> P66 = kf.get_P().block<6, 6>(0, 0);
            double nis_sum = 0;
            for (int m = 0; m < n_vis_raw; m++)
            {
                const VisualMatch &vm = vis_matches[m];
                if (p_vis->s1Reproj())
                {   // S1 stage note 001 (arm R): NIS of the 2-row pixel residual with the prior covariance
                    Eigen::Vector2d z2;
                    Eigen::Matrix<double, 2, 6> H2;
                    if (p_vis->s1Reprojection(vm, R_wb0, s.pos, z2, &H2))
                    {
                        const Eigen::Matrix2d S2 = H2 * P66 * H2.transpose() + vm.s1_sigma_px * vm.s1_sigma_px * Eigen::Matrix2d::Identity();
                        dv_nis_cache[m] = z2.transpose() * S2.ldlt().solve(z2);
                    }
                    else dv_nis_cache[m] = -1.0;
                    nis_sum += std::max(0.0, dv_nis_cache[m]);
                    if (match_huber_nis > 0.0 && dv_nis_cache[m] > match_huber_nis)
                    {
                        dv_huber_scale[m] = sqrt(dv_nis_cache[m] / match_huber_nis);
                        dv_huber_hits++;
                    }
                    continue;
                }
                V3D e = R_wb0 * vm.p_body + s.pos - vm.p_world;
                M3D pbs; pbs << SKEW_SYM_MATRX(vm.p_body);
                Eigen::Matrix<double, 3, 6> Hi;
                Hi.block<3, 3>(0, 0) = M3D::Identity();
                Hi.block<3, 3>(0, 3) = -R_wb0 * pbs;
                M3D S = Hi * P66 * Hi.transpose() + vm.sigma * vm.sigma * M3D::Identity();
                dv_nis_cache[m] = e.transpose() * S.ldlt().solve(e);
                nis_sum += dv_nis_cache[m];
                // GA per-match robust down-weighting (bounded influence)
                if (match_huber_nis > 0.0 && dv_nis_cache[m] > match_huber_nis)
                {
                    dv_huber_scale[m] = sqrt(dv_nis_cache[m] / match_huber_nis);
                    dv_huber_hits++;
                }
            }
            if (nis_gate_en && nis_sum / n_vis_raw > nis_gate_frame_thresh)
                dv_frame_abstain = true;
        }
        dv_n_vis_eff = dv_frame_abstain ? 0 : n_vis_raw;
        const int mm = p_vis ? p_vis->params().min_matches : 5;
        if (sparse_update_en && dv_n_vis_eff > 0 && dv_n_vis_eff < mm)
            dv_sigma_scale = sqrt((double)mm / (double)dv_n_vis_eff);

        /*** GA degeneracy weighting: eigendecompose the LiDAR position-block
             information (sum n n^T / LASER_POINT_COV over the point-to-plane
             normals — the same quantity as EA's IL position block) and build
             the sqrt directional weight applied to visual rows. Need-based
             boost, capped: boost_k = min(cap, floor/eig_k). ***/
        dv_degen_Wsqrt = M3D::Identity();
        dv_degen_weak = 0;
        dv_degen_boost_max = 1.0;
        if (degen_weight_en && degen_eig_floor > 0.0 && effct_feat_num > 0 &&
            dv_n_vis_eff > 0)
        {
            M3D A = M3D::Zero();
            for (int i = 0; i < effct_feat_num; i++)
            {
                const PointType &np = corr_normvect->points[i];
                V3D n(np.x, np.y, np.z);
                A += n * n.transpose();
            }
            A /= LASER_POINT_COV;
            Eigen::SelfAdjointEigenSolver<M3D> es(A);
            for (int k = 0; k < 3; k++)
            {
                const double ev = es.eigenvalues()(k);
                if (ev < degen_eig_floor)
                {
                    const double boost =
                        std::min(degen_boost_cap, degen_eig_floor / std::max(ev, 1e-9));
                    const V3D v = es.eigenvectors().col(k);
                    dv_degen_Wsqrt += (sqrt(boost) - 1.0) * v * v.transpose();
                    dv_degen_weak++;
                    dv_degen_boost_max = std::max(dv_degen_boost_max, boost);
                }
            }
        }
    }
    const int n_vis = dv_n_vis_eff;

    // Original early return, now guarded: a VISUAL-ONLY update is permitted
    // only when B and A are both enabled, the frame is not abstained, and
    // enough NIS-passing matches exist (pre-registered safety coupling).
    if (effct_feat_num < 1)
    {
        const bool visual_only_ok = (sparse_update_en && nis_gate_en &&
                                    !dv_frame_abstain && n_vis >= sparse_solo_min) ||
                                    (s3_visonly_scan && n_vis > 0);  // S3 stage note 001
        if (!visual_only_ok)
        {
            const dcreg::RecordStatus dcreg_record_status =
                (!dcreg_fresh_association || extrinsic_est_en)
                    ? dcreg::RecordStatus::INVALID
                    : dcreg::RecordStatus::ZERO_EFFECTIVE;
            const std::string dcreg_status_reason =
                !dcreg_fresh_association ? "FIRST_CALL_WITHOUT_FRESH_ASSOCIATION"
                : extrinsic_est_en ? "EXTRINSIC_ESTIMATION_ENABLED"
                                   : "NO_EFFECTIVE_ROWS";
            if (dcreg_now)
            {
                const dcreg::ScanContext context = make_dcreg_context(
                    s, dcreg_current_raw_count, static_cast<std::size_t>(feats_down_size));
                dcreg_logger.stageFirstCall(
                    context, dcreg_candidates, nullptr, 0,
                    dcreg_call_index, dcreg_record_status, dcreg_status_reason,
                    dcreg_association_elapsed_ms);
            }
            if (dcreg_log_en)
            {
                const dcreg::ScanContext context = make_dcreg_context(
                    s, dcreg_current_raw_count, static_cast<std::size_t>(feats_down_size));
                dcreg_logger.stageIteration(
                    context, nullptr, 0, dcreg_accepted_indices,
                    dcreg_call_index, dcreg_fresh_association,
                    dcreg_record_status, dcreg_status_reason);
            }
            ekfom_data.valid = false;
            ROS_WARN("No Effective Points! \n");
            return;
        }
        ROS_WARN_THROTTLE(1.0, "[DV] visual-only update: effct=0, n_vis=%d", n_vis);
    }

    res_mean_last = effct_feat_num > 0 ? total_residual / effct_feat_num : 0.0;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();

    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    // FAST-LIO-VF: visual 3D point-to-point residuals are appended after the
    // LiDAR point-to-plane rows (3 rows per match, whitened per-match).
    const int vis_rows = (vis_en && p_vis->s1Reproj()) ? 2 : 3;  // S1 stage note 001 (arm R): 2 rows per match
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num + vis_rows * n_vis, 12); //23
    ekfom_data.h.resize(effct_feat_num + vis_rows * n_vis);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
        if (s1b_noise_en)  // S1b: whiten the row (effective noise LASER_POINT_COV / w^2)
        {
            const double w = s1b_w_row[i];
            ekfom_data.h_x.block<1, 12>(i, 0) *= w;
            ekfom_data.h(i) *= w;
        }
    }

    if (dcreg_now)
    {
        const dcreg::ScanContext context = make_dcreg_context(
            s, dcreg_current_raw_count, static_cast<std::size_t>(feats_down_size));
        const dcreg::RecordStatus record_status =
            (!dcreg_fresh_association || extrinsic_est_en)
                ? dcreg::RecordStatus::INVALID
                : effct_feat_num == 0 ? dcreg::RecordStatus::ZERO_EFFECTIVE
                                      : dcreg::RecordStatus::VALID;
        const std::string status_reason =
            !dcreg_fresh_association ? "FIRST_CALL_WITHOUT_FRESH_ASSOCIATION"
            : extrinsic_est_en ? "EXTRINSIC_ESTIMATION_ENABLED"
                                   : effct_feat_num == 0 ? "NO_EFFECTIVE_ROWS" : "OK";
        dcreg_logger.stageFirstCall(
            context, dcreg_candidates, &ekfom_data.h_x, effct_feat_num,
            dcreg_call_index, record_status, status_reason,
            dcreg_association_elapsed_ms);
    }
    if (dcreg_log_en)
    {
        const dcreg::ScanContext context = make_dcreg_context(
            s, dcreg_current_raw_count, static_cast<std::size_t>(feats_down_size));
        const dcreg::RecordStatus record_status =
            extrinsic_est_en ? dcreg::RecordStatus::INVALID
            : effct_feat_num == 0 ? dcreg::RecordStatus::ZERO_EFFECTIVE
                                  : dcreg::RecordStatus::VALID;
        dcreg_logger.stageIteration(
            context, &ekfom_data.h_x, effct_feat_num, dcreg_accepted_indices,
            dcreg_call_index, dcreg_fresh_association, record_status,
            extrinsic_est_en ? "EXTRINSIC_ESTIMATION_ENABLED"
            : effct_feat_num == 0 ? "NO_EFFECTIVE_ROWS" : "OK");
    }

    /*** FAST-LIO-VF: visual 3D point-to-point residuals ***/
    // z_i = (R p_b + p) - p_map,  dz/d(dp) = I3,  dz/d(dtheta) = -R [p_b]x
    // Rows are whitened by w_i = visual_weight * sqrt(LASER_POINT_COV) / sigma_i
    // so that the scalar measurement noise passed to the ESIKF update
    // (LASER_POINT_COV) yields an effective covariance sigma_i^2 / weight^2.
    const bool ea_now = ea_first_call && ea_log_en;
    if (ea_now && n_vis_raw == 0)
    {   // stale-aggregate fix: reset when the channel contributed nothing
        ea_nis_mean = ea_nis_max = 0; ea_geom_mean = -1;
    }
    if (n_vis_raw > 0)
    {
        const M3D R_wb = s.rot.toRotationMatrix();
        double nis_sum = 0, nis_max = 0, geom_sum = 0;
        int geom_n = 0;

        // rows only for the effective (non-abstained) matches
        if (vis_rows == 2)
        {   // S1 stage note 001 (arm R): z = pi(X_c) - u_obs, camera at the image time; whitened like the 3D rows
            for (int m = 0; m < n_vis; m++)
            {
                const VisualMatch &vm = vis_matches[m];
                Eigen::Vector2d z2;
                Eigen::Matrix<double, 2, 6> H2;
                const int row = effct_feat_num + 2 * m;
                if (s26_vis_off) { ekfom_data.h_x.block<2, 6>(row, 0).setZero(); ekfom_data.h.segment<2>(row).setZero(); continue; }  // S26: zero information
                if (!p_vis->s1Reprojection(vm, R_wb, s.pos, z2, &H2)) continue;  // behind the camera: inert rows
                const double sigma_eff = vm.s1_sigma_px * dv_sigma_scale * dv_huber_scale[m];
                const double w = p_vis->params().visual_weight * sqrt(LASER_POINT_COV) / sigma_eff;
                ekfom_data.h_x.block<2, 6>(row, 0) = w * H2;
                ekfom_data.h.segment<2>(row) = -w * z2;
            }
        }
        else
        for (int m = 0; m < n_vis; m++)
        {
            if (s26_vis_off)  // S26: zero information
            {
                ekfom_data.h_x.block<3, 6>(effct_feat_num + 3 * m, 0).setZero();
                ekfom_data.h.segment<3>(effct_feat_num + 3 * m).setZero();
                continue;
            }
            const VisualMatch &vm = vis_matches[m];
            V3D p_w = R_wb * vm.p_body + s.pos;
            V3D e = p_w - vm.p_world;

            // B: effective sigma (nominal * dv_sigma_scale); GA: per-match
            // robust inflation on top; NIS stays nominal in all cases
            const double sigma_eff = vm.sigma * dv_sigma_scale * dv_huber_scale[m];
            double w = p_vis->params().visual_weight * sqrt(LASER_POINT_COV) / sigma_eff;

            M3D pb_skew;
            pb_skew << SKEW_SYM_MATRX(vm.p_body);

            const int row = effct_feat_num + 3 * m;
            if (degen_weight_en && dv_degen_weak > 0)
            {
                // GA: directional boost along LiDAR-weak eigen-directions only
                ekfom_data.h_x.block<3, 3>(row, 0) = dv_degen_Wsqrt * (w * M3D::Identity());
                ekfom_data.h_x.block<3, 3>(row, 3) = dv_degen_Wsqrt * (-w * R_wb * pb_skew);
                ekfom_data.h.segment<3>(row) = dv_degen_Wsqrt * (-w * e);
            }
            else
            {
                ekfom_data.h_x.block<3, 3>(row, 0) = w * M3D::Identity();
                ekfom_data.h_x.block<3, 3>(row, 3) = -w * R_wb * pb_skew;
                ekfom_data.h.segment<3>(row) = -w * e;
            }
        }

        if (ea_now)
        {
            // per-match diagnostics for ALL raw matches (stage 0 kept,
            // stage 5 frame-abstained), NIS from the pre-pass cache
            for (int m = 0; m < n_vis_raw; m++)
            {
                const VisualMatch &vm = vis_matches[m];
                V3D e = R_wb * vm.p_body + s.pos - vm.p_world;
                double nis = dv_nis_cache[m];
                nis_sum += std::max(0.0, nis); nis_max = std::max(nis_max, nis);
                V3D ray = (R_wb * vm.p_body).normalized();
                double r_par = e.dot(ray);
                double r_perp = (e - r_par * ray).norm();
                if (vis_rows == 2)
                {   // S1 stage note 001 (arm R): r_par, r_perp = pixel residual (u, v) at the prior; sigma = sigma_px
                    Eigen::Vector2d z2;
                    if (p_vis->s1Reprojection(vm, R_wb, s.pos, z2, nullptr)) { r_par = z2(0); r_perp = z2(1); }
                    else { r_par = r_perp = -1.0; }
                }
                double gd = ea_nearest_plane_dist(vm.p_world);
                if (gd >= 0) { geom_sum += gd; geom_n++; }
                if (fout_ea_match.is_open())
                    fout_ea_match << fixed << setprecision(6) << Measures.lidar_end_time
                                  << "," << (dv_frame_abstain ? 5 : 0) << ","
                                  << setprecision(4) << r_par << "," << r_perp << ","
                                  << (vis_rows == 2 ? vm.s1_sigma_px : vm.sigma) << "," << nis << "," << vm.landmark_age << ","
                                  << (gd >= 0 ? gd : -1.0) << ","
                                  << (int)vm.uv.x << "," << (int)vm.uv.y << ","
                                  << (vis_rows == 2 ? vm.s1_sigma_px : vm.sigma) * dv_sigma_scale << "\n";
            }
            ea_nis_mean = n_vis_raw ? nis_sum / n_vis_raw : 0;
            ea_nis_max = nis_max;
            ea_geom_mean = geom_n ? geom_sum / geom_n : -1;
            if (fout_ea_match.is_open())
                for (const auto &rd : p_vis->rejectDiags())
                    fout_ea_match << fixed << setprecision(6) << Measures.lidar_end_time
                                  << "," << rd.stage << ",,,,,,," << (int)rd.uv.x << ","
                                  << (int)rd.uv.y << ",\n";
        }
    }

    /*** EA: weighted information matrices I = H^T R^-1 H (pose block), first
         call per scan. LiDAR rows carry noise LASER_POINT_COV; visual rows
         are pre-whitened to the same scalar noise, so both channels reduce to
         sum(row^T row) / LASER_POINT_COV over their h_x rows. ***/
    if (s5_first_call)
    {   // S5 stage note 001: LiDAR information at the propagated pose (first call), as cov_stats IL
        s5_first_call = false;
        s5_lambda = -1.0;
        if (effct_feat_num > 0)
        {
            Eigen::Matrix<double, 6, 6> IL = Eigen::Matrix<double, 6, 6>::Zero();
            for (int i = 0; i < effct_feat_num; i++)
            {
                Eigen::Matrix<double, 6, 1> r = ekfom_data.h_x.block<1, 6>(i, 0).transpose();
                IL += r * r.transpose();
            }
            IL /= LASER_POINT_COV;
            const Eigen::Matrix3d App = IL.block<3, 3>(0, 0), Apr = IL.block<3, 3>(0, 3), Arr = IL.block<3, 3>(3, 3);
            const Eigen::Matrix3d S = App - Apr * Arr.ldlt().solve(Apr.transpose());
            s5_lambda = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(0.5 * (S + S.transpose())).eigenvalues()(0);
        }
    }
    if (cov_first_call)
    {
        // Stage 6: LiDAR information at the propagated pose (first call), logging only.
        cov_first_call = false;
        cov_first_effct = effct_feat_num;
        cov_IL.setZero();
        for (int i = 0; i < effct_feat_num; i++)
        {
            Eigen::Matrix<double, 6, 1> r = ekfom_data.h_x.block<1, 6>(i, 0).transpose();
            cov_IL += r * r.transpose();
        }
        cov_IL /= LASER_POINT_COV;
    }
    if (ea_first_call && (ea_log_en || lidar_stats_en))
    {
        ea_first_call = false;
        Eigen::Matrix<double, 6, 6> IL = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 6> IV = Eigen::Matrix<double, 6, 6>::Zero();
        for (int i = 0; i < effct_feat_num; i++)
        {
            Eigen::Matrix<double, 6, 1> r = ekfom_data.h_x.block<1, 6>(i, 0).transpose();
            IL += r * r.transpose();
        }
        for (int i = effct_feat_num; i < (int)ekfom_data.h.size(); i++)
        {
            Eigen::Matrix<double, 6, 1> r = ekfom_data.h_x.block<1, 6>(i, 0).transpose();
            IV += r * r.transpose();
        }
        IL /= LASER_POINT_COV;
        IV /= LASER_POINT_COV;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> esL(IL);
        const auto &evL = esL.eigenvalues();  // ascending
        ea_il_eigmin = evL(0);
        int rank = 0;
        for (int k = 0; k < 6; k++) if (evL(k) > 0.01 * evL(5)) rank++;
        ea_il_effrank = rank;
        // complementarity: visual information along I_L's two weakest directions
        V3D dummy; (void)dummy;
        double along = 0;
        for (int k = 0; k < 2; k++)
        {
            Eigen::Matrix<double, 6, 1> v = esL.eigenvectors().col(k);
            along += v.transpose() * IV * v;
        }
        ea_iv_along_weak = along;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> esV(IV);
        ea_iv_eigmax = esV.eigenvalues()(5);
        // unit-clean position-block (3x3) eigenvalues: the 6x6 mixes rad/m,
        // so its effective rank is a units artifact; pos blocks compare cleanly
        Eigen::SelfAdjointEigenSolver<M3D> esLp(IL.topLeftCorner<3,3>());
        Eigen::SelfAdjointEigenSolver<M3D> esVp(IV.topLeftCorner<3,3>());
        ea_il_pos_eigmin = esLp.eigenvalues()(0);
        ea_iv_pos_eigmin = esVp.eigenvalues()(0);

        if (lidar_stats_en && fout_lidar_stats.is_open())
            fout_lidar_stats << fixed << setprecision(6) << Measures.lidar_end_time << ","
                             << effct_feat_num << "," << setprecision(4) << ea_il_eigmin << ","
                             << evL(5) << "," << rank << "\n";
    }
    if (vupd_log_en) lpcsf_vupd::lidar_rows() = effct_feat_num;  // U3 stage note 005
    if (info_log_en)
    {
        // U3 stage note 003: information and pull per channel at this call
        Eigen::Matrix<double, 6, 6> IL = Eigen::Matrix<double, 6, 6>::Zero(), IV = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> gL = Eigen::Matrix<double, 6, 1>::Zero(), gV = Eigen::Matrix<double, 6, 1>::Zero();
        const int info_rows = (int)ekfom_data.h.size();
        for (int i = 0; i < info_rows; i++)
        {
            const Eigen::Matrix<double, 6, 1> r = ekfom_data.h_x.block<1, 6>(i, 0).transpose();
            if (i < effct_feat_num) { IL += r * r.transpose(); gL += r * ekfom_data.h(i); }
            else                    { IV += r * r.transpose(); gV += r * ekfom_data.h(i); }
        }
        IL /= LASER_POINT_COV; IV /= LASER_POINT_COV; gL /= LASER_POINT_COV; gV /= LASER_POINT_COV;
        if (info_calls == 0)
        {
            info_IL_first = IL; info_IV_first = IV; info_gL_first = gL; info_gV_first = gV;
            info_nl_first = effct_feat_num; info_nv_first = info_rows - effct_feat_num;
        }
        info_IL_last = IL; info_IV_last = IV; info_gL_last = gL; info_gV_last = gV;
        info_nl_last = effct_feat_num; info_nv_last = info_rows - effct_feat_num;
        info_calls++;
    }
    solve_time += omp_get_wtime() - solve_start_;
}

// U3 stage note 003: one info_stats.csv row
static void info_write_row(double t)
{
    fout_info << std::fixed << std::setprecision(6) << t << "," << info_calls << "," << info_nl_first << ","
              << info_nv_first << "," << info_nl_last << "," << info_nv_last << std::scientific << std::setprecision(12);
    for (const Eigen::Matrix<double, 6, 6> *M : {&info_IL_first, &info_IV_first, &info_IL_last, &info_IV_last})
        for (int i = 0; i < 6; i++)
            for (int j = i; j < 6; j++) fout_info << "," << (*M)(i, j);
    for (const Eigen::Matrix<double, 6, 1> *g : {&info_gL_first, &info_gV_first, &info_gL_last, &info_gV_last})
        for (int i = 0; i < 6; i++) fout_info << "," << (*g)(i);
    fout_info << "\n";
}

// U3 stage note 005: per-iteration terms and the per-scan prior/posterior
static void vupd_write(double t)
{
    const state_ikfom x = kf.get_x();
    for (const auto &r : lpcsf_vupd::iters())
    {
        fout_vupd_iter << std::fixed << std::setprecision(6) << t << "," << r.iter << "," << r.rows << "," << r.lidar_rows
                       << "," << (r.split ? 1 : 0) << std::scientific << std::setprecision(12);
        for (const Eigen::VectorXd *v : {&r.KhL, &r.KhV, &r.Kh, &r.T, &r.dx})
            for (int k : {0, 1, 2, 12, 13, 14}) fout_vupd_iter << "," << (v->size() > k ? (*v)(k) : 0.0);
        fout_vupd_iter << "\n";
    }
    fout_vupd_scan << std::fixed << std::setprecision(6) << t << "," << lpcsf_vupd::iters().size() << std::scientific
                   << std::setprecision(12);
    for (int k = 0; k < 3; k++) fout_vupd_scan << "," << vupd_p_prior(k);
    for (int k = 0; k < 3; k++) fout_vupd_scan << "," << x.pos(k);
    for (int k = 0; k < 3; k++) fout_vupd_scan << "," << vupd_v_prior(k);
    for (int k = 0; k < 3; k++) fout_vupd_scan << "," << x.vel(k);
    fout_vupd_scan << "\n";
}

// Distance from a world point to the nearest local plane in the ikd-tree
// (5-NN + esti_plane, same primitives as the LiDAR channel). Returns -1 when
// no valid neighborhood exists. EA logging only.
static double ea_nearest_plane_dist(const V3D &p_w)
{
    PointType q;
    q.x = p_w.x(); q.y = p_w.y(); q.z = p_w.z();
    PointVector nn;
    vector<float> nn_d2(NUM_MATCH_POINTS);
    ikdtree.Nearest_Search(q, NUM_MATCH_POINTS, nn, nn_d2);
    if ((int)nn.size() < NUM_MATCH_POINTS || nn_d2.back() > 5.0) return -1.0;
    VF(4) pabcd;
    if (!esti_plane(pabcd, nn, 0.1f)) return -1.0;
    return fabs(pabcd(0) * q.x + pabcd(1) * q.y + pabcd(2) * q.z + pabcd(3));
}

static void cov_write_sym(std::ofstream &o, const Eigen::Matrix<double, 6, 6> &M)
{
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++) o << "," << M(i, j);
}
// Stage 6: one row per scan (skipped = 1 for scans skipped before the update).
static void cov_write_row(double t, int skipped, const state_ikfom &pre,
                          const Eigen::Matrix<double, 6, 6> &P_pre, const state_ikfom &post,
                          const Eigen::Matrix<double, 6, 6> &P_post, int first_effct, int final_effct)
{
    if (!fout_cov.is_open()) return;
    const Eigen::Quaterniond qa(pre.rot.toRotationMatrix()), qb(post.rot.toRotationMatrix());
    fout_cov << std::fixed << std::setprecision(6) << t << "," << skipped << std::setprecision(9)
             << "," << pre.pos(0) << "," << pre.pos(1) << "," << pre.pos(2)
             << "," << qa.w() << "," << qa.x() << "," << qa.y() << "," << qa.z()
             << "," << post.pos(0) << "," << post.pos(1) << "," << post.pos(2)
             << "," << qb.w() << "," << qb.x() << "," << qb.y() << "," << qb.z()
             << std::scientific << std::setprecision(9);
    cov_write_sym(fout_cov, P_pre);
    cov_write_sym(fout_cov, P_post);
    cov_write_sym(fout_cov, skipped ? Eigen::Matrix<double, 6, 6>::Zero().eval() : cov_IL);
    fout_cov << std::defaultfloat << "," << first_effct << "," << final_effct << "\n";
}

// S26 stage note 001 (logging only)
template <typename M>
static uint64_t s26_hash_mat(const M &P)
{
    uint64_t h = 1469598103934665603ULL;
    const Eigen::MatrixXd D = P;  // column-major copy
    s26_mix(h, D.data(), sizeof(double) * (size_t)D.size());
    return h;
}
static void s26_write_state(std::ostream &o, const state_ikfom &s)
{
    o << std::setprecision(17)
      << "," << s.pos(0) << "," << s.pos(1) << "," << s.pos(2)
      << "," << s.rot.coeffs()[0] << "," << s.rot.coeffs()[1] << "," << s.rot.coeffs()[2] << "," << s.rot.coeffs()[3]
      << "," << s.vel(0) << "," << s.vel(1) << "," << s.vel(2)
      << "," << s.bg(0) << "," << s.bg(1) << "," << s.bg(2)
      << "," << s.ba(0) << "," << s.ba(1) << "," << s.ba(2)
      << "," << s.grav[0] << "," << s.grav[1] << "," << s.grav[2];
}
static void s26_write_row(double t, int kind, int n_vis, int effct, const state_ikfom &pre, uint64_t P_pre,
                          const state_ikfom &post, uint64_t P_post, uint64_t lm_hash, size_t lm_size)
{
    if (!fout_s26.is_open()) return;
    fout_s26 << std::fixed << std::setprecision(6) << t << "," << kind << "," << (s26_vis_off ? 1 : 0) << "," << n_vis << "," << effct
             << std::defaultfloat;
    s26_write_state(fout_s26, pre);
    fout_s26 << "," << std::hex << P_pre << std::dec;
    s26_write_state(fout_s26, post);
    fout_s26 << "," << std::hex << P_post << "," << lm_hash << "," << s26_map_hash << std::dec << "," << lm_size << "," << s26_map_added << "\n";
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;

    nh.param<bool>("publish/path_en",path_en, true);
    nh.param<bool>("publish/scan_publish_en",scan_pub_en, true);
    nh.param<bool>("publish/dense_publish_en",dense_pub_en, true);
    nh.param<bool>("publish/scan_bodyframe_pub_en",scan_body_pub_en, true);
    nh.param<int>("max_iteration",NUM_MAX_ITERATIONS,4);
    nh.param<string>("map_file_path",map_file_path,"");
    nh.param<string>("common/lid_topic",lid_topic,"/livox/lidar");
    nh.param<string>("common/imu_topic", imu_topic,"/livox/imu");
    nh.param<bool>("common/time_sync_en", time_sync_en, false);
    nh.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
    nh.param<double>("filter_size_corner",filter_size_corner_min,0.5);
    nh.param<double>("filter_size_surf",filter_size_surf_min,0.5);
    nh.param<double>("filter_size_map",filter_size_map_min,0.5);
    nh.param<double>("cube_side_length",cube_len,200);
    nh.param<float>("mapping/det_range",DET_RANGE,300.f);
    nh.param<double>("mapping/fov_degree",fov_deg,180);
    nh.param<double>("mapping/gyr_cov",gyr_cov,0.1);
    nh.param<double>("mapping/acc_cov",acc_cov,0.1);
    nh.param<double>("mapping/b_gyr_cov",b_gyr_cov,0.0001);
    nh.param<double>("mapping/b_acc_cov",b_acc_cov,0.0001);
    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
    nh.param<int>("preprocess/lidar_type", lidar_type, AVIA);
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
    nh.param<int>("preprocess/timestamp_unit", p_pre->time_unit, US);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);
    nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false);
    nh.param<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, true);
    nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false);
    nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());

    /*** FAST-LIO-VF: visual channel parameters ***/
    VisualParams vp;
    nh.param<bool>("visual/enable", vp.enable, false);
    nh.param<bool>("visual/deterministic_en", vp.deterministic_en, false);
    nh.param<string>("visual/extractor", vp.extractor, "orb");
    nh.param<string>("visual/cache_path", vp.cache_path, "");
    nh.param<double>("visual/cache_min_score", vp.cache_min_score, 0.0);
    nh.param<bool>("visual/cache_normalize_scores", vp.cache_normalize_scores, true);
    nh.param<bool>("visual/fallback_to_orb", vp.fallback_to_orb, true);
    nh.param<double>("visual/max_desc_dist", vp.max_desc_dist, -1.0);
    nh.param<bool>("visual/orb_clahe", vp.orb_clahe, false);
    nh.param<int>("visual/orb_grid_cols", vp.orb_grid_cols, 0);
    nh.param<int>("visual/orb_grid_rows", vp.orb_grid_rows, 0);
    nh.param<bool>("visual/orb_grid_soft", vp.orb_grid_soft, false);
    nh.param<double>("visual/orb_detect_mult", vp.orb_detect_mult, 0.0);
    nh.param<int>("visual/orb_fast_threshold", vp.orb_fast_threshold, 10);
    nh.param<int>("visual/orb_n_levels", vp.orb_n_levels, 8);
    nh.param<double>("visual/orb_scale_factor", vp.orb_scale_factor, 1.2);
    nh.param<bool>("visual/orb_adaptive", vp.orb_adaptive, false);
    nh.param<string>("visual/aliked_model_path", vp.aliked_model_path, "");
    nh.param<double>("visual/aliked_score_thresh", vp.aliked_score_thresh, 0.2);
    nh.param<bool>("visual/aliked_use_gpu", vp.aliked_use_gpu, false);
    nh.param<int>("visual/aliked_input_width", vp.aliked_input_width, 640);
    nh.param<string>("visual/image_topic", vp.image_topic, "/camera/image_raw");
    nh.param<int>("visual/image_width", vp.img_width, 720);
    nh.param<int>("visual/image_height", vp.img_height, 540);
    nh.param<vector<double>>("visual/intrinsics", vp.intrinsics, vector<double>());
    nh.param<vector<double>>("visual/distortion", vp.distortion, vector<double>());
    nh.param<string>("visual/distortion_model", vp.distortion_model, "equidistant");
    nh.param<vector<double>>("visual/T_cam_imu", vp.T_cam_imu, vector<double>());
    nh.param<double>("visual/cam_time_offset", vp.cam_time_offset, 0.0);
    nh.param<double>("visual/max_img_dt", vp.max_img_dt, 0.06);
    nh.param<int>("visual/max_features", vp.max_features, 600);
    nh.param<double>("visual/depth_assoc_radius_px", vp.depth_assoc_radius_px, 3.0);
    nh.param<double>("visual/depth_min", vp.depth_min, 0.5);
    nh.param<double>("visual/depth_max", vp.depth_max, 60.0);
    nh.param<double>("visual/voxel_size", vp.voxel_size, 0.2);
    nh.param<double>("visual/match_search_radius", vp.match_search_radius, 1.0);
    nh.param<double>("visual/max_hamming", vp.max_hamming, 64.0);
    nh.param<double>("visual/ratio_thresh", vp.ratio_thresh, 0.8);
    nh.param<double>("visual/max_residual", vp.max_residual, 0.5);
    nh.param<int>("visual/min_matches", vp.min_matches, 5);
    nh.param<double>("visual/visual_weight", vp.visual_weight, 1.0);
    nh.param<double>("visual/sigma_base", vp.sigma_base, 0.05);
    nh.param<double>("visual/lambda_planarity", vp.lambda_planarity, 1.0);
    nh.param<double>("visual/lambda_confidence", vp.lambda_confidence, 1.0);
    nh.param<bool>("visual/debug_pub", vp.debug_pub, true);
    nh.param<bool>("visual/verbose", vp.verbose, false);
    nh.param<bool>("visual/reacq_enable", vp.reacq_enable, false);
    nh.param<int>("visual/reacq_eff_thresh", vp.reacq_eff_thresh, 200);
    nh.param<int>("visual/reacq_min_inliers", vp.reacq_min_inliers, 5);
    nh.param<double>("visual/reacq_gate_scale", vp.reacq_gate_scale, 1.5);
    nh.param<double>("visual/reacq_max_gate", vp.reacq_max_gate, 3.0);
    nh.param<int>("visual/reacq_decay_frames", vp.reacq_decay_frames, 10);
    nh.param<int>("visual/reacq_min_map", vp.reacq_min_map, 500);
    nh.param<bool>("visual/relocalization_enable", vp.reloc_enable, false);
    nh.param<int>("visual/relocalization_eff_thresh", vp.reloc_eff_thresh, 200);
    nh.param<int>("visual/relocalization_min_inliers", vp.reloc_min_inliers, 5);
    nh.param<int>("visual/relocalization_trigger_frames", vp.reloc_trigger_frames, 5);
    nh.param<int>("visual/relocalization_cooldown_frames", vp.reloc_cooldown_frames, 10);
    nh.param<double>("visual/relocalization_search_radius", vp.reloc_search_radius, 5.0);
    nh.param<int>("visual/relocalization_max_candidates", vp.reloc_max_candidates, 600);
    nh.param<int>("visual/relocalization_cands_per_feat", vp.reloc_cands_per_feat, 3);
    nh.param<int>("visual/relocalization_ransac_iters", vp.reloc_ransac_iters, 200);
    nh.param<double>("visual/relocalization_ransac_thresh", vp.reloc_ransac_thresh, 0.3);
    nh.param<int>("visual/relocalization_min_consensus", vp.reloc_min_consensus, 8);
    nh.param<double>("visual/relocalization_max_jump_t", vp.reloc_max_jump_t, 15.0);
    nh.param<double>("visual/relocalization_max_jump_deg", vp.reloc_max_jump_deg, 30.0);
    nh.param<double>("visual/relocalization_sigma_factor", vp.reloc_sigma_factor, 2.0);
    nh.param<int>("visual/relocalization_confirm_attempts", vp.reloc_confirm_attempts, 1);
    nh.param<double>("visual/relocalization_confirm_thresh_t", vp.reloc_confirm_thresh_t, 1.0);
    nh.param<double>("visual/relocalization_confirm_thresh_deg", vp.reloc_confirm_thresh_deg, 10.0);
    nh.param<int>("visual/relocalization_confirm_max_gap", vp.reloc_confirm_max_gap, 25);
    nh.param<bool>("error_analysis/log_en", ea_log_en, false);
    nh.param<bool>("error_analysis/lidar_stats", lidar_stats_en, false);
    nh.param<bool>("diag/cov_log_en", cov_log_en, false);
    nh.param<bool>("dcreg/log_en", dcreg_log_en, false);
    {
        // S1b stage note 001: LiDAR switches (environment, default off)
        const char *e = std::getenv("LPCSF_S1B_NOISE");
        if (e != nullptr) { if (std::string(e) != "ptpl") { ROS_FATAL("LPCSF_S1B_NOISE must be ptpl"); return 1; } s1b_noise_en = true; }
        const char *t = std::getenv("LPCSF_S1B_PLANE_THR");
        if (t != nullptr) { char *end = nullptr; const double v = std::strtod(t, &end); if (end == t || *end != '\0' || !(v > 0.0)) { ROS_FATAL("LPCSF_S1B_PLANE_THR must be a positive number"); return 1; } s1b_plane_thr = (float)v; }
        const char *rn = std::getenv("LPCSF_S1B_RENORM");  // S1b stage note 003
        if (rn != nullptr) { if (std::string(rn) != "1") { ROS_FATAL("LPCSF_S1B_RENORM must be 1 or unset"); return 1; } if (!s1b_noise_en) { ROS_FATAL("LPCSF_S1B_RENORM=1 needs LPCSF_S1B_NOISE=ptpl"); return 1; } s1b_renorm_en = true; }
        ROS_INFO("[S1B] noise=%s plane_thr=%.6f renorm=%d", s1b_noise_en ? "ptpl" : "off", (double)s1b_plane_thr, s1b_renorm_en ? 1 : 0);
    }
    {
        // U3 stage note 005: velocity-update decomposition logger switch (environment, default off)
        const char *e = std::getenv("LPCSF_VUPD_LOG");
        vupd_log_en = (e != nullptr && std::string(e) == "1");
        lpcsf_vupd::enabled() = vupd_log_en;
        if (vupd_log_en)
        {
            fout_vupd_iter.open(DEBUG_FILE_DIR("vupd_iter.csv"), ios::out);
            fout_vupd_iter << "time_end,iter,rows,lidar_rows,split";
            for (const char *m : {"L", "V", "Kh", "T", "dx"})
                for (const char *c : {"px", "py", "pz", "vx", "vy", "vz"}) fout_vupd_iter << "," << m << "_" << c;
            fout_vupd_iter << "\n";
            fout_vupd_scan.open(DEBUG_FILE_DIR("vupd_scan.csv"), ios::out);
            fout_vupd_scan << "time_end,n_iter,p_pre_x,p_pre_y,p_pre_z,p_post_x,p_post_y,p_post_z,v_pre_x,v_pre_y,v_pre_z,v_post_x,v_post_y,v_post_z\n";
        }
    }
    {
        // U3 stage note 003: information logger switch (environment, default off)
        const char *e = std::getenv("LPCSF_INFO_LOG");
        info_log_en = (e != nullptr && std::string(e) == "1");
        if (info_log_en)
        {
            fout_info.open(DEBUG_FILE_DIR("info_stats.csv"), ios::out);
            fout_info << "time_end,n_calls,n_lidar_first,n_vis_rows_first,n_lidar_last,n_vis_rows_last,ILf00,ILf01,ILf02,ILf03,ILf04,ILf05,ILf11,ILf12,ILf13,ILf14,ILf15,ILf22,ILf23,ILf24,ILf25,ILf33,ILf34,ILf35,ILf44,ILf45,ILf55,IVf00,IVf01,IVf02,IVf03,IVf04,IVf05,IVf11,IVf12,IVf13,IVf14,IVf15,IVf22,IVf23,IVf24,IVf25,IVf33,IVf34,IVf35,IVf44,IVf45,IVf55,ILl00,ILl01,ILl02,ILl03,ILl04,ILl05,ILl11,ILl12,ILl13,ILl14,ILl15,ILl22,ILl23,ILl24,ILl25,ILl33,ILl34,ILl35,ILl44,ILl45,ILl55,IVl00,IVl01,IVl02,IVl03,IVl04,IVl05,IVl11,IVl12,IVl13,IVl14,IVl15,IVl22,IVl23,IVl24,IVl25,IVl33,IVl34,IVl35,IVl44,IVl45,IVl55,gLf0,gLf1,gLf2,gLf3,gLf4,gLf5,gVf0,gVf1,gVf2,gVf3,gVf4,gVf5,gLl0,gLl1,gLl2,gLl3,gLl4,gLl5,gVl0,gVl1,gVl2,gVl3,gVl4,gVl5\n";
        }
    }
    nh.param<string>("dcreg/source_sha256", dcreg_source_sha256, "UNSPECIFIED");
    nh.param<string>("dcreg/config_sha256", dcreg_config_sha256, "UNSPECIFIED");
    nh.param<string>("dcreg/binary_sha256", dcreg_binary_sha256, "UNSPECIFIED");
    nh.param<string>("dcreg/launch_sha256", dcreg_launch_sha256, "UNSPECIFIED");
    nh.param<bool>("dcreg/candidate_sidecar_en", dcreg_candidate_sidecar_en, false);
    nh.param<double>("dcreg/bag_start_time_s", dcreg_bag_start_time_s,
                     std::numeric_limits<double>::quiet_NaN());
    nh.param<double>("dcreg/bag_duration_s", dcreg_bag_duration_s,
                     std::numeric_limits<double>::quiet_NaN());
    nh.param<double>("dcreg/candidate_window_start_s", dcreg_candidate_window_start_s, 0.0);
    nh.param<double>("dcreg/candidate_window_end_s", dcreg_candidate_window_end_s, 0.0);
    nh.param<bool>("visual/nis_gate_en", nis_gate_en, false);
    nh.param<double>("visual/nis_gate_frame_thresh", nis_gate_frame_thresh, 5.5);
    nh.param<bool>("visual/sparse_update_en", sparse_update_en, false);
    nh.param<int>("visual/sparse_solo_min", sparse_solo_min, 3);
    // GA round (all default OFF)
    nh.param<double>("visual/match_huber_nis", match_huber_nis, 0.0);
    {
        // S5 stage note 001: switches (environment, default off)
        const char *gd = std::getenv("LPCSF_S5_GUARD");
        if (gd != nullptr) { const std::string g(gd); if (g == "create") s5_guard_mode = 1; else if (g == "sigx") s5_guard_mode = 2; else { ROS_FATAL("LPCSF_S5_GUARD must be create, sigx or unset"); return 1; } }  // S8: sigx
        const char *hb = std::getenv("LPCSF_S5_HUBER");
        if (hb != nullptr) { char *end = nullptr; const double v = std::strtod(hb, &end); if (end == hb || *end != '\0' || !(v > 0.0)) { ROS_FATAL("LPCSF_S5_HUBER must be a positive number"); return 1; } match_huber_nis = v; }
        ROS_INFO("[S5] guard %s huber_nis %.3f", s5_guard_mode == 1 ? "create" : s5_guard_mode == 2 ? "sigx" : "off", match_huber_nis);
        {   // S10 stage note 001
            const char *ml = std::getenv("LPCSF_S10_MAPLM");
            if (ml != nullptr) { if (std::string(ml) != "1") { ROS_FATAL("LPCSF_S10_MAPLM must be 1 or unset"); return 1; } s10_maplm = true; }
            const char *sx = std::getenv("LPCSF_S10_SIGX");
            if (sx != nullptr) { char *end = nullptr; const double v = std::strtod(sx, &end); if (end == sx || *end != '\0' || !(v > 0.0)) { ROS_FATAL("LPCSF_S10_SIGX must be a positive number"); return 1; } s10_sigx_set = true; s10_sigx_val = v; }
            const char *mm = std::getenv("LPCSF_S10_MINM");
            if (mm != nullptr) { char *end = nullptr; const long v = std::strtol(mm, &end, 10); if (end == mm || *end != '\0' || v < 1) { ROS_FATAL("LPCSF_S10_MINM must be a positive integer"); return 1; } s10_minm = (int)v; }
            ROS_INFO("[S10] maplm %d sigx %.3f minm %d", s10_maplm ? 1 : 0, s10_sigx_val, s10_minm);
        }
        {   // S26 stage note 001
            const char *w0 = std::getenv("LPCSF_S26_VISW0");
            if (w0 != nullptr)
            {
                const std::string s(w0);
                const size_t c = s.find(':');
                char *e1 = nullptr, *e2 = nullptr;
                const std::string sa = c == std::string::npos ? "" : s.substr(0, c), sb = c == std::string::npos ? "" : s.substr(c + 1);
                const double a = std::strtod(sa.c_str(), &e1), b = std::strtod(sb.c_str(), &e2);
                if (sa.empty() || sb.empty() || *e1 != '\0' || *e2 != '\0' || !(b > a) || !(a >= 0.0)) { ROS_FATAL("LPCSF_S26_VISW0 must be <a>:<b> with 0 <= a < b"); return 1; }
                s26_w0_set = true; s26_w0_a = a; s26_w0_b = b;
            }
            const char *sl = std::getenv("LPCSF_S26_STATELOG");
            if (sl != nullptr) { if (std::string(sl) != "1") { ROS_FATAL("LPCSF_S26_STATELOG must be 1 or unset"); return 1; } s26_log_en = true; }
            ROS_INFO("[S26] visw0 %d [%.6f, %.6f) statelog %d", s26_w0_set ? 1 : 0, s26_w0_a, s26_w0_b, s26_log_en ? 1 : 0);
        }
        if (s26_log_en)  // S26 stage note 001
        {
            fout_s26.open(DEBUG_FILE_DIR("s26_state.csv"), ios::out);
            std::string hdr = "time_end,kind,vis_off,n_vis,effct";
            for (const char *ph : {"pre", "post"})
            {
                for (const char *f : {"px", "py", "pz", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "bgx", "bgy", "bgz", "bax", "bay", "baz", "gx", "gy", "gz"})
                    hdr += std::string(",") + ph + "_" + f;
                hdr += std::string(",") + ph + "_P_hash";
            }
            fout_s26 << hdr << ",lm_hash,map_hash,lm_size,map_added" << endl;
        }
        if (s5_guard_mode != 0)
        {
            fout_s5.open(DEBUG_FILE_DIR("s5_guard.csv"), ios::out);
            fout_s5 << "time_end,lambda_min,median_window,n_window,weak,sigma_x" << endl;
        }
    }
    nh.param<bool>("visual/degen_weight_en", degen_weight_en, false);
    nh.param<double>("visual/degen_eig_floor", degen_eig_floor, 0.0);
    nh.param<double>("visual/degen_boost_cap", degen_boost_cap, 3.0);
    nh.param<bool>("visual/anchor_en", vp.anchor_en, false);
    nh.param<double>("visual/anchor_max_snap", vp.anchor_max_snap, 0.3);
    nh.param<double>("visual/anchor_view_cos_min", vp.anchor_view_cos_min, 0.34);
    nh.param<int>("visual/anchor_revalidate_every", vp.anchor_revalidate_every, 20);
    nh.param<double>("visual/anchor_retire_dist", vp.anchor_retire_dist, 0.5);
    nh.param<bool>("brake/enable", brake_en, false);
    nh.param<double>("brake/rate_mps", brake_rate_mps, 6.0);
    nh.param<int>("brake/frames", brake_frames, 10);
    vis_en = vp.enable;
    if (vis_en && (vp.intrinsics.size() != 4 || vp.T_cam_imu.size() != 16))
    {
        ROS_ERROR("[visual] enable=true but visual/intrinsics (4) or visual/T_cam_imu (16) missing -> visual channel disabled");
        vis_en = false;
    }

    p_pre->lidar_type = lidar_type;
    cout<<"p_pre->lidar_type "<<p_pre->lidar_type<<endl;
    
    path.header.stamp    = ros::Time::now();
    path.header.frame_id ="camera_init";

    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    
    FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
    HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

    _featsArray.reset(new PointCloudXYZI());

    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));

    Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
    p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);

    if (vis_en)
    {
        p_vis = make_shared<VisualManager>(vp);
        p_vis->setLidarExtrinsic(Lidar_R_wrt_IMU, Lidar_T_wrt_IMU);
        // S1 stage note 001 (arm T): image-time pose from the propagated IMU states of the scan
        p_vis->setRelPoseFn([](double t, M3D &R_d, V3D &p_d) { return p_imu->S1RelPose(t, R_d, p_d); });
        if (p_vis->s1Reproj() && degen_weight_en)
        {
            ROS_FATAL("[S1] the reprojection residual does not support degen_weight_en");
            return 2;
        }
        p_vis->setIndexLog(DEBUG_FILE_DIR(""));  // U3 stage note 002
        if ((s10_maplm || s10_minm > 0 || s10_sigx_set) && !p_vis->s3VisOnly())  // S10 stage note 001
        {
            ROS_FATAL("[S10] switches need LPCSF_S3_VISONLY=1");
            return 1;
        }
        p_vis->s10SetSigmaX(s10_sigx_val);  // S10 stage note 001 (only map-anchored landmarks use it)
        if (p_vis->s3VisOnly())  // S3 stage note 001
        {
            fout_s3.open(DEBUG_FILE_DIR("s3_frames.csv"), ios::out);
            fout_s3 << "time_end,raw_points,down_points,matches,updated,dp_update_m,map_feats,map_in,map_proj,raw_matches,map_size,map_vis,s29_refreshed,s29_plane_ok,s29_plane_fail,s29_gate_rej" << endl;  // S10; S10-001 diagnostics
        }
        // GA anchoring: LiDAR-map plane query (same 5-NN + esti_plane
        // primitives as the LiDAR channel and ea_nearest_plane_dist).
        // Called only from the main loop (prepareFrame lifecycle / updateMap
        // creation) — same thread as the ikd-tree owner.
        p_vis->setAnchorFn([](const Eigen::Vector3d &p_w, Eigen::Vector3d &snapped,
                              Eigen::Vector3d &normal) -> double {
            PointType q;
            q.x = p_w.x(); q.y = p_w.y(); q.z = p_w.z();
            PointVector nn;
            vector<float> nn_d2(NUM_MATCH_POINTS);
            ikdtree.Nearest_Search(q, NUM_MATCH_POINTS, nn, nn_d2);
            if ((int)nn.size() < NUM_MATCH_POINTS || nn_d2.back() > 5.0) return -1.0;
            VF(4) pabcd;
            if (!esti_plane(pabcd, nn, 0.1f)) return -1.0;
            normal = Eigen::Vector3d(pabcd(0), pabcd(1), pabcd(2));
            const double dist = pabcd(0) * q.x + pabcd(1) * q.y + pabcd(2) * q.z + pabcd(3);
            snapped = p_w - dist * normal;
            return fabs(dist);
        });
        fout_vf_stats.open(DEBUG_FILE_DIR("vf_stats.csv"), ios::out);
        fout_vf_stats << "time,keypoints,depth_assoc,matches,inliers,map_size,img_dt_ms,"
                         "prep_ms,extract_ms,assoc_ms,match_ms,update_map_ms,effct_feat_num,"
                         "reacq_active,gate_m,"
                         "reloc_active,reloc_candidates,reloc_consensus,reloc_accept,"
                         "reloc_transform_norm,reloc_yaw_deg,reloc_confirm_state,"
                         "rej_radius,rej_desc,rej_ratio,rej_resid,age_mean,geom_dist_mean,"
                         "nis_mean,nis_max,il_eigmin,il_effrank,iv_along_weak,upd_norm,"
                         "il_pos_eigmin,iv_pos_eigmin,nis_frame_abstain,n_vis_eff,"
                         "huber_hits,degen_weak,degen_boost_max,"
                         "anchor_created,anchor_rejected,anchor_retired" << endl;
        cout << "[visual] FAST-LIO-VF visual channel ENABLED, extractor: " << vp.extractor
             << ", topic: " << vp.image_topic << endl;
        if (ea_log_en)
        {
            fout_ea_match.open(DEBUG_FILE_DIR("ea_match_diag.csv"), ios::out);
            fout_ea_match << "time,stage,r_par,r_perp,sigma,nis,landmark_age,geom_dist,u,v,sigma_eff\n";
            cout << "[visual] error-analysis per-match logging ENABLED" << endl;
        }
    }
    if (cov_log_en)
    {
        fout_cov.open(DEBUG_FILE_DIR("cov_stats.csv"), ios::out);
        fout_cov << "time_end,skipped,pre_px,pre_py,pre_pz,pre_qw,pre_qx,pre_qy,pre_qz,"
                    "post_px,post_py,post_pz,post_qw,post_qx,post_qy,post_qz";
        for (const char *tag : {"Ppre", "Ppost", "IL"})
            for (int i = 0; i < 6; i++)
                for (int j = i; j < 6; j++) fout_cov << "," << tag << i << j;
        fout_cov << ",first_effct,final_effct\n";
    }
    if (lidar_stats_en)
    {
        fout_lidar_stats.open(DEBUG_FILE_DIR("lidar_stats.csv"), ios::out);
        fout_lidar_stats << "time,effct_feat_num,il_eigmin,il_eigmax,il_effrank\n";
        cout << "[EA] LiDAR-only information logging ENABLED" << endl;
    }
    if (dcreg_log_en)
    {
        if (!is_sha256_hex(dcreg_source_sha256)
            || !is_sha256_hex(dcreg_config_sha256)
            || !is_sha256_hex(dcreg_binary_sha256)
            || !is_sha256_hex(dcreg_launch_sha256))
        {
            ROS_ERROR("[DCReg] logging requires exact 64-hex source/config/binary/launch SHA-256 parameters");
            return 2;
        }
        if (dcreg_candidate_sidecar_en
            && (!std::isfinite(dcreg_candidate_window_start_s)
                || !std::isfinite(dcreg_candidate_window_end_s)
                || dcreg_candidate_window_start_s < 0.0
                || dcreg_candidate_window_end_s < dcreg_candidate_window_start_s))
        {
            ROS_ERROR("[DCReg] invalid candidate sidecar bag-relative window");
            return 2;
        }
        if (!std::isfinite(dcreg_bag_start_time_s)
            || !std::isfinite(dcreg_bag_duration_s)
            || dcreg_bag_duration_s <= 0.0
            || (dcreg_candidate_sidecar_en
                && dcreg_candidate_window_end_s > dcreg_bag_duration_s + 1e-6))
        {
            ROS_ERROR("[DCReg] logging requires finite bag start/duration and an in-range sidecar window");
            return 2;
        }
        const string dcreg_path = DEBUG_FILE_DIR("dcreg_scan_stats.csv");
        if (!dcreg_logger.open(dcreg_path, dcreg_source_sha256,
                               dcreg_config_sha256, dcreg_binary_sha256,
                               dcreg_launch_sha256, dcreg_candidate_sidecar_en,
                               dcreg_bag_start_time_s,
                               dcreg_bag_duration_s,
                               dcreg_candidate_window_start_s,
                               dcreg_candidate_window_end_s))
        {
            ROS_ERROR("[DCReg] cannot open diagnostic output: %s", dcreg_path.c_str());
            return 2;
        }
        if (extrinsic_est_en)
            ROS_WARN("[DCReg] extrinsic estimation is enabled; pose-only spectra are diagnostic only");
        cout << "[DCReg] Step-1 observation-only logging ENABLED: "
             << dcreg_path << endl;
    }
    p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));
    p_imu->lidar_type = lidar_type;
    double epsi[23] = {0.001};
    fill(epsi, epsi+23, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

    /*** debug record ***/
    FILE *fp;
    string pos_log_dir = root_dir + "/Log/pos_log.txt";
    fp = fopen(pos_log_dir.c_str(),"w");

    ofstream fout_pre, fout_out, fout_dbg;
    fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
    fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
    fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
    if (fout_pre && fout_out)
        cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
    else
        cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = p_pre->lidar_type == AVIA ? \
        nh.subscribe(lid_topic, 200000, livox_pcl_cbk) : \
        nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_effected", 100000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry> 
            ("/Odometry", 100000);
    ros::Publisher pubPath          = nh.advertise<nav_msgs::Path>
            ("/path", 100000);

    /*** FAST-LIO-VF: image subscriber + debug publishers ***/
    ros::Subscriber sub_img;
    ros::Publisher pubVisMatchImg, pubVisMap;
    if (vis_en)
    {
        sub_img = nh.subscribe(p_vis->params().image_topic, 200, img_cbk);
        // U5S stage note 001: lets the stamp rule run pending callbacks while it waits for an image after the scan end
        p_vis->setPump([]() { ros::getGlobalCallbackQueue()->callAvailable(ros::WallDuration(0.002)); });
        pubVisMatchImg = nh.advertise<sensor_msgs::Image>("/fast_lio_vf/match_image", 10);
        pubVisMap      = nh.advertise<sensor_msgs::PointCloud2>("/fast_lio_vf/visual_map", 10);
    }
//------------------------------------------------------------------------------------------------------
    signal(SIGINT, SigHandle);
    ros::Rate rate(5000);
    bool status = ros::ok();
    while (status)
    {
        if (flg_exit) break;
        ros::spinOnce();
        if(sync_packages(Measures)) 
        {
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                continue;
            }

            dcreg_current_scan_index = dcreg_scan_index++;

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            p_imu->Process(Measures, kf, feats_undistort);
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            // S26 stage note 001: per-scan visual-information switch; map-addition hash reset
            s26_vis_off = s26_w0_set && Measures.lidar_end_time >= s26_w0_a && Measures.lidar_end_time < s26_w0_b;
            s26_map_hash = 0;
            s26_map_added = 0;

            // S3 stage note 001: a skipped scan may become a visual-only update (map built, filter initialised)
            const bool s3_try = vis_en && p_vis && p_vis->s3VisOnly() && ikdtree.Root_Node != nullptr && flg_EKF_inited;
            s3_visonly_scan = false;
            if ((feats_undistort->empty() || (feats_undistort == NULL)) && !s3_try)
            {
                if (dcreg_log_en)
                {
                    const dcreg::ScanContext context = make_dcreg_context(
                        state_point, 0, 0);
                    dcreg_logger.stagePreModel(context, "EMPTY_UNDISTORTED_SCAN");
                    if (!dcreg_logger.flushPending(0.0))
                    {
                        ROS_ERROR("[DCReg] diagnostic storage failed; aborting technical attempt");
                        return 3;
                    }
                }
                ROS_WARN("No point, skip this scan!\n");
                if (cov_log_en)
                {
                    const state_ikfom s_sk = kf.get_x();
                    const Eigen::Matrix<double, 6, 6> P_sk = kf.get_P().block<6, 6>(0, 0);
                    cov_write_row(Measures.lidar_end_time, 1, s_sk, P_sk, s_sk, P_sk, -1, -1);
                }
                if (s26_log_en)  // S26 stage note 001: skipped scan, prior = posterior
                {
                    const state_ikfom s26_sk = kf.get_x();
                    const uint64_t s26_ph = s26_hash_mat(kf.get_P());
                    s26_write_row(Measures.lidar_end_time, 1, 0, 0, s26_sk, s26_ph, s26_sk, s26_ph,
                                  (vis_en && p_vis) ? p_vis->s26StoreHash() : 0, (vis_en && p_vis) ? p_vis->mapSize() : 0);
                }
                continue;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            if (s3_try && feats_undistort->empty()) feats_down_body->clear();  // S3: nothing to downsample
            else
            {
                downSizeFilterSurf.setInputCloud(feats_undistort);
                downSizeFilterSurf.filter(*feats_down_body);
            }
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                if (dcreg_log_en)
                {
                    const dcreg::ScanContext context = make_dcreg_context(
                        state_point, feats_undistort->points.size(),
                        static_cast<std::size_t>(feats_down_size));
                    dcreg_logger.stagePreModel(context, "MAP_INITIALIZATION_SKIP");
                    if (!dcreg_logger.flushPending(0.0))
                    {
                        ROS_ERROR("[DCReg] diagnostic storage failed; aborting technical attempt");
                        return 3;
                    }
                }
                continue;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            const int s3_down_orig = feats_down_size;  // S3 stage note 001
            if (feats_down_size < 5 && s3_try)
            {
                s3_visonly_scan = true;
                feats_down_body->clear();
                feats_down_size = 0;
            }
            if (feats_down_size < 5 && !s3_visonly_scan)
            {
                if (dcreg_log_en)
                {
                    const dcreg::ScanContext context = make_dcreg_context(
                        state_point, feats_undistort->points.size(),
                        static_cast<std::size_t>(feats_down_size));
                    dcreg_logger.stagePreModel(context, "PRE_MODEL_TOO_FEW");
                    if (!dcreg_logger.flushPending(0.0))
                    {
                        ROS_ERROR("[DCReg] diagnostic storage failed; aborting technical attempt");
                        return 3;
                    }
                }
                ROS_WARN("No point, skip this scan!\n");
                if (cov_log_en)
                {
                    const state_ikfom s_sk = kf.get_x();
                    const Eigen::Matrix<double, 6, 6> P_sk = kf.get_P().block<6, 6>(0, 0);
                    cov_write_row(Measures.lidar_end_time, 1, s_sk, P_sk, s_sk, P_sk, -1, -1);
                }
                if (s26_log_en)  // S26 stage note 001: skipped scan, prior = posterior
                {
                    const state_ikfom s26_sk = kf.get_x();
                    const uint64_t s26_ph = s26_hash_mat(kf.get_P());
                    s26_write_row(Measures.lidar_end_time, 1, 0, 0, s26_sk, s26_ph, s26_sk, s26_ph,
                                  (vis_en && p_vis) ? p_vis->s26StoreHash() : 0, (vis_en && p_vis) ? p_vis->mapSize() : 0);
                }
                continue;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** FAST-LIO-VF: extract features, associate LiDAR depth and match
                 against the visual map with the IMU-propagated prior pose.
                 Correspondences stay fixed during the iterated update. ***/
            vis_matches.clear();
            if (vis_en)
            {
                state_ikfom s_prop = kf.get_x();
                p_vis->setLidarBudget(effct_feat_num);  // previous scan's count -> reacq trigger
                static PointCloudXYZI::Ptr s3_empty(new PointCloudXYZI());  // S3: no LiDAR depth on a skipped scan
                if (s3_visonly_scan && s10_maplm)  // S10: LiDAR map points around the IMU for map-anchored features
                {
                    PointType q;
                    q.x = s_prop.pos.x(); q.y = s_prop.pos.y(); q.z = s_prop.pos.z();
                    PointVector near_pts;
                    ikdtree.Radius_Search(q, 20.0f, near_pts);
                    std::vector<Eigen::Vector3d> mp;
                    mp.reserve(near_pts.size());
                    for (const auto &np : near_pts) mp.emplace_back(np.x, np.y, np.z);
                    p_vis->s10SetMapPoints(std::move(mp));
                }
                p_vis->s3SetForceProj(s3_visonly_scan);
                p_vis->prepareFrame(Measures.lidar_end_time, s3_visonly_scan ? s3_empty : feats_undistort,
                                    s_prop.rot.toRotationMatrix(), s_prop.pos, vis_matches);
                p_vis->s3SetForceProj(false);
                if ((int)vis_matches.size() < p_vis->params().min_matches)
                {
                    // DV candidate B: under the sparse flag, keep 1..min-1
                    // matches (sigma inflated in h_share); default = clear.
                    if (!(sparse_update_en && !vis_matches.empty())) vis_matches.clear();
                }
                s10_raw_matches = (int)vis_matches.size();  // S10-001 diagnostics
                if (s3_visonly_scan && s10_minm > 0 && (int)vis_matches.size() < s10_minm) vis_matches.clear();  // S10
            }
            if (s3_visonly_scan && vis_matches.empty())
            {
                if (vis_en && p_vis) p_vis->s29DropPending();  // S29: no descriptor refresh without an update
                // S3 stage note 001: too few projection matches; the scan is skipped exactly as before
                if (fout_s3.is_open())
                    fout_s3 << fixed << setprecision(6) << Measures.lidar_end_time << "," << feats_undistort->points.size()
                            << "," << s3_down_orig << ",0,0,0," << p_vis->s10LastMapFeats() << "," << p_vis->s10LastMapIn() << "," << p_vis->s10LastMapProj()
                            << "," << s10_raw_matches << "," << p_vis->mapSize() << "," << p_vis->s10LastMapVis() << "," << p_vis->s29Refreshed() << "," << p_vis->s29PlaneOk() << "," << p_vis->s29PlaneFail() << "," << p_vis->s29GateRejected() << endl;
                if (s10_maplm && p_vis->s10LastMapFeats() > 0 && !brake_active)  // S10: anchored landmarks also without an update
                {
                    const state_ikfom s_now = kf.get_x();
                    p_vis->updateMap(s_now.rot.toRotationMatrix(), s_now.pos, {});
                }
                if (dcreg_log_en)
                {
                    const dcreg::ScanContext context = make_dcreg_context(
                        state_point, feats_undistort->points.size(),
                        static_cast<std::size_t>(s3_down_orig));
                    dcreg_logger.stagePreModel(context, feats_undistort->empty() ? "EMPTY_UNDISTORTED_SCAN" : "PRE_MODEL_TOO_FEW");
                    if (!dcreg_logger.flushPending(0.0))
                    {
                        ROS_ERROR("[DCReg] diagnostic storage failed; aborting technical attempt");
                        return 3;
                    }
                }
                ROS_WARN("No point, skip this scan!\n");
                if (cov_log_en)
                {
                    const state_ikfom s_sk = kf.get_x();
                    const Eigen::Matrix<double, 6, 6> P_sk = kf.get_P().block<6, 6>(0, 0);
                    cov_write_row(Measures.lidar_end_time, 1, s_sk, P_sk, s_sk, P_sk, -1, -1);
                }
                if (s26_log_en)  // S26 stage note 001: skipped scan, prior = posterior
                {
                    const state_ikfom s26_sk = kf.get_x();
                    const uint64_t s26_ph = s26_hash_mat(kf.get_P());
                    s26_write_row(Measures.lidar_end_time, 1, 0, 0, s26_sk, s26_ph, s26_sk, s26_ph,
                                  (vis_en && p_vis) ? p_vis->s26StoreHash() : 0, (vis_en && p_vis) ? p_vis->mapSize() : 0);
                }
                s3_visonly_scan = false;
                continue;
            }

            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            ea_first_call = (ea_log_en || lidar_stats_en);   // prior-P diagnostics on 1st call
            info_calls = 0;  // U3 stage note 003
            if (vupd_log_en)
            {   // U3 stage note 005
                lpcsf_vupd::iters().clear();
                lpcsf_vupd::pending().split = false;
                const state_ikfom x_pre = kf.get_x();
                vupd_p_prior = x_pre.pos;
                vupd_v_prior = x_pre.vel;
            }
            dv_first_call = true;                            // DV pre-pass on 1st call
            dcreg_current_raw_count = feats_undistort->points.size();
            dcreg_model_call_index = 0;
            dcreg_first_call = dcreg_log_en;
            V3D ea_pos_prior = kf.get_x().pos;
            state_ikfom cov_s_pre;
            Eigen::Matrix<double, 6, 6> cov_P_pre;
            if (cov_log_en)
            {
                cov_s_pre = kf.get_x();
                cov_P_pre = kf.get_P().block<6, 6>(0, 0);
                cov_first_call = true;
                cov_first_effct = -1;
            }
            s5_first_call = (s5_guard_mode != 0);  // S5 stage note 001
            state_ikfom s26_s_pre;  // S26 stage note 001
            uint64_t s26_P_pre = 0;
            if (s26_log_en) { s26_s_pre = kf.get_x(); s26_P_pre = s26_hash_mat(kf.get_P()); }
            kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
            state_point = kf.get_x();
            if (cov_log_en)
                cov_write_row(Measures.lidar_end_time, 0, cov_s_pre, cov_P_pre, state_point,
                              kf.get_P().block<6, 6>(0, 0), cov_first_effct, effct_feat_num);
            ea_upd_norm = (state_point.pos - ea_pos_prior).norm();
            if (s3_visonly_scan && fout_s3.is_open())  // S3 stage note 001
                fout_s3 << fixed << setprecision(6) << Measures.lidar_end_time << "," << feats_undistort->points.size()
                        << "," << s3_down_orig << "," << vis_matches.size() << ",1"
                        << "," << ea_upd_norm << "," << p_vis->s10LastMapFeats() << "," << p_vis->s10LastMapIn() << "," << p_vis->s10LastMapProj()
                        << "," << s10_raw_matches << "," << p_vis->mapSize() << "," << p_vis->s10LastMapVis() << "," << p_vis->s29Refreshed() << "," << p_vis->s29PlaneOk() << "," << p_vis->s29PlaneFail() << "," << p_vis->s29GateRejected() << endl;
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();
            if (info_log_en && fout_info.is_open() && info_calls > 0) info_write_row(Measures.lidar_end_time);  // U3 stage note 003
            if (vupd_log_en && fout_vupd_iter.is_open()) vupd_write(Measures.lidar_end_time);  // U3 stage note 005
            /*** GA divergence brake (safety layer, default OFF, latched):
                 sustained path-rate above brake_rate_mps for brake_frames
                 consecutive scans freezes LiDAR-map insertion and visual-map
                 insertion. No state reset, no un-trigger. OFF in all
                 scientific arms; evaluated only in a dedicated comparison. ***/
            if (brake_en)
            {
                if (brake_last_time > 0)
                {
                    const double dt = Measures.lidar_end_time - brake_last_time;
                    const double rate = dt > 1e-3
                        ? (state_point.pos - brake_last_pos).norm() / dt : 0.0;
                    brake_over_count = rate > brake_rate_mps ? brake_over_count + 1 : 0;
                    if (!brake_active && brake_over_count >= brake_frames)
                    {
                        brake_active = true;
                        ROS_WARN("[GA brake] LATCHED: path rate %.1f m/s > %.1f for %d scans"
                                 " — map insertion frozen", rate, brake_rate_mps, brake_frames);
                    }
                }
                brake_last_pos = state_point.pos;
                brake_last_time = Measures.lidar_end_time;
            }

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped);

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            if (!brake_active && !s3_visonly_scan) map_incremental();  // S3: no LiDAR points to insert
            t5 = omp_get_wtime();

            /*** FAST-LIO-VF: insert current visual features into the visual map
                 with the posterior pose; planarity from the LiDAR ikd-tree. ***/
            if (vis_en)
            {
                auto planarity_fn = [](const Eigen::Vector3d &p_w) -> float {
                    PointType q;
                    q.x = p_w.x(); q.y = p_w.y(); q.z = p_w.z();
                    PointVector nn;
                    vector<float> nn_d2(NUM_MATCH_POINTS);
                    ikdtree.Nearest_Search(q, NUM_MATCH_POINTS, nn, nn_d2);
                    if ((int)nn.size() < NUM_MATCH_POINTS || nn_d2.back() > 1.0) return 0.5f;
                    Eigen::Vector3d mu = Eigen::Vector3d::Zero();
                    for (const auto &p : nn) mu += Eigen::Vector3d(p.x, p.y, p.z);
                    mu /= (double)nn.size();
                    Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
                    for (const auto &p : nn)
                    {
                        Eigen::Vector3d d = Eigen::Vector3d(p.x, p.y, p.z) - mu;
                        C += d * d.transpose();
                    }
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C / (double)nn.size());
                    Eigen::Vector3d ev = es.eigenvalues(); // ascending
                    if (ev(2) < 1e-9) return 0.5f;
                    // Weinmann planarity: (lambda_2 - lambda_1) / lambda_3, in [0,1]
                    return std::min(1.0, std::max(0.0, (ev(1) - ev(0)) / ev(2)));
                };
                if (s5_guard_mode != 0)
                {   // S5 stage note 001: landmark-creation guard; S8 stage note 001: mode 2 inflates sigma_x instead
                    bool weak = false;
                    double sigx = 0.03, med_used = -1.0;
                    if (s5_lambda > 0.0)
                    {
                        while (!s5_hist.empty() && s5_hist.front().first < Measures.lidar_end_time - 120.0) s5_hist.pop_front();
                        double med = -1.0;
                        if (s5_hist.size() >= 50)
                        {
                            std::vector<double> v;
                            v.reserve(s5_hist.size());
                            for (const auto &q : s5_hist) v.push_back(q.second);
                            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                            med = v[v.size() / 2];
                            weak = s5_lambda < 0.3 * med;
                            med_used = med;
                        }
                        if (s5_guard_mode == 2 && weak)  // S8: sigma_x = 0.03 m x sqrt(median / lambda_min), capped at 1 m
                            sigx = std::min(1.0, 0.03 * std::sqrt(med_used / s5_lambda));
                        if (fout_s5.is_open())
                            fout_s5 << fixed << setprecision(6) << Measures.lidar_end_time << "," << setprecision(3) << s5_lambda << ","
                                    << med << "," << s5_hist.size() << "," << (weak ? 1 : 0) << "," << setprecision(4) << sigx << endl;
                        s5_hist.emplace_back(Measures.lidar_end_time, s5_lambda);
                    }
                    if (s5_guard_mode == 1) p_vis->s5SetCreate(!weak);
                    else p_vis->s8SetCreateSigmaX(sigx);  // S8: creation continues, with an inflated sigma_x on weak scans
                }
                if (!brake_active)
                    p_vis->updateMap(state_point.rot.toRotationMatrix(), state_point.pos, planarity_fn);
                // S1 stage note 001 (arm D): this scan joins the local map at its posterior pose
                if (!brake_active && p_vis->s1DepthMap())
                    p_vis->s1AddScan(feats_undistort, state_point.rot.toRotationMatrix(), state_point.pos, Measures.lidar_end_time);

                if (fout_vf_stats.is_open())
                    fout_vf_stats << fixed << setprecision(6) << Measures.lidar_end_time << ","
                                  << p_vis->lastNumFeatures() << "," << p_vis->lastNumAssociated() << ","
                                  << p_vis->lastNumMatches() << "," << vis_matches.size() << ","
                                  << p_vis->mapSize() << ","
                                  << (p_vis->lastImageStamp() > 0 ? 1000.0 * (p_vis->lastImageStamp() - Measures.lidar_end_time) : -1.0) << ","
                                  << setprecision(3)
                                  << p_vis->lastPrepMs() << "," << p_vis->lastExtractMs() << ","
                                  << p_vis->lastAssocMs() << "," << p_vis->lastMatchMs() << ","
                                  << p_vis->lastUpdateMapMs() << "," << effct_feat_num << ","
                                  << (p_vis->reacqActive() ? 1 : 0) << "," << p_vis->currentGateM() << ","
                                  << (p_vis->relocActive() ? 1 : 0) << "," << p_vis->relocCandidates() << ","
                                  << p_vis->relocConsensus() << "," << (p_vis->relocAccepted() ? 1 : 0) << ","
                                  << p_vis->relocTransformNorm() << "," << p_vis->relocYawDeg() << ","
                                  << p_vis->relocConfirmState() << ","
                                  << p_vis->rejRadius() << "," << p_vis->rejDesc() << ","
                                  << p_vis->rejRatio() << "," << p_vis->rejResid() << ","
                                  << setprecision(2) << p_vis->matchedAgeMean() << ","
                                  << setprecision(4) << ea_geom_mean << ","
                                  << ea_nis_mean << "," << ea_nis_max << ","
                                  << ea_il_eigmin << "," << ea_il_effrank << ","
                                  << ea_iv_along_weak << "," << ea_upd_norm << ","
                                  << ea_il_pos_eigmin << "," << ea_iv_pos_eigmin << ","
                                  << (dv_frame_abstain ? 1 : 0) << "," << dv_n_vis_eff << ","
                                  << dv_huber_hits << "," << dv_degen_weak << ","
                                  << setprecision(2) << dv_degen_boost_max << ","
                                  << p_vis->anchorCreated() << "," << p_vis->anchorRejected() << ","
                                  << p_vis->anchorRetired()
                                  << endl;

                if (p_vis->params().debug_pub)
                {
                    if (p_vis->hasDebugImage() && pubVisMatchImg.getNumSubscribers() > 0)
                    {
                        cv_bridge::CvImage out;
                        out.header.stamp = ros::Time().fromSec(lidar_end_time);
                        out.encoding = sensor_msgs::image_encodings::BGR8;
                        out.image = p_vis->debugImage();
                        pubVisMatchImg.publish(out.toImageMsg());
                    }
                    if (pubVisMap.getNumSubscribers() > 0 && scan_count % 10 == 0)
                    {
                        pcl::PointCloud<pcl::PointXYZI> vm_cloud;
                        p_vis->mapCloud(vm_cloud);
                        sensor_msgs::PointCloud2 vm_msg;
                        pcl::toROSMsg(vm_cloud, vm_msg);
                        vm_msg.header.stamp = ros::Time().fromSec(lidar_end_time);
                        vm_msg.header.frame_id = "camera_init";
                        pubVisMap.publish(vm_msg);
                    }
                }
            }
            if (s26_log_en)  // S26 stage note 001: after the update, the LiDAR-map insertion and the landmark update
                s26_write_row(Measures.lidar_end_time, 0, dv_n_vis_eff, effct_feat_num, s26_s_pre, s26_P_pre,
                              state_point, s26_hash_mat(kf.get_P()),
                              (vis_en && p_vis) ? p_vis->s26StoreHash() : 0, (vis_en && p_vis) ? p_vis->mapSize() : 0);

            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath);
            if (scan_pub_en || pcd_save_en)      publish_frame_world(pubLaserCloudFull);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body);
            // publish_effect_world(pubLaserCloudEffect);
            // publish_map(pubLaserCloudMap);

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                dump_lio_state_to_log(fp);
            }
            if (dcreg_log_en
                && !dcreg_logger.flushPending(
                    1000.0 * (t_update_end - t_update_start)))
            {
                ROS_ERROR("[DCReg] diagnostic storage failed; aborting technical attempt");
                return 3;
            }
        }

        status = ros::ok();
        rate.sleep();
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name<<endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    fout_out.close();
    if (fout_cov.is_open()) fout_cov.close();
    if (fout_info.is_open()) fout_info.close();  // U3 stage note 003
    if (fout_vupd_iter.is_open()) fout_vupd_iter.close();  // U3 stage note 005
    if (fout_vupd_scan.is_open()) fout_vupd_scan.close();
    fout_pre.close();
    if (!dcreg_logger.close())
    {
        ROS_ERROR("[DCReg] diagnostic storage did not finalize cleanly");
        return 3;
    }

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
