#ifndef FAST_LIO_DCREG_DIAGNOSTICS_H
#define FAST_LIO_DCREG_DIAGNOSTICS_H

#include <Eigen/Core>

#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace dcreg
{

static const char *const kSchemaVersion = "1";
static constexpr double kPrimaryKappaThreshold = 10.0;
static constexpr double kLaserPointVariance = 0.001;
static constexpr double kPrimaryRtol = 1e-10;
static constexpr double kPrimaryAtol = 1e-12;

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

enum class CandidateStage : int
{
    NOT_EVALUATED = 0,
    NN_COUNT = 1,
    NN_DISTANCE = 2,
    PLANE_FIT = 3,
    SCORE = 4,
    ACCEPTED = 5
};

enum class RecordStatus : int
{
    VALID = 0,
    ZERO_EFFECTIVE = 1,
    PREMODEL_SKIP = 2,
    INVALID = 3
};

struct CandidateObservation
{
    CandidateStage stage = CandidateStage::NOT_EVALUATED;
    int neighbor_count = -1;
    double farthest_sq_distance = std::numeric_limits<double>::quiet_NaN();
    double signed_residual = std::numeric_limits<double>::quiet_NaN();
    double score = std::numeric_limits<double>::quiet_NaN();
    Eigen::Vector3d lever_world = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Vector3d normal_world = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Vector6d jacobian_world = Vector6d::Constant(
        std::numeric_limits<double>::quiet_NaN());
};

struct ScanContext
{
    std::uint64_t scan_index = 0;
    double sensor_time = std::numeric_limits<double>::quiet_NaN();
    double bag_relative_time = std::numeric_limits<double>::quiet_NaN();
    double bag_start_time = std::numeric_limits<double>::quiet_NaN();
    double bag_duration = std::numeric_limits<double>::quiet_NaN();
    std::size_t raw_deskewed_count = 0;
    std::size_t downsampled_count = 0;
    Eigen::Matrix3d R_WI = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_WI = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_IL = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_IL = Eigen::Vector3d::Zero();
    bool extrinsic_estimation_enabled = false;
};

struct Spectral3
{
    Eigen::Vector3d raw_eigenvalues = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Vector3d eigenvalues = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Vector3d kappa = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix3d projector = Eigen::Matrix3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    int rank = 0;
    int weak_dimension = 0;
    double rank_tolerance = std::numeric_limits<double>::quiet_NaN();
    double raw_min_eigenvalue = std::numeric_limits<double>::quiet_NaN();
    double asymmetry_norm = std::numeric_limits<double>::quiet_NaN();
    double symmetry_tolerance = std::numeric_limits<double>::quiet_NaN();
    bool finite = false;
    bool symmetry_valid = false;
    bool psd_valid = false;
    bool spectrum_defined = false;
};

struct InformationDiagnostics
{
    Matrix6d H_paper = Matrix6d::Zero();
    Matrix6d H_weighted = Matrix6d::Zero();
    Eigen::Matrix3d S_R_paper = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d S_t_paper = Eigen::Matrix3d::Zero();
    Spectral3 H_RR;
    Spectral3 H_tt;
    Spectral3 S_R;
    Spectral3 S_t;
    int row_count = 0;
    int h_rank = 0;
    double h_rank_tolerance = std::numeric_limits<double>::quiet_NaN();
    double h_trace_paper = 0.0;
    double h_trace_weighted = 0.0;
    double sr_trace_paper = 0.0;
    double st_trace_paper = 0.0;
    double sr_pseudo_logdet_paper = std::numeric_limits<double>::quiet_NaN();
    double st_pseudo_logdet_paper = std::numeric_limits<double>::quiet_NaN();
    double coupling_reduction_R_trace = 0.0;
    double coupling_reduction_t_trace = 0.0;
    double schur_R_range_residual = std::numeric_limits<double>::quiet_NaN();
    double schur_t_range_residual = std::numeric_limits<double>::quiet_NaN();
    bool finite = true;
};

// Equation-level production implementation. Rows use the paper-compatible
// [world-left rotation, world translation] order and are measurement-only.
InformationDiagnostics analyzeInformation(
    const std::vector<Vector6d> &rows,
    double measurement_variance = kLaserPointVariance,
    double kappa_threshold = kPrimaryKappaThreshold);

// Direct paper-scale Hessian interface used by the cross-language fixture CLI.
InformationDiagnostics analyzePaperHessian(
    const Matrix6d &H_paper,
    int represented_row_count,
    double measurement_variance = kLaserPointVariance,
    double kappa_threshold = kPrimaryKappaThreshold);

// Converts the actual FAST-LIO pose row [world translation, body-right
// rotation] to DCReg's [world-left rotation, world translation] convention.
Vector6d fastPoseRowToWorldDcreg(
    const Vector6d &fast_pose_row,
    const Eigen::Matrix3d &R_WI);

class CsvLogger
{
public:
    CsvLogger() = default;
    ~CsvLogger();

    bool open(const std::string &path,
              const std::string &source_sha256,
              const std::string &config_sha256,
              const std::string &binary_sha256,
              const std::string &launch_sha256,
              bool candidate_sidecar_enabled,
              double bag_start_time_s,
              double bag_duration_s,
              double candidate_window_start_s,
              double candidate_window_end_s);
    bool isOpen() const;
    bool isHealthy() const;
    bool close();

    // Stages one first-call record in memory. CSV I/O is deferred until the
    // main loop calls flushPending after the iterated update returns.
    void stageFirstCall(const ScanContext &context,
                        const std::vector<CandidateObservation> &candidates,
                        const Eigen::MatrixXd *actual_h_x,
                        int effective_count,
                        int measurement_model_call_index,
                        RecordStatus record_status,
                        const std::string &status_reason,
                        double association_elapsed_ms);

    // Records scans skipped before h_share_model without inventing residuals.
    void stagePreModel(const ScanContext &context,
                       const std::string &status_reason);

    // Retains per-call lifecycle evidence in memory; serialization is deferred.
    // The final valid call is marked at flush time, after all iterations are known.
    void stageIteration(const ScanContext &context,
                        const Eigen::MatrixXd *actual_h_x,
                        int effective_count,
                        const std::vector<int> &accepted_indices,
                        int measurement_model_call_index,
                        bool fresh_association,
                        RecordStatus record_status,
                        const std::string &status_reason);

    // Returns false on any diagnostic storage failure. In particular, the
    // bounded candidate queue never blocks or silently drops observations.
    bool flushPending(double update_elapsed_ms);

    static std::string header();
    static std::string iterationHeader();
    static std::string candidateHeader();
    static std::string candidateBinaryFormat();

private:
    struct PendingRecord;
    struct BinaryCandidateWriter;
    std::ofstream stream_;
    std::string source_sha256_;
    std::string config_sha256_;
    std::string binary_sha256_;
    std::string launch_sha256_;
    bool candidate_sidecar_enabled_ = false;
    double candidate_window_start_s_ = 0.0;
    double candidate_window_end_s_ = 0.0;
    std::ofstream iteration_stream_;
    BinaryCandidateWriter *candidate_writer_ = nullptr;
    PendingRecord *pending_ = nullptr;
    bool storage_healthy_ = true;
};

}  // namespace dcreg

#endif  // FAST_LIO_DCREG_DIAGNOSTICS_H
