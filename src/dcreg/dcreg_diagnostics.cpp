#include "dcreg/dcreg_diagnostics.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace dcreg
{
namespace
{

struct SymmetricResult
{
    Eigen::Matrix3d matrix = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d pseudoinverse = Eigen::Matrix3d::Zero();
    Eigen::Vector3d raw_eigenvalues = Eigen::Vector3d::Zero();
    Eigen::Vector3d eigenvalues = Eigen::Vector3d::Zero();
    Eigen::Matrix3d eigenvectors = Eigen::Matrix3d::Identity();
    int rank = 0;
    double rank_tolerance = 0.0;
    double raw_min_eigenvalue = 0.0;
    double asymmetry_norm = 0.0;
    double symmetry_tolerance = 0.0;
    bool finite = false;
    bool symmetry_valid = false;
    bool psd_valid = false;
};

bool allFinite(const Eigen::MatrixXd &matrix)
{
    return matrix.array().isFinite().all();
}

SymmetricResult symmetricAnalysis(const Eigen::Matrix3d &input)
{
    SymmetricResult result;
    result.finite = allFinite(input);
    if (!result.finite)
        return result;

    result.asymmetry_norm = (input - input.transpose()).cwiseAbs().maxCoeff();
    result.symmetry_tolerance = std::max(
        kPrimaryAtol,
        kPrimaryRtol * std::max(1.0, input.cwiseAbs().rowwise().sum().maxCoeff()));
    result.symmetry_valid = result.asymmetry_norm <= result.symmetry_tolerance;
    if (!result.symmetry_valid)
        return result;
    result.matrix = 0.5 * (input + input.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(result.matrix);
    if (solver.info() != Eigen::Success)
    {
        result.finite = false;
        return result;
    }

    result.eigenvalues = solver.eigenvalues();
    result.raw_eigenvalues = result.eigenvalues;
    result.eigenvectors = solver.eigenvectors();
    result.raw_min_eigenvalue = result.eigenvalues(0);
    const double max_abs = result.eigenvalues.cwiseAbs().maxCoeff();
    const double scale = std::max(1.0, max_abs);
    result.rank_tolerance = std::max(kPrimaryAtol, kPrimaryRtol * scale);
    result.psd_valid = result.raw_min_eigenvalue >= -result.rank_tolerance;
    if (!result.psd_valid)
        return result;

    for (int i = 0; i < 3; ++i)
    {
        if (std::abs(result.eigenvalues(i)) <= result.rank_tolerance)
            result.eigenvalues(i) = 0.0;
        if (result.eigenvalues(i) > result.rank_tolerance)
        {
            result.pseudoinverse +=
                result.eigenvectors.col(i) * result.eigenvectors.col(i).transpose()
                / result.eigenvalues(i);
            ++result.rank;
        }
    }
    return result;
}

Spectral3 spectralFrom(const SymmetricResult &analysis, double kappa_threshold)
{
    Spectral3 output;
    output.raw_eigenvalues = analysis.raw_eigenvalues;
    output.eigenvalues = analysis.eigenvalues;
    output.rank = analysis.rank;
    output.rank_tolerance = analysis.rank_tolerance;
    output.raw_min_eigenvalue = analysis.raw_min_eigenvalue;
    output.asymmetry_norm = analysis.asymmetry_norm;
    output.symmetry_tolerance = analysis.symmetry_tolerance;
    output.finite = analysis.finite;
    output.symmetry_valid = analysis.symmetry_valid;
    output.psd_valid = analysis.psd_valid;
    if (!analysis.finite || !analysis.symmetry_valid || !analysis.psd_valid ||
        analysis.eigenvalues(2) <= analysis.rank_tolerance)
        return output;

    output.spectrum_defined = true;
    output.projector.setZero();
    for (int i = 0; i < 3; ++i)
    {
        if (analysis.eigenvalues(i) <= analysis.rank_tolerance)
            output.kappa(i) = std::numeric_limits<double>::infinity();
        else
            output.kappa(i) = analysis.eigenvalues(2) / analysis.eigenvalues(i);

        // The DCReg paper uses a strict greater-than decision.
        if (output.kappa(i) > kappa_threshold)
        {
            output.projector +=
                analysis.eigenvectors.col(i) * analysis.eigenvectors.col(i).transpose();
            ++output.weak_dimension;
        }
    }
    return output;
}

double relativeRangeResidual(const Eigen::Matrix3d &eliminated,
                             const Eigen::Matrix3d &cross,
                             const Eigen::Matrix3d &pseudoinverse)
{
    const Eigen::Matrix3d residual =
        (Eigen::Matrix3d::Identity() - eliminated * pseudoinverse) * cross;
    return residual.norm() / std::max(1.0, cross.norm());
}

double pseudoLogdet(const SymmetricResult &analysis)
{
    if (!analysis.finite || !analysis.psd_valid || analysis.rank == 0)
        return std::numeric_limits<double>::quiet_NaN();
    double value = 0.0;
    for (int i = 0; i < 3; ++i)
        if (analysis.eigenvalues(i) > analysis.rank_tolerance)
            value += std::log(analysis.eigenvalues(i));
    return value;
}

int rank6(const Matrix6d &matrix, double *tolerance)
{
    if (!allFinite(matrix))
    {
        *tolerance = std::numeric_limits<double>::quiet_NaN();
        return 0;
    }
    const Matrix6d symmetric = 0.5 * (matrix + matrix.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6d> solver(symmetric);
    if (solver.info() != Eigen::Success)
    {
        *tolerance = std::numeric_limits<double>::quiet_NaN();
        return 0;
    }
    const double scale = std::max(1.0, solver.eigenvalues().cwiseAbs().maxCoeff());
    *tolerance = std::max(kPrimaryAtol, kPrimaryRtol * scale);
    int rank = 0;
    for (int i = 0; i < 6; ++i)
        if (solver.eigenvalues()(i) > *tolerance)
            ++rank;
    return rank;
}

struct ScalarSummary
{
    int count = 0;
    double mean = std::numeric_limits<double>::quiet_NaN();
    double rms = std::numeric_limits<double>::quiet_NaN();
    double minimum = std::numeric_limits<double>::quiet_NaN();
    double maximum = std::numeric_limits<double>::quiet_NaN();
    double p50 = std::numeric_limits<double>::quiet_NaN();
    double p90 = std::numeric_limits<double>::quiet_NaN();
    double p95 = std::numeric_limits<double>::quiet_NaN();
};

double quantileSorted(const std::vector<double> &sorted, double probability)
{
    if (sorted.empty())
        return std::numeric_limits<double>::quiet_NaN();
    const double position = probability * static_cast<double>(sorted.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    const double alpha = position - static_cast<double>(lower);
    return (1.0 - alpha) * sorted[lower] + alpha * sorted[upper];
}

ScalarSummary summarize(std::vector<double> values)
{
    ScalarSummary result;
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](double value) { return !std::isfinite(value); }),
                 values.end());
    result.count = static_cast<int>(values.size());
    if (values.empty())
        return result;

    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    double sum_squares = 0.0;
    for (double value : values)
        sum_squares += value * value;
    result.mean = sum / static_cast<double>(values.size());
    result.rms = std::sqrt(sum_squares / static_cast<double>(values.size()));
    std::sort(values.begin(), values.end());
    result.minimum = values.front();
    result.maximum = values.back();
    result.p50 = quantileSorted(values, 0.50);
    result.p90 = quantileSorted(values, 0.90);
    result.p95 = quantileSorted(values, 0.95);
    return result;
}

struct CoverageSummary
{
    Eigen::Vector3d lever_cov_eigenvalues = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Vector3d normal_moment_eigenvalues = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
};

CoverageSummary summarizeCoverage(
    const std::vector<const CandidateObservation *> &observations)
{
    CoverageSummary output;
    if (observations.empty())
        return output;

    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    Eigen::Matrix3d normal_moment = Eigen::Matrix3d::Zero();
    for (const CandidateObservation *observation : observations)
    {
        mean += observation->lever_world;
        normal_moment += observation->normal_world
                         * observation->normal_world.transpose();
    }
    mean /= static_cast<double>(observations.size());
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const CandidateObservation *observation : observations)
    {
        const Eigen::Vector3d centered = observation->lever_world - mean;
        covariance += centered * centered.transpose();
    }
    covariance /= static_cast<double>(observations.size());
    normal_moment /= static_cast<double>(observations.size());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> lever_solver(covariance);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> normal_solver(normal_moment);
    if (lever_solver.info() == Eigen::Success)
        output.lever_cov_eigenvalues = lever_solver.eigenvalues();
    if (normal_solver.info() == Eigen::Success)
        output.normal_moment_eigenvalues = normal_solver.eigenvalues();
    return output;
}

std::string escapeCsv(const std::string &text)
{
    if (text.find_first_of(",\"\n\r") == std::string::npos)
        return text;
    std::string escaped = "\"";
    for (char character : text)
    {
        if (character == '\"')
            escaped += "\"\"";
        else
            escaped += character;
    }
    escaped += "\"";
    return escaped;
}

void appendMatrix3Header(std::ostringstream &stream, const std::string &prefix)
{
    static const char *axis[] = {"x", "y", "z"};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            stream << "," << prefix << "_" << axis[row] << axis[column];
}

void appendSymmetric3Header(std::ostringstream &stream, const std::string &prefix)
{
    static const char *axis[] = {"x", "y", "z"};
    for (int row = 0; row < 3; ++row)
        for (int column = row; column < 3; ++column)
            stream << "," << prefix << "_" << axis[row] << axis[column];
}

void appendHessianHeader(std::ostringstream &stream, const std::string &prefix)
{
    static const char *axis[] = {"rx", "ry", "rz", "tx", "ty", "tz"};
    for (int row = 0; row < 6; ++row)
        for (int column = row; column < 6; ++column)
            stream << "," << prefix << "_" << axis[row] << "_" << axis[column];
}

void appendScalarSummaryHeader(std::ostringstream &stream, const std::string &prefix)
{
    stream << "," << prefix << "_n"
           << "," << prefix << "_mean"
           << "," << prefix << "_rms"
           << "," << prefix << "_min"
           << "," << prefix << "_max"
           << "," << prefix << "_p50"
           << "," << prefix << "_p90"
           << "," << prefix << "_p95";
}

void appendSpectralHeader(std::ostringstream &stream, const std::string &prefix)
{
    stream << "," << prefix << "_eig0_paper"
           << "," << prefix << "_eig1_paper"
           << "," << prefix << "_eig2_paper"
           << "," << prefix << "_eig0_raw_paper"
           << "," << prefix << "_eig1_raw_paper"
           << "," << prefix << "_eig2_raw_paper"
           << "," << prefix << "_eig0_weighted"
           << "," << prefix << "_eig1_weighted"
           << "," << prefix << "_eig2_weighted"
           << "," << prefix << "_kappa0"
           << "," << prefix << "_kappa1"
           << "," << prefix << "_kappa2"
           << "," << prefix << "_rank"
           << "," << prefix << "_weak_dim"
           << "," << prefix << "_rank_tau"
           << "," << prefix << "_raw_min_eig"
           << "," << prefix << "_asymmetry_norm"
           << "," << prefix << "_symmetry_tau"
           << "," << prefix << "_finite"
           << "," << prefix << "_symmetry_valid"
           << "," << prefix << "_psd_valid"
           << "," << prefix << "_spectrum_defined";
    appendSymmetric3Header(stream, prefix + "_weak_projector");
}

void appendInformationHeader(std::ostringstream &stream, const std::string &prefix)
{
    stream << "," << prefix << "_row_count"
           << "," << prefix << "_h_rank"
           << "," << prefix << "_h_rank_tau"
           << "," << prefix << "_h_trace_paper"
           << "," << prefix << "_h_trace_weighted"
           << "," << prefix << "_sr_trace_paper"
           << "," << prefix << "_st_trace_paper"
           << "," << prefix << "_sr_pseudo_logdet_paper"
           << "," << prefix << "_st_pseudo_logdet_paper"
           << "," << prefix << "_coupling_reduction_r_trace"
           << "," << prefix << "_coupling_reduction_t_trace"
           << "," << prefix << "_schur_r_range_residual"
           << "," << prefix << "_schur_t_range_residual"
           << "," << prefix << "_finite";
    appendHessianHeader(stream, prefix + "_h_paper");
    appendHessianHeader(stream, prefix + "_h_weighted");
    appendSymmetric3Header(stream, prefix + "_sr_paper");
    appendSymmetric3Header(stream, prefix + "_st_paper");
    appendSpectralHeader(stream, prefix + "_hrr");
    appendSpectralHeader(stream, prefix + "_htt");
    appendSpectralHeader(stream, prefix + "_sr");
    appendSpectralHeader(stream, prefix + "_st");
}

template <typename Derived>
void appendMatrix3(std::ostringstream &stream, const Eigen::MatrixBase<Derived> &matrix)
{
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            stream << "," << matrix(row, column);
}

void appendVector3(std::ostringstream &stream, const Eigen::Vector3d &vector)
{
    for (int index = 0; index < 3; ++index)
        stream << "," << vector(index);
}

void appendSymmetric3(std::ostringstream &stream, const Eigen::Matrix3d &matrix)
{
    for (int row = 0; row < 3; ++row)
        for (int column = row; column < 3; ++column)
            stream << "," << matrix(row, column);
}

void appendHessian(std::ostringstream &stream, const Matrix6d &matrix)
{
    for (int row = 0; row < 6; ++row)
        for (int column = row; column < 6; ++column)
            stream << "," << matrix(row, column);
}

void appendScalarSummary(std::ostringstream &stream, const ScalarSummary &summary)
{
    stream << "," << summary.count
           << "," << summary.mean
           << "," << summary.rms
           << "," << summary.minimum
           << "," << summary.maximum
           << "," << summary.p50
           << "," << summary.p90
           << "," << summary.p95;
}

void appendSpectral(std::ostringstream &stream, const Spectral3 &spectrum,
                    double inverse_variance)
{
    if (spectrum.spectrum_defined)
    {
        appendVector3(stream, spectrum.eigenvalues);
        appendVector3(stream, spectrum.raw_eigenvalues);
        appendVector3(stream, spectrum.eigenvalues * inverse_variance);
        appendVector3(stream, spectrum.kappa);
        stream << "," << spectrum.rank
               << "," << spectrum.weak_dimension;
    }
    else
    {
        const Eigen::Vector3d missing = Eigen::Vector3d::Constant(
            std::numeric_limits<double>::quiet_NaN());
        appendVector3(stream, missing);
        appendVector3(stream, missing);
        appendVector3(stream, missing);
        appendVector3(stream, missing);
        stream << ",nan,nan";
    }
    stream << "," << spectrum.rank_tolerance
           << "," << spectrum.raw_min_eigenvalue
           << "," << spectrum.asymmetry_norm
           << "," << spectrum.symmetry_tolerance
           << "," << (spectrum.finite ? 1 : 0)
           << "," << (spectrum.symmetry_valid ? 1 : 0)
           << "," << (spectrum.psd_valid ? 1 : 0)
           << "," << (spectrum.spectrum_defined ? 1 : 0);
    appendSymmetric3(stream, spectrum.projector);
}

void appendInformation(std::ostringstream &stream,
                       const InformationDiagnostics &information,
                       double inverse_variance)
{
    stream << "," << information.row_count;
    if (information.row_count > 0)
        stream << "," << information.h_rank;
    else
        stream << ",nan";
    stream
           << "," << information.h_rank_tolerance
           << "," << information.h_trace_paper
           << "," << information.h_trace_weighted
           << "," << information.sr_trace_paper
           << "," << information.st_trace_paper
           << "," << information.sr_pseudo_logdet_paper
           << "," << information.st_pseudo_logdet_paper
           << "," << information.coupling_reduction_R_trace
           << "," << information.coupling_reduction_t_trace
           << "," << information.schur_R_range_residual
           << "," << information.schur_t_range_residual
           << "," << (information.finite ? 1 : 0);
    appendHessian(stream, information.H_paper);
    appendHessian(stream, information.H_weighted);
    appendSymmetric3(stream, information.S_R_paper);
    appendSymmetric3(stream, information.S_t_paper);
    appendSpectral(stream, information.H_RR, inverse_variance);
    appendSpectral(stream, information.H_tt, inverse_variance);
    appendSpectral(stream, information.S_R, inverse_variance);
    appendSpectral(stream, information.S_t, inverse_variance);
}

std::uint64_t appendIndexHash(std::uint64_t hash, std::uint64_t index)
{
    static constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
    for (int byte = 0; byte < 8; ++byte)
    {
        hash ^= static_cast<std::uint8_t>((index >> (8 * byte)) & 0xffU);
        hash *= kFnvPrime;
    }
    return hash;
}

std::string hexHash(std::uint64_t hash)
{
    std::ostringstream stream;
    stream << std::hex << std::setw(16) << std::setfill('0') << hash;
    return stream.str();
}

const char *recordStatusName(RecordStatus status)
{
    switch (status)
    {
    case RecordStatus::VALID: return "VALID";
    case RecordStatus::ZERO_EFFECTIVE: return "ZERO_EFFECTIVE";
    case RecordStatus::PREMODEL_SKIP: return "PREMODEL_SKIP";
    case RecordStatus::INVALID: return "INVALID";
    }
    return "INVALID";
}

std::string siblingPath(const std::string &path, const std::string &filename)
{
    const std::string::size_type separator = path.find_last_of("/\\");
    if (separator == std::string::npos)
        return filename;
    return path.substr(0, separator + 1) + filename;
}

std::vector<Vector6d> copyFastRows(const Eigen::MatrixXd *actual_h_x,
                                   int effective_count)
{
    std::vector<Vector6d> rows;
    if (actual_h_x == nullptr || effective_count <= 0)
        return rows;
    const int usable_rows = std::min(
        effective_count, static_cast<int>(actual_h_x->rows()));
    rows.reserve(std::max(0, usable_rows));
    for (int row = 0; row < usable_rows; ++row)
        rows.push_back(actual_h_x->block<1, 6>(row, 0).transpose());
    return rows;
}

std::vector<Vector6d> worldRowsFromFast(const std::vector<Vector6d> &fast_rows,
                                       const Eigen::Matrix3d &R_WI)
{
    std::vector<Vector6d> rows;
    rows.reserve(fast_rows.size());
    for (const Vector6d &fast_row : fast_rows)
        rows.push_back(fastPoseRowToWorldDcreg(fast_row, R_WI));
    return rows;
}

InformationDiagnostics unavailableInformation()
{
    InformationDiagnostics output;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    output.H_paper.setConstant(missing);
    output.H_weighted.setConstant(missing);
    output.S_R_paper.setConstant(missing);
    output.S_t_paper.setConstant(missing);
    output.h_rank_tolerance = missing;
    output.h_trace_paper = missing;
    output.h_trace_weighted = missing;
    output.sr_trace_paper = missing;
    output.st_trace_paper = missing;
    output.sr_pseudo_logdet_paper = missing;
    output.st_pseudo_logdet_paper = missing;
    output.coupling_reduction_R_trace = missing;
    output.coupling_reduction_t_trace = missing;
    output.schur_R_range_residual = missing;
    output.schur_t_range_residual = missing;
    output.finite = false;
    return output;
}

std::uint64_t hashIndices(const std::vector<int> &indices)
{
    std::uint64_t hash = 14695981039346656037ULL;
    for (int index : indices)
        hash = appendIndexHash(hash, static_cast<std::uint64_t>(index));
    return hash;
}

void appendProjectorFramesHeader(std::ostringstream &stream,
                                 const std::string &prefix)
{
    appendSymmetric3Header(stream, prefix + "_I");
    appendSymmetric3Header(stream, prefix + "_L");
}

void appendProjectorFrames(std::ostringstream &stream,
                           const Eigen::Matrix3d &projector_world,
                           const ScanContext &context)
{
    Eigen::Matrix3d projector_imu = Eigen::Matrix3d::Constant(
        std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix3d projector_lidar = projector_imu;
    if (projector_world.array().isFinite().all()
        && context.R_WI.array().isFinite().all()
        && context.R_IL.array().isFinite().all())
    {
        projector_imu = context.R_WI.transpose() * projector_world * context.R_WI;
        projector_lidar = context.R_IL.transpose() * projector_imu * context.R_IL;
    }
    appendSymmetric3(stream, projector_imu);
    appendSymmetric3(stream, projector_lidar);
}

}  // namespace

InformationDiagnostics analyzePaperHessian(const Matrix6d &H_paper,
                                            int represented_row_count,
                                            double measurement_variance,
                                            double kappa_threshold)
{
    if (!(measurement_variance > 0.0) || !std::isfinite(measurement_variance))
        throw std::invalid_argument("measurement_variance must be finite and positive");
    if (!(kappa_threshold > 1.0) || !std::isfinite(kappa_threshold))
        throw std::invalid_argument("kappa_threshold must be finite and greater than one");

    InformationDiagnostics output;
    output.row_count = represented_row_count;
    output.H_paper = H_paper;
    output.H_weighted = output.H_paper / measurement_variance;
    output.h_trace_paper = output.H_paper.trace();
    output.h_trace_weighted = output.H_weighted.trace();
    output.h_rank = rank6(output.H_paper, &output.h_rank_tolerance);

    const Eigen::Matrix3d H_RR = output.H_paper.topLeftCorner<3, 3>();
    const Eigen::Matrix3d H_Rt = output.H_paper.topRightCorner<3, 3>();
    const Eigen::Matrix3d H_tR = output.H_paper.bottomLeftCorner<3, 3>();
    const Eigen::Matrix3d H_tt = output.H_paper.bottomRightCorner<3, 3>();

    const SymmetricResult hrr = symmetricAnalysis(H_RR);
    const SymmetricResult htt = symmetricAnalysis(H_tt);
    output.H_RR = spectralFrom(hrr, kappa_threshold);
    output.H_tt = spectralFrom(htt, kappa_threshold);

    output.schur_R_range_residual = relativeRangeResidual(
        htt.matrix, H_tR, htt.pseudoinverse);
    output.schur_t_range_residual = relativeRangeResidual(
        hrr.matrix, H_Rt, hrr.pseudoinverse);

    output.S_R_paper = H_RR - H_Rt * htt.pseudoinverse * H_tR;
    output.S_t_paper = H_tt - H_tR * hrr.pseudoinverse * H_Rt;

    const SymmetricResult sr = symmetricAnalysis(output.S_R_paper);
    const SymmetricResult st = symmetricAnalysis(output.S_t_paper);
    output.S_R = spectralFrom(sr, kappa_threshold);
    output.S_t = spectralFrom(st, kappa_threshold);
    output.sr_trace_paper = output.S_R_paper.trace();
    output.st_trace_paper = output.S_t_paper.trace();
    output.sr_pseudo_logdet_paper = pseudoLogdet(sr);
    output.st_pseudo_logdet_paper = pseudoLogdet(st);
    output.coupling_reduction_R_trace = H_RR.trace() - output.S_R_paper.trace();
    output.coupling_reduction_t_trace = H_tt.trace() - output.S_t_paper.trace();
    output.finite = output.finite && allFinite(output.H_paper)
                    && output.H_RR.finite && output.H_tt.finite
                    && output.S_R.finite && output.S_t.finite;
    return output;
}

InformationDiagnostics analyzeInformation(const std::vector<Vector6d> &rows,
                                          double measurement_variance,
                                          double kappa_threshold)
{
    Matrix6d H_paper = Matrix6d::Zero();
    bool finite = true;
    for (const Vector6d &row : rows)
    {
        if (!row.array().isFinite().all())
        {
            finite = false;
            continue;
        }
        H_paper += row * row.transpose();
    }
    InformationDiagnostics output = analyzePaperHessian(
        H_paper, static_cast<int>(rows.size()), measurement_variance,
        kappa_threshold);
    output.finite = output.finite && finite;
    return output;
}

Vector6d fastPoseRowToWorldDcreg(const Vector6d &fast_pose_row,
                                 const Eigen::Matrix3d &R_WI)
{
    Vector6d output;
    output.head<3>() = R_WI * fast_pose_row.tail<3>();
    output.tail<3>() = fast_pose_row.head<3>();
    return output;
}

struct CsvLogger::PendingRecord
{
    ScanContext context;
    RecordStatus record_status = RecordStatus::INVALID;
    std::string status_reason;
    std::string capture_stage = "prior_first_call";
    int measurement_model_call_index = 0;
    int reject_nn_count = 0;
    int reject_nn_distance_count = 0;
    int reject_plane_fit_count = 0;
    int reject_score_count = 0;
    int accepted_count = 0;
    int effective_count = 0;
    int not_evaluated_count = 0;
    bool count_conservation_applicable = true;
    int neighbor_supported_count = 0;
    int plane_valid_count = 0;
    bool count_conservation_ok = false;
    bool accepted_effective_equal = false;
    ScalarSummary plane_residual_signed;
    ScalarSummary plane_residual_absolute;
    ScalarSummary rejected_residual_signed;
    ScalarSummary rejected_residual_absolute;
    ScalarSummary accepted_residual_signed;
    ScalarSummary accepted_residual_absolute;
    ScalarSummary farthest_sq_distance;
    ScalarSummary score;
    CoverageSummary plane_coverage;
    CoverageSummary accepted_coverage;
    InformationDiagnostics plane_information;
    InformationDiagnostics accepted_information;
    double accepted_jacobian_max_abs_difference =
        std::numeric_limits<double>::quiet_NaN();
    int accepted_jacobian_compared_count = 0;
    std::uint64_t plane_valid_index_hash = 14695981039346656037ULL;
    std::uint64_t accepted_index_hash = 14695981039346656037ULL;
    double association_elapsed_ms = 0.0;
    double diagnostic_compute_ms = 0.0;
    std::vector<CandidateObservation> candidates;
    std::vector<Vector6d> accepted_fast_rows;
    bool write_candidate_sidecar = false;

    struct IterationRecord
    {
        ScanContext context;
        RecordStatus record_status = RecordStatus::INVALID;
        std::string status_reason;
        int measurement_model_call_index = 0;
        bool fresh_association = false;
        int accepted_count = 0;
        std::uint64_t accepted_index_hash = 14695981039346656037ULL;
        std::vector<int> accepted_indices;
        std::vector<Vector6d> accepted_fast_rows;
        InformationDiagnostics accepted_information;
    };
    std::vector<IterationRecord> iterations;
};

namespace
{

constexpr std::uint32_t kCandidateEndianMarker = 0x01020304U;
constexpr std::uint32_t kCandidateBinarySchema = 2U;
constexpr std::uint32_t kCandidateHeaderSize = 320U;
constexpr std::uint32_t kCandidateFrameHeaderSize = 64U;
constexpr std::uint32_t kCandidateFooterSize = 104U;
constexpr std::size_t kCandidateQueueCapacity = 64U;
constexpr std::uint32_t kCandidateFooterComplete = 1U;

void appendU32(std::vector<std::uint8_t> &bytes, std::uint32_t value)
{
    for (int shift = 0; shift < 32; shift += 8)
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
}

void appendI32(std::vector<std::uint8_t> &bytes, std::int32_t value)
{
    appendU32(bytes, static_cast<std::uint32_t>(value));
}

void appendU64(std::vector<std::uint8_t> &bytes, std::uint64_t value)
{
    for (int shift = 0; shift < 64; shift += 8)
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
}

void appendDouble(std::vector<std::uint8_t> &bytes, double value)
{
    static_assert(sizeof(double) == sizeof(std::uint64_t),
                  "DCReg binary sidecar requires IEEE-754 binary64 doubles");
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    appendU64(bytes, bits);
}

void appendMagic(std::vector<std::uint8_t> &bytes, const char (&magic)[9])
{
    bytes.insert(bytes.end(), magic, magic + 8);
}

bool appendHash64(std::vector<std::uint8_t> &bytes, const std::string &hash)
{
    if (hash.size() != 64U)
        return false;
    bytes.insert(bytes.end(), hash.begin(), hash.end());
    return true;
}

std::uint32_t crc32(const std::vector<std::uint8_t> &bytes)
{
    std::uint32_t crc = 0xffffffffU;
    for (std::uint8_t byte : bytes)
    {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320U &
                                static_cast<std::uint32_t>(-
                                    static_cast<std::int32_t>(crc & 1U)));
    }
    return crc ^ 0xffffffffU;
}

bool pathExists(const std::string &path)
{
    std::ifstream input(path.c_str(), std::ios::binary);
    return input.good();
}

bool writeBytes(std::ofstream &stream, const std::vector<std::uint8_t> &bytes)
{
    if (!bytes.empty())
        stream.write(reinterpret_cast<const char *>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
    return stream.good();
}

}  // namespace

struct CsvLogger::BinaryCandidateWriter
{
    struct Frame
    {
        std::uint64_t scan_index = 0;
        double sensor_time = 0.0;
        double bag_relative_time = 0.0;
        std::int32_t model_call_index = 0;
        std::vector<CandidateObservation> candidates;
    };

    bool start(const std::string &scan_path,
               const std::string &source_sha256,
               const std::string &config_sha256,
               const std::string &binary_sha256,
               const std::string &launch_sha256,
               double bag_start_time_s,
               double bag_duration_s,
               double window_start_s,
               double window_end_s)
    {
        final_path_ = siblingPath(scan_path, "dcreg_candidate_rows.v2.bin");
        active_path_ = final_path_ + ".active";
        if (pathExists(final_path_) || pathExists(active_path_))
            return false;

        stream_.open(active_path_.c_str(),
                     std::ios::out | std::ios::binary | std::ios::trunc);
        if (!stream_.is_open())
            return false;

        std::vector<std::uint8_t> header;
        header.reserve(kCandidateHeaderSize);
        appendMagic(header, "DCRBIN2\0");
        appendU32(header, kCandidateEndianMarker);
        appendU32(header, kCandidateBinarySchema);
        appendU32(header, kCandidateHeaderSize);
        appendU32(header, kCandidateFrameHeaderSize);
        appendU32(header, kCandidateFooterSize);
        appendU32(header, 0U);
        if (!appendHash64(header, source_sha256)
            || !appendHash64(header, config_sha256)
            || !appendHash64(header, binary_sha256)
            || !appendHash64(header, launch_sha256))
        {
            stream_.close();
            return false;
        }
        appendDouble(header, bag_start_time_s);
        appendDouble(header, bag_duration_s);
        appendDouble(header, window_start_s);
        appendDouble(header, window_end_s);
        if (header.size() != kCandidateHeaderSize || !writeBytes(stream_, header))
        {
            stream_.close();
            return false;
        }
        stream_.flush();
        if (!stream_.good())
        {
            stream_.close();
            return false;
        }

        started_at_ = std::chrono::steady_clock::now();
        worker_ = std::thread(&BinaryCandidateWriter::writerLoop, this);
        return true;
    }

    bool enqueue(Frame &&frame)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!healthy_ || stopping_)
            return false;
        if (queue_.size() >= kCandidateQueueCapacity)
        {
            healthy_ = false;
            error_code_ = 1U;
            stopping_ = true;
            condition_.notify_all();
            return false;
        }
        queue_.push_back(std::move(frame));
        queue_highwater_ = std::max<std::uint64_t>(
            queue_highwater_, static_cast<std::uint64_t>(queue_.size()));
        condition_.notify_one();
        return true;
    }

    bool healthy() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return healthy_;
    }

    bool finish()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        condition_.notify_all();
        if (worker_.joinable())
            worker_.join();

        bool clean = healthy();
        if (clean)
        {
            std::vector<std::uint8_t> footer;
            footer.reserve(kCandidateFooterSize);
            appendMagic(footer, "DCRDONE\0");
            appendU64(footer, frame_count_);
            appendU64(footer, record_count_);
            for (std::uint64_t count : stage_counts_)
                appendU64(footer, count);
            appendU64(footer, payload_bytes_);
            appendU64(footer, queue_highwater_);
            appendU64(footer, writer_elapsed_ns_);
            appendU32(footer, 0U);
            appendU32(footer, kCandidateFooterComplete);
            clean = footer.size() == kCandidateFooterSize
                    && writeBytes(stream_, footer);
            if (!clean)
                markFailed(3U);
        }
        if (stream_.is_open())
        {
            stream_.flush();
            clean = clean && stream_.good();
            stream_.close();
            clean = clean && !stream_.fail();
        }
        clean = clean && healthy();
        // link(2) provides no-replace publication on the same filesystem;
        // unlike rename(2), it cannot overwrite a destination created by a race.
        if (clean && ::link(active_path_.c_str(), final_path_.c_str()) != 0)
        {
            markFailed(4U);
            clean = false;
        }
        if (clean && ::unlink(active_path_.c_str()) != 0)
        {
            markFailed(6U);
            clean = false;
        }
        return clean;
    }

private:
    void markFailed(std::uint32_t error_code)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        healthy_ = false;
        if (error_code_ == 0U)
            error_code_ = error_code;
    }

    void writerLoop()
    {
#ifdef __linux__
        // Linux nice values are thread-specific when applied to this TID.
        // Failure is harmless: asynchronous isolation remains the contract.
        (void)setpriority(PRIO_PROCESS,
                          static_cast<id_t>(syscall(SYS_gettid)), 5);
#endif
        try
        {
            while (true)
            {
                Frame frame;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    condition_.wait(lock, [this]() {
                        return stopping_ || !queue_.empty();
                    });
                    if (queue_.empty())
                        break;
                    frame = std::move(queue_.front());
                    queue_.pop_front();
                }
                if (!writeFrame(frame))
                {
                    markFailed(2U);
                    break;
                }
            }
        }
        catch (...)
        {
            markFailed(5U);
        }
        writer_elapsed_ns_ = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started_at_).count());
    }

    bool writeFrame(const Frame &frame)
    {
        if (frame.candidates.size()
            > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
            return false;

        std::uint32_t distance_count = 0U;
        std::uint32_t geometry_count = 0U;
        std::vector<std::uint8_t> payload;
        payload.reserve(frame.candidates.size() * 5U);

        for (const CandidateObservation &candidate : frame.candidates)
        {
            const int stage = static_cast<int>(candidate.stage);
            if (stage < static_cast<int>(CandidateStage::NOT_EVALUATED)
                || stage > static_cast<int>(CandidateStage::ACCEPTED))
                return false;
            payload.push_back(static_cast<std::uint8_t>(stage));
        }
        for (const CandidateObservation &candidate : frame.candidates)
            appendI32(payload, static_cast<std::int32_t>(candidate.neighbor_count));
        for (const CandidateObservation &candidate : frame.candidates)
        {
            if (static_cast<int>(candidate.stage)
                >= static_cast<int>(CandidateStage::NN_DISTANCE))
            {
                appendDouble(payload, candidate.farthest_sq_distance);
                ++distance_count;
            }
        }
        for (const CandidateObservation &candidate : frame.candidates)
        {
            if (candidate.stage != CandidateStage::SCORE
                && candidate.stage != CandidateStage::ACCEPTED)
                continue;
            appendDouble(payload, candidate.signed_residual);
            appendDouble(payload, candidate.score);
            for (int component = 0; component < 3; ++component)
                appendDouble(payload, candidate.lever_world(component));
            for (int component = 0; component < 3; ++component)
                appendDouble(payload, candidate.normal_world(component));
            for (int component = 0; component < 6; ++component)
                appendDouble(payload, candidate.jacobian_world(component));
            ++geometry_count;
        }

        std::vector<std::uint8_t> frame_header;
        frame_header.reserve(kCandidateFrameHeaderSize);
        appendMagic(frame_header, "DCRFRAME");
        appendU64(frame_header, static_cast<std::uint64_t>(payload.size()));
        appendU64(frame_header, frame.scan_index);
        appendDouble(frame_header, frame.sensor_time);
        appendDouble(frame_header, frame.bag_relative_time);
        appendI32(frame_header, frame.model_call_index);
        appendU32(frame_header,
                  static_cast<std::uint32_t>(frame.candidates.size()));
        appendU32(frame_header, distance_count);
        appendU32(frame_header, geometry_count);
        appendU32(frame_header, crc32(payload));
        appendU32(frame_header, 0U);
        if (frame_header.size() != kCandidateFrameHeaderSize
            || !writeBytes(stream_, frame_header)
            || !writeBytes(stream_, payload))
            return false;

        ++frame_count_;
        record_count_ += static_cast<std::uint64_t>(frame.candidates.size());
        payload_bytes_ += static_cast<std::uint64_t>(payload.size());
        for (const CandidateObservation &candidate : frame.candidates)
            ++stage_counts_[static_cast<std::size_t>(candidate.stage)];
        return true;
    }

    std::string active_path_;
    std::string final_path_;
    std::ofstream stream_;
    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<Frame> queue_;
    std::thread worker_;
    bool stopping_ = false;
    bool healthy_ = true;
    std::uint32_t error_code_ = 0U;
    std::uint64_t queue_highwater_ = 0U;
    std::uint64_t frame_count_ = 0U;
    std::uint64_t record_count_ = 0U;
    std::array<std::uint64_t, 6> stage_counts_{{0U, 0U, 0U, 0U, 0U, 0U}};
    std::uint64_t payload_bytes_ = 0U;
    std::uint64_t writer_elapsed_ns_ = 0U;
    std::chrono::steady_clock::time_point started_at_;
};

CsvLogger::~CsvLogger()
{
    close();
}

bool CsvLogger::open(const std::string &path,
                     const std::string &source_sha256,
                     const std::string &config_sha256,
                     const std::string &binary_sha256,
                     const std::string &launch_sha256,
                     bool candidate_sidecar_enabled,
                     double bag_start_time_s,
                     double bag_duration_s,
                     double candidate_window_start_s,
                     double candidate_window_end_s)
{
    (void)close();
    storage_healthy_ = true;
    stream_.open(path.c_str(), std::ios::out | std::ios::trunc);
    if (!stream_.is_open())
        return false;
    iteration_stream_.open(siblingPath(path, "dcreg_iteration_stats.csv").c_str(),
                           std::ios::out | std::ios::trunc);
    if (!iteration_stream_.is_open())
    {
        close();
        return false;
    }
    if (candidate_sidecar_enabled)
    {
        candidate_writer_ = new BinaryCandidateWriter();
        if (!candidate_writer_->start(
                path, source_sha256, config_sha256, binary_sha256,
                launch_sha256, bag_start_time_s, bag_duration_s,
                candidate_window_start_s, candidate_window_end_s))
        {
            delete candidate_writer_;
            candidate_writer_ = nullptr;
            (void)close();
            return false;
        }
    }
    source_sha256_ = source_sha256;
    config_sha256_ = config_sha256;
    binary_sha256_ = binary_sha256;
    launch_sha256_ = launch_sha256;
    candidate_sidecar_enabled_ = candidate_sidecar_enabled;
    candidate_window_start_s_ = candidate_window_start_s;
    candidate_window_end_s_ = candidate_window_end_s;
    stream_ << header() << '\n';
    iteration_stream_ << iterationHeader() << '\n';
    stream_.flush();
    iteration_stream_.flush();
    return stream_.good() && iteration_stream_.good()
           && (!candidate_sidecar_enabled || candidate_writer_->healthy());
}

bool CsvLogger::isOpen() const
{
    return stream_.is_open();
}

bool CsvLogger::isHealthy() const
{
    return storage_healthy_
           && (!candidate_writer_ || candidate_writer_->healthy())
           && (!stream_.is_open() || stream_.good())
           && (!iteration_stream_.is_open() || iteration_stream_.good());
}

bool CsvLogger::close()
{
    if (pending_ != nullptr)
        storage_healthy_ = flushPending(
            std::numeric_limits<double>::quiet_NaN()) && storage_healthy_;
    if (stream_.is_open())
    {
        stream_.flush();
        storage_healthy_ = stream_.good() && storage_healthy_;
        stream_.close();
    }
    if (iteration_stream_.is_open())
    {
        iteration_stream_.flush();
        storage_healthy_ = iteration_stream_.good() && storage_healthy_;
        iteration_stream_.close();
    }
    if (candidate_writer_ != nullptr)
    {
        storage_healthy_ = candidate_writer_->finish() && storage_healthy_;
        delete candidate_writer_;
        candidate_writer_ = nullptr;
    }
    return storage_healthy_;
}

void CsvLogger::stageFirstCall(const ScanContext &context,
                               const std::vector<CandidateObservation> &candidates,
                               const Eigen::MatrixXd *actual_h_x,
                               int effective_count,
                               int measurement_model_call_index,
                               RecordStatus record_status,
                               const std::string &status_reason,
                               double association_elapsed_ms)
{
    if (!isOpen())
        return;
    const auto start = std::chrono::steady_clock::now();
    delete pending_;
    pending_ = new PendingRecord();
    PendingRecord &record = *pending_;
    record.context = context;
    record.record_status = record_status;
    record.status_reason = status_reason;
    record.measurement_model_call_index = measurement_model_call_index;
    record.effective_count = effective_count;
    record.association_elapsed_ms = association_elapsed_ms;
    record.candidates = candidates;
    record.accepted_fast_rows = copyFastRows(actual_h_x, effective_count);
    if (candidate_sidecar_enabled_
        && context.bag_relative_time >= candidate_window_start_s_
        && context.bag_relative_time <= candidate_window_end_s_)
        record.write_candidate_sidecar = true;

    const auto end = std::chrono::steady_clock::now();
    // This is callback capture/copy time. Post-update spectral work is added
    // in flushPending and no eigensolve, sort, or file I/O occurs here.
    record.diagnostic_compute_ms =
        std::chrono::duration<double, std::milli>(end - start).count();
}

void CsvLogger::stagePreModel(const ScanContext &context,
                              const std::string &status_reason)
{
    if (!isOpen())
        return;
    delete pending_;
    pending_ = new PendingRecord();
    pending_->context = context;
    pending_->record_status = RecordStatus::PREMODEL_SKIP;
    pending_->status_reason = status_reason;
    pending_->capture_stage = "pre_model_skip";
    pending_->measurement_model_call_index = -1;
    pending_->count_conservation_applicable = false;
    pending_->count_conservation_ok = false;
    pending_->accepted_effective_equal = false;
    pending_->plane_information = unavailableInformation();
    pending_->accepted_information = unavailableInformation();
}

void CsvLogger::stageIteration(const ScanContext &context,
                               const Eigen::MatrixXd *actual_h_x,
                               int effective_count,
                               const std::vector<int> &accepted_indices,
                               int measurement_model_call_index,
                               bool fresh_association,
                               RecordStatus record_status,
                               const std::string &status_reason)
{
    if (!isOpen() || pending_ == nullptr)
        return;
    PendingRecord::IterationRecord iteration;
    iteration.context = context;
    iteration.record_status = record_status;
    iteration.status_reason = status_reason;
    iteration.measurement_model_call_index = measurement_model_call_index;
    iteration.fresh_association = fresh_association;
    iteration.accepted_count = effective_count;
    iteration.accepted_indices = accepted_indices;
    iteration.accepted_fast_rows = copyFastRows(actual_h_x, effective_count);
    pending_->iterations.push_back(iteration);
}

std::string CsvLogger::header()
{
    std::ostringstream stream;
    stream << "schema_version,source_sha256,config_sha256,binary_sha256,launch_sha256"
           << ",scan_index,sensor_time,bag_relative_time,capture_stage,first_call"
           << ",measurement_model_call_index,record_status,status_reason"
           << ",axes_frame,pose_origin,rotation_perturbation,translation_perturbation"
           << ",measurement_variance,kappa_threshold,extrinsic_estimation_enabled"
           << ",numerical_rtol,numerical_atol"
           << ",raw_deskewed_count,downsampled_count,neighbor_supported_count"
           << ",plane_valid_count,reject_nn_count,reject_nn_distance_count"
           << ",reject_plane_fit_count,reject_score_count,accepted_count,effective_count"
           << ",not_evaluated_count,count_conservation_applicable,count_conservation_ok,accepted_effective_equal"
           << ",accepted_jacobian_compared_count,accepted_jacobian_max_abs_diff"
           << ",plane_valid_index_hash_fnv1a64,accepted_index_hash_fnv1a64";
    appendMatrix3Header(stream, "R_WI");
    stream << ",t_WI_x,t_WI_y,t_WI_z";
    appendMatrix3Header(stream, "R_IL");
    stream << ",t_IL_x,t_IL_y,t_IL_z";
    appendScalarSummaryHeader(stream, "plane_residual_signed");
    appendScalarSummaryHeader(stream, "plane_residual_abs");
    appendScalarSummaryHeader(stream, "score_rejected_residual_signed");
    appendScalarSummaryHeader(stream, "score_rejected_residual_abs");
    appendScalarSummaryHeader(stream, "accepted_residual_signed");
    appendScalarSummaryHeader(stream, "accepted_residual_abs");
    appendScalarSummaryHeader(stream, "farthest_sq_distance");
    appendScalarSummaryHeader(stream, "plane_score");
    stream << ",plane_lever_cov_eig0,plane_lever_cov_eig1,plane_lever_cov_eig2"
           << ",plane_normal_moment_eig0,plane_normal_moment_eig1,plane_normal_moment_eig2"
           << ",accepted_lever_cov_eig0,accepted_lever_cov_eig1,accepted_lever_cov_eig2"
           << ",accepted_normal_moment_eig0,accepted_normal_moment_eig1,accepted_normal_moment_eig2";
    appendInformationHeader(stream, "plane_valid");
    appendInformationHeader(stream, "accepted");
    appendProjectorFramesHeader(stream, "plane_valid_sr_weak_projector");
    appendProjectorFramesHeader(stream, "plane_valid_st_weak_projector");
    appendProjectorFramesHeader(stream, "accepted_sr_weak_projector");
    appendProjectorFramesHeader(stream, "accepted_st_weak_projector");
    stream << ",association_elapsed_ms,diagnostic_compute_ms,update_elapsed_ms";
    return stream.str();
}

std::string CsvLogger::iterationHeader()
{
    std::ostringstream stream;
    stream << "schema_version,source_sha256,config_sha256,binary_sha256,launch_sha256"
           << ",scan_index,sensor_time,bag_relative_time,capture_stage,first_call,is_final_valid_call"
           << ",measurement_model_call_index,fresh_association,record_status,status_reason"
           << ",accepted_count,accepted_index_hash_fnv1a64"
           << ",axes_frame,pose_origin,rotation_perturbation,translation_perturbation"
           << ",measurement_variance,kappa_threshold,numerical_rtol,numerical_atol";
    appendMatrix3Header(stream, "R_WI");
    stream << ",t_WI_x,t_WI_y,t_WI_z";
    appendMatrix3Header(stream, "R_IL");
    stream << ",t_IL_x,t_IL_y,t_IL_z";
    appendInformationHeader(stream, "accepted");
    appendProjectorFramesHeader(stream, "accepted_sr_weak_projector");
    appendProjectorFramesHeader(stream, "accepted_st_weak_projector");
    return stream.str();
}

std::string CsvLogger::candidateHeader()
{
    return "schema_version,source_sha256,config_sha256,binary_sha256,launch_sha256,"
           "scan_index,sensor_time,bag_relative_time,capture_stage,first_call,"
           "measurement_model_call_index,candidate_index,terminal_reason,neighbor_count,farthest_sq_distance,"
           "signed_residual,score,lever_world_x,lever_world_y,lever_world_z,"
           "normal_world_x,normal_world_y,normal_world_z,"
           "jacobian_rx,jacobian_ry,jacobian_rz,jacobian_tx,jacobian_ty,jacobian_tz";
}

std::string CsvLogger::candidateBinaryFormat()
{
    return "schema=2 endian=0x01020304 header_size=320 frame_header_size=64 "
           "footer_size=104 header_magic_hex=44435242494e3200 "
           "frame_magic_hex=4443524652414d45 footer_magic_hex=444352444f4e4500 "
           "queue_capacity=64 footer_complete_flag=1";
}

bool CsvLogger::flushPending(double update_elapsed_ms)
{
    if (pending_ == nullptr)
        return isHealthy();
    if (!isOpen())
    {
        delete pending_;
        pending_ = nullptr;
        storage_healthy_ = false;
        return false;
    }

    PendingRecord &record = *pending_;
    const auto post_update_start = std::chrono::steady_clock::now();

    std::vector<Vector6d> plane_rows;
    std::vector<Vector6d> accepted_rows_direct;
    std::vector<const CandidateObservation *> plane_observations;
    std::vector<const CandidateObservation *> accepted_observations;
    std::vector<double> plane_signed;
    std::vector<double> plane_absolute;
    std::vector<double> rejected_signed;
    std::vector<double> rejected_absolute;
    std::vector<double> accepted_signed;
    std::vector<double> accepted_absolute;
    std::vector<double> farthest_distances;
    std::vector<double> scores;
    plane_rows.reserve(record.candidates.size());
    accepted_rows_direct.reserve(record.candidates.size());

    for (std::size_t candidate_index = 0;
         candidate_index < record.candidates.size(); ++candidate_index)
    {
        const CandidateObservation &candidate = record.candidates[candidate_index];
        if (std::isfinite(candidate.farthest_sq_distance))
            farthest_distances.push_back(candidate.farthest_sq_distance);
        switch (candidate.stage)
        {
        case CandidateStage::NN_COUNT:
            ++record.reject_nn_count;
            break;
        case CandidateStage::NN_DISTANCE:
            ++record.reject_nn_distance_count;
            break;
        case CandidateStage::PLANE_FIT:
            ++record.reject_plane_fit_count;
            ++record.neighbor_supported_count;
            break;
        case CandidateStage::SCORE:
            ++record.reject_score_count;
            ++record.neighbor_supported_count;
            ++record.plane_valid_count;
            break;
        case CandidateStage::ACCEPTED:
            ++record.accepted_count;
            ++record.neighbor_supported_count;
            ++record.plane_valid_count;
            break;
        case CandidateStage::NOT_EVALUATED:
        default:
            ++record.not_evaluated_count;
            break;
        }

        if (candidate.stage == CandidateStage::SCORE
            || candidate.stage == CandidateStage::ACCEPTED)
        {
            record.plane_valid_index_hash = appendIndexHash(
                record.plane_valid_index_hash,
                static_cast<std::uint64_t>(candidate_index));
            plane_rows.push_back(candidate.jacobian_world);
            plane_observations.push_back(&candidate);
            plane_signed.push_back(candidate.signed_residual);
            plane_absolute.push_back(std::abs(candidate.signed_residual));
            scores.push_back(candidate.score);
        }
        if (candidate.stage == CandidateStage::SCORE)
        {
            rejected_signed.push_back(candidate.signed_residual);
            rejected_absolute.push_back(std::abs(candidate.signed_residual));
        }
        if (candidate.stage == CandidateStage::ACCEPTED)
        {
            record.accepted_index_hash = appendIndexHash(
                record.accepted_index_hash,
                static_cast<std::uint64_t>(candidate_index));
            accepted_rows_direct.push_back(candidate.jacobian_world);
            accepted_observations.push_back(&candidate);
            accepted_signed.push_back(candidate.signed_residual);
            accepted_absolute.push_back(std::abs(candidate.signed_residual));
        }
    }

    const std::vector<Vector6d> accepted_rows_actual = worldRowsFromFast(
        record.accepted_fast_rows, record.context.R_WI);
    double mapping_scale = 1.0;
    double mapping_difference = 0.0;
    const int compared_count = std::min(
        static_cast<int>(accepted_rows_actual.size()),
        static_cast<int>(accepted_rows_direct.size()));
    for (int index = 0; index < compared_count; ++index)
    {
        mapping_scale = std::max(
            mapping_scale, accepted_rows_direct[index].cwiseAbs().maxCoeff());
        mapping_difference = std::max(
            mapping_difference,
            (accepted_rows_actual[index] - accepted_rows_direct[index])
                .cwiseAbs().maxCoeff());
    }
    record.accepted_jacobian_compared_count = compared_count;
    if (compared_count > 0)
        record.accepted_jacobian_max_abs_difference = mapping_difference;

    if (record.capture_stage == "prior_first_call")
    {
        record.count_conservation_ok = record.not_evaluated_count == 0
            && static_cast<std::size_t>(record.reject_nn_count
                                        + record.reject_nn_distance_count
                                        + record.reject_plane_fit_count
                                        + record.reject_score_count
                                        + record.accepted_count)
               == record.context.downsampled_count;
        record.accepted_effective_equal = record.accepted_count == record.effective_count
            && static_cast<int>(record.accepted_fast_rows.size()) == record.effective_count;
    }
    record.plane_residual_signed = summarize(plane_signed);
    record.plane_residual_absolute = summarize(plane_absolute);
    record.rejected_residual_signed = summarize(rejected_signed);
    record.rejected_residual_absolute = summarize(rejected_absolute);
    record.accepted_residual_signed = summarize(accepted_signed);
    record.accepted_residual_absolute = summarize(accepted_absolute);
    record.farthest_sq_distance = summarize(farthest_distances);
    record.score = summarize(scores);
    record.plane_coverage = summarizeCoverage(plane_observations);
    record.accepted_coverage = summarizeCoverage(accepted_observations);
    if (record.capture_stage == "prior_first_call")
    {
        record.plane_information = analyzeInformation(plane_rows);
        record.accepted_information = analyzeInformation(accepted_rows_actual);
    }
    else
    {
        record.plane_information = unavailableInformation();
        record.accepted_information = unavailableInformation();
    }

    const double mapping_tolerance = std::max(
        kPrimaryAtol, kPrimaryRtol * mapping_scale);
    if (record.capture_stage == "prior_first_call"
        && (!record.count_conservation_ok
            || !record.accepted_effective_equal
            || compared_count != record.effective_count
            || (compared_count > 0 && mapping_difference > mapping_tolerance)))
    {
        record.record_status = RecordStatus::INVALID;
        if (!record.status_reason.empty())
            record.status_reason += ";";
        record.status_reason += "INSTRUMENTATION_INVARIANT_FAILED";
    }

    for (PendingRecord::IterationRecord &iteration : record.iterations)
    {
        iteration.accepted_index_hash = hashIndices(iteration.accepted_indices);
        iteration.accepted_information = analyzeInformation(worldRowsFromFast(
            iteration.accepted_fast_rows, iteration.context.R_WI));
        if (static_cast<int>(iteration.accepted_indices.size())
                != iteration.accepted_count
            || static_cast<int>(iteration.accepted_fast_rows.size())
                != iteration.accepted_count)
        {
            iteration.record_status = RecordStatus::INVALID;
            if (!iteration.status_reason.empty())
                iteration.status_reason += ";";
            iteration.status_reason += "ITERATION_COUNT_INVARIANT_FAILED";
        }
    }
    const auto post_update_end = std::chrono::steady_clock::now();
    record.diagnostic_compute_ms +=
        std::chrono::duration<double, std::milli>(
            post_update_end - post_update_start).count();

    const double inverse_variance = 1.0 / kLaserPointVariance;
    std::ostringstream row;
    row << std::setprecision(17)
        << kSchemaVersion << "," << escapeCsv(source_sha256_)
        << "," << escapeCsv(config_sha256_)
        << "," << escapeCsv(binary_sha256_)
        << "," << escapeCsv(launch_sha256_)
        << "," << record.context.scan_index
        << "," << record.context.sensor_time
        << "," << record.context.bag_relative_time
        << "," << record.capture_stage
        << "," << (record.capture_stage == "prior_first_call" ? 1 : 0)
        << "," << record.measurement_model_call_index
        << "," << recordStatusName(record.record_status)
        << "," << escapeCsv(record.status_reason)
        << ",W,IMU,left_SO3,additive_world"
        << "," << kLaserPointVariance
        << "," << kPrimaryKappaThreshold
        << "," << (record.context.extrinsic_estimation_enabled ? 1 : 0)
        << "," << kPrimaryRtol
        << "," << kPrimaryAtol
        << "," << record.context.raw_deskewed_count
        << "," << record.context.downsampled_count
        << "," << record.neighbor_supported_count
        << "," << record.plane_valid_count
        << "," << record.reject_nn_count
        << "," << record.reject_nn_distance_count
        << "," << record.reject_plane_fit_count
        << "," << record.reject_score_count
        << "," << record.accepted_count
        << "," << record.effective_count
        << "," << record.not_evaluated_count
        << "," << (record.count_conservation_applicable ? 1 : 0)
        << "," << (record.count_conservation_ok ? 1 : 0)
        << "," << (record.accepted_effective_equal ? 1 : 0)
        << "," << record.accepted_jacobian_compared_count
        << "," << record.accepted_jacobian_max_abs_difference
        << "," << hexHash(record.plane_valid_index_hash)
        << "," << hexHash(record.accepted_index_hash);
    appendMatrix3(row, record.context.R_WI);
    appendVector3(row, record.context.t_WI);
    appendMatrix3(row, record.context.R_IL);
    appendVector3(row, record.context.t_IL);
    appendScalarSummary(row, record.plane_residual_signed);
    appendScalarSummary(row, record.plane_residual_absolute);
    appendScalarSummary(row, record.rejected_residual_signed);
    appendScalarSummary(row, record.rejected_residual_absolute);
    appendScalarSummary(row, record.accepted_residual_signed);
    appendScalarSummary(row, record.accepted_residual_absolute);
    appendScalarSummary(row, record.farthest_sq_distance);
    appendScalarSummary(row, record.score);
    appendVector3(row, record.plane_coverage.lever_cov_eigenvalues);
    appendVector3(row, record.plane_coverage.normal_moment_eigenvalues);
    appendVector3(row, record.accepted_coverage.lever_cov_eigenvalues);
    appendVector3(row, record.accepted_coverage.normal_moment_eigenvalues);
    appendInformation(row, record.plane_information, inverse_variance);
    appendInformation(row, record.accepted_information, inverse_variance);
    appendProjectorFrames(row, record.plane_information.S_R.projector, record.context);
    appendProjectorFrames(row, record.plane_information.S_t.projector, record.context);
    appendProjectorFrames(row, record.accepted_information.S_R.projector, record.context);
    appendProjectorFrames(row, record.accepted_information.S_t.projector, record.context);
    row << "," << record.association_elapsed_ms
        << "," << record.diagnostic_compute_ms
        << "," << update_elapsed_ms;
    stream_ << row.str() << '\n';

    int final_valid_index = -1;
    for (std::size_t index = 0; index < record.iterations.size(); ++index)
        if (record.iterations[index].record_status == RecordStatus::VALID)
            final_valid_index = static_cast<int>(index);

    for (std::size_t index = 0; index < record.iterations.size(); ++index)
    {
        const PendingRecord::IterationRecord &iteration = record.iterations[index];
        const bool first_call =
            iteration.measurement_model_call_index
            == record.measurement_model_call_index;
        const bool final_valid = static_cast<int>(index) == final_valid_index;
        const char *capture_stage = first_call ? "prior_first_call"
                                    : final_valid ? "final_iteration"
                                                  : "intermediate_iteration";
        std::ostringstream lifecycle;
        lifecycle << std::setprecision(17)
                  << kSchemaVersion << "," << escapeCsv(source_sha256_)
                  << "," << escapeCsv(config_sha256_)
                  << "," << escapeCsv(binary_sha256_)
                  << "," << escapeCsv(launch_sha256_)
                  << "," << iteration.context.scan_index
                  << "," << iteration.context.sensor_time
                  << "," << iteration.context.bag_relative_time
                  << "," << capture_stage
                  << "," << (first_call ? 1 : 0)
                  << "," << (final_valid ? 1 : 0)
                  << "," << iteration.measurement_model_call_index
                  << "," << (iteration.fresh_association ? 1 : 0)
                  << "," << recordStatusName(iteration.record_status)
                  << "," << escapeCsv(iteration.status_reason)
                  << "," << iteration.accepted_count
                  << "," << hexHash(iteration.accepted_index_hash)
                  << ",W,IMU,left_SO3,additive_world"
                  << "," << kLaserPointVariance
                  << "," << kPrimaryKappaThreshold
                  << "," << kPrimaryRtol
                  << "," << kPrimaryAtol;
        appendMatrix3(lifecycle, iteration.context.R_WI);
        appendVector3(lifecycle, iteration.context.t_WI);
        appendMatrix3(lifecycle, iteration.context.R_IL);
        appendVector3(lifecycle, iteration.context.t_IL);
        appendInformation(lifecycle, iteration.accepted_information,
                          inverse_variance);
        appendProjectorFrames(lifecycle,
                              iteration.accepted_information.S_R.projector,
                              iteration.context);
        appendProjectorFrames(lifecycle,
                              iteration.accepted_information.S_t.projector,
                              iteration.context);
        iteration_stream_ << lifecycle.str() << '\n';
    }

    bool candidate_ok = true;
    if (candidate_writer_ != nullptr && record.write_candidate_sidecar)
    {
        BinaryCandidateWriter::Frame frame;
        frame.scan_index = record.context.scan_index;
        frame.sensor_time = record.context.sensor_time;
        frame.bag_relative_time = record.context.bag_relative_time;
        frame.model_call_index = static_cast<std::int32_t>(
            record.measurement_model_call_index);
        frame.candidates = std::move(record.candidates);
        candidate_ok = candidate_writer_->enqueue(std::move(frame));
    }
    else if (candidate_writer_ != nullptr)
        candidate_ok = candidate_writer_->healthy();

    storage_healthy_ = storage_healthy_ && stream_.good()
                       && iteration_stream_.good() && candidate_ok;
    delete pending_;
    pending_ = nullptr;
    return storage_healthy_;
}

}  // namespace dcreg
