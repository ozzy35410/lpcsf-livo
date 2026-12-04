#include "dcreg/dcreg_diagnostics.h"

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace
{

using dcreg::Matrix6d;
using dcreg::Vector6d;

std::vector<Vector6d> rowsFromPsd(const Matrix6d &information)
{
    Eigen::SelfAdjointEigenSolver<Matrix6d> solver(information);
    EXPECT_EQ(solver.info(), Eigen::Success);
    const Matrix6d rows_matrix =
        solver.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal()
        * solver.eigenvectors().transpose();
    std::vector<Vector6d> rows;
    for (int index = 0; index < 6; ++index)
        rows.push_back(rows_matrix.row(index).transpose());
    return rows;
}

std::vector<std::string> splitCsv(const std::string &line)
{
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (std::size_t index = 0; index < line.size(); ++index)
    {
        const char character = line[index];
        if (character == '"')
        {
            if (quoted && index + 1 < line.size() && line[index + 1] == '"')
            {
                field += '"';
                ++index;
            }
            else
            {
                quoted = !quoted;
            }
        }
        else if (character == ',' && !quoted)
        {
            fields.push_back(field);
            field.clear();
        }
        else
        {
            field += character;
        }
    }
    fields.push_back(field);
    return fields;
}

std::map<std::string, std::string> csvRowMap(const std::string &header,
                                             const std::string &row)
{
    const std::vector<std::string> keys = splitCsv(header);
    const std::vector<std::string> values = splitCsv(row);
    EXPECT_EQ(keys.size(), values.size());
    std::map<std::string, std::string> result;
    for (std::size_t index = 0; index < std::min(keys.size(), values.size()); ++index)
        result[keys[index]] = values[index];
    return result;
}

std::vector<std::uint8_t> readBinary(const std::string &path)
{
    std::ifstream input(path.c_str(), std::ios::binary);
    return std::vector<std::uint8_t>(
        std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

std::uint32_t readU32(const std::vector<std::uint8_t> &bytes,
                      std::size_t offset)
{
    EXPECT_LE(offset + 4U, bytes.size());
    std::uint32_t value = 0;
    for (int byte = 0; byte < 4; ++byte)
        value |= static_cast<std::uint32_t>(bytes[offset + byte]) << (8 * byte);
    return value;
}

std::uint64_t readU64(const std::vector<std::uint8_t> &bytes,
                      std::size_t offset)
{
    EXPECT_LE(offset + 8U, bytes.size());
    std::uint64_t value = 0;
    for (int byte = 0; byte < 8; ++byte)
        value |= static_cast<std::uint64_t>(bytes[offset + byte]) << (8 * byte);
    return value;
}

double readDouble(const std::vector<std::uint8_t> &bytes, std::size_t offset)
{
    const std::uint64_t bits = readU64(bytes, offset);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::uint32_t testCrc32(const std::vector<std::uint8_t> &bytes,
                        std::size_t offset, std::size_t size)
{
    std::uint32_t crc = 0xffffffffU;
    for (std::size_t index = offset; index < offset + size; ++index)
    {
        crc ^= bytes[index];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320U &
                                static_cast<std::uint32_t>(-
                                    static_cast<std::int32_t>(crc & 1U)));
    }
    return crc ^ 0xffffffffU;
}

TEST(DcregMath, FastRowMappingMatchesDirectWorldLeftJacobian)
{
    const Eigen::AngleAxisd angle(0.47, Eigen::Vector3d(1.0, -2.0, 0.5).normalized());
    const Eigen::Matrix3d R_WI = angle.toRotationMatrix();
    const Eigen::Vector3d p_I(1.2, -0.7, 2.1);
    const Eigen::Vector3d n_W = Eigen::Vector3d(0.3, 0.8, -0.4).normalized();
    const Eigen::Vector3d C = R_WI.transpose() * n_W;
    const Eigen::Vector3d A = p_I.cross(C);

    Vector6d fast_row;
    fast_row << n_W, A;
    const Vector6d mapped = dcreg::fastPoseRowToWorldDcreg(fast_row, R_WI);
    Vector6d direct;
    direct << (R_WI * p_I).cross(n_W), n_W;
    EXPECT_TRUE(mapped.isApprox(direct, 1e-13));
}

TEST(DcregMath, FullRankIsotropicGeometryIsNotWeak)
{
    Matrix6d information = Matrix6d::Identity();
    const dcreg::InformationDiagnostics diagnostics =
        dcreg::analyzeInformation(rowsFromPsd(information));
    EXPECT_EQ(diagnostics.h_rank, 6);
    EXPECT_EQ(diagnostics.S_R.rank, 3);
    EXPECT_EQ(diagnostics.S_t.rank, 3);
    EXPECT_EQ(diagnostics.S_R.weak_dimension, 0);
    EXPECT_EQ(diagnostics.S_t.weak_dimension, 0);
    EXPECT_TRUE(diagnostics.S_R.eigenvalues.isApprox(Eigen::Vector3d::Ones(), 1e-12));
    EXPECT_TRUE(diagnostics.S_t.eigenvalues.isApprox(Eigen::Vector3d::Ones(), 1e-12));
}

TEST(DcregMath, CouplingCanExposeAWeakConditionalDirection)
{
    Matrix6d information = Matrix6d::Identity();
    information(0, 3) = 0.9995;
    information(3, 0) = 0.9995;
    const dcreg::InformationDiagnostics diagnostics =
        dcreg::analyzeInformation(rowsFromPsd(information));
    EXPECT_TRUE(diagnostics.H_RR.eigenvalues.isApprox(Eigen::Vector3d::Ones(), 1e-10));
    EXPECT_TRUE(diagnostics.H_tt.eigenvalues.isApprox(Eigen::Vector3d::Ones(), 1e-10));
    EXPECT_EQ(diagnostics.S_R.weak_dimension, 1);
    EXPECT_EQ(diagnostics.S_t.weak_dimension, 1);
    EXPECT_GT(diagnostics.S_R.kappa(0), 10.0);
    EXPECT_GT(diagnostics.S_t.kappa(0), 10.0);
}

TEST(DcregMath, SingularEliminatedBlockUsesMoorePenrosePath)
{
    Matrix6d information = Matrix6d::Zero();
    information.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity();
    const dcreg::InformationDiagnostics diagnostics =
        dcreg::analyzeInformation(rowsFromPsd(information));
    EXPECT_EQ(diagnostics.H_RR.rank, 0);
    EXPECT_EQ(diagnostics.H_tt.rank, 3);
    EXPECT_FALSE(diagnostics.S_R.spectrum_defined);
    EXPECT_TRUE(diagnostics.S_t.spectrum_defined);
    EXPECT_EQ(diagnostics.S_t.weak_dimension, 0);
    EXPECT_TRUE(diagnostics.S_t.eigenvalues.isApprox(Eigen::Vector3d::Ones(), 1e-12));
}

TEST(DcregMath, ZeroRowsYieldUndefinedSpectraRatherThanInventedAxes)
{
    const dcreg::InformationDiagnostics diagnostics =
        dcreg::analyzeInformation(std::vector<Vector6d>());
    EXPECT_EQ(diagnostics.row_count, 0);
    EXPECT_FALSE(diagnostics.S_R.spectrum_defined);
    EXPECT_FALSE(diagnostics.S_t.spectrum_defined);
    EXPECT_TRUE(std::isnan(diagnostics.S_R.projector(0, 0)));
    EXPECT_TRUE(std::isnan(diagnostics.S_t.kappa(0)));
}

TEST(DcregMath, StrictThresholdEqualityIsNotWeak)
{
    Matrix6d information = Matrix6d::Identity();
    information(0, 0) = 1.0;
    information(1, 1) = 10.0;
    information(2, 2) = 10.0;
    const std::vector<Vector6d> rows = rowsFromPsd(information);
    const dcreg::InformationDiagnostics primary = dcreg::analyzeInformation(rows);
    EXPECT_NEAR(primary.S_R.kappa(0), 10.0, 1e-12);
    const dcreg::InformationDiagnostics exact_boundary =
        dcreg::analyzeInformation(rows, dcreg::kLaserPointVariance,
                                  primary.S_R.kappa(0));
    EXPECT_EQ(exact_boundary.S_R.weak_dimension, 0);
}

TEST(DcregMath, UniformScalingPreservesRatiosAndProjectors)
{
    Matrix6d information = Matrix6d::Identity();
    information(0, 0) = 0.01;
    const std::vector<Vector6d> rows = rowsFromPsd(information);
    std::vector<Vector6d> scaled = rows;
    for (Vector6d &row : scaled)
        row *= 7.0;
    const dcreg::InformationDiagnostics first = dcreg::analyzeInformation(rows);
    const dcreg::InformationDiagnostics second = dcreg::analyzeInformation(scaled);
    EXPECT_TRUE(first.S_R.kappa.isApprox(second.S_R.kappa, 1e-10));
    EXPECT_TRUE(first.S_R.projector.isApprox(second.S_R.projector, 1e-10));
    EXPECT_TRUE((49.0 * first.S_R.eigenvalues).isApprox(
        second.S_R.eigenvalues, 1e-10));
}

TEST(DcregMath, RowPermutationDoesNotChangeInformation)
{
    Matrix6d information = Matrix6d::Identity();
    information(0, 3) = information(3, 0) = 0.75;
    std::vector<Vector6d> rows = rowsFromPsd(information);
    const dcreg::InformationDiagnostics first = dcreg::analyzeInformation(rows);
    std::reverse(rows.begin(), rows.end());
    const dcreg::InformationDiagnostics second = dcreg::analyzeInformation(rows);
    EXPECT_TRUE(first.H_paper.isApprox(second.H_paper, 1e-12));
    EXPECT_TRUE(first.S_R_paper.isApprox(second.S_R_paper, 1e-12));
    EXPECT_TRUE(first.S_t_paper.isApprox(second.S_t_paper, 1e-12));
}

TEST(DcregMath, PaperAndWeightedScalesRemainExplicitlySeparate)
{
    const dcreg::InformationDiagnostics diagnostics =
        dcreg::analyzeInformation(rowsFromPsd(Matrix6d::Identity()));
    EXPECT_TRUE(diagnostics.H_paper.isApprox(Matrix6d::Identity(), 1e-12));
    EXPECT_TRUE(diagnostics.H_weighted.isApprox(
        Matrix6d::Identity() / dcreg::kLaserPointVariance, 1e-9));
}

TEST(DcregMath, FrozenAbsoluteRelativeRankCutoffIsApplied)
{
    Matrix6d information = Matrix6d::Identity();
    information(0, 0) = 5e-11;
    information(1, 1) = 2e-10;
    const dcreg::InformationDiagnostics diagnostics =
        dcreg::analyzeInformation(rowsFromPsd(information));
    EXPECT_NEAR(diagnostics.S_R.rank_tolerance, 1e-10, 1e-20);
    EXPECT_EQ(diagnostics.S_R.rank, 2);
    EXPECT_TRUE(std::isinf(diagnostics.S_R.kappa(0)));
    EXPECT_GT(diagnostics.S_R.kappa(1), 10.0);
}

TEST(DcregMath, OrthogonalFrameChangeTransformsWeakProjectorCovariantly)
{
    Matrix6d information = Matrix6d::Identity();
    information(0, 0) = 0.01;
    const std::vector<Vector6d> rows = rowsFromPsd(information);
    const dcreg::InformationDiagnostics reference =
        dcreg::analyzeInformation(rows);

    const Eigen::Matrix3d rotation = Eigen::AngleAxisd(
        0.61, Eigen::Vector3d(0.2, 1.0, -0.3).normalized()).toRotationMatrix();
    std::vector<Vector6d> rotated_rows;
    for (const Vector6d &row : rows)
    {
        Vector6d rotated;
        rotated.head<3>() = rotation * row.head<3>();
        rotated.tail<3>() = rotation * row.tail<3>();
        rotated_rows.push_back(rotated);
    }
    const dcreg::InformationDiagnostics rotated =
        dcreg::analyzeInformation(rotated_rows);
    EXPECT_TRUE(rotated.S_R.projector.isApprox(
        rotation * reference.S_R.projector * rotation.transpose(), 1e-10));
    EXPECT_TRUE(rotated.S_t.projector.isApprox(
        rotation * reference.S_t.projector * rotation.transpose(), 1e-10));
}

TEST(DcregCsv, FirstCallRecordHasConservedFunnelAndFreshZeroRowSemantics)
{
    const std::string path = "/tmp/lpcsf_test_dcreg_scan_stats.csv";
    const std::string iteration_path = "/tmp/dcreg_iteration_stats.csv";
    std::remove(path.c_str());
    std::remove(iteration_path.c_str());
    dcreg::CsvLogger logger;
    const std::string hash(64, 'a');
    ASSERT_TRUE(logger.open(path, hash, hash, hash, hash, false,
                            0.0, 1.0, 0.0, 0.0));

    dcreg::ScanContext context;
    context.scan_index = 7;
    context.sensor_time = 123.5;
    context.raw_deskewed_count = 10;
    context.downsampled_count = 5;
    std::vector<dcreg::CandidateObservation> candidates(5);
    candidates[0].stage = dcreg::CandidateStage::NN_COUNT;
    candidates[1].stage = dcreg::CandidateStage::NN_DISTANCE;
    candidates[1].farthest_sq_distance = 6.0;
    candidates[2].stage = dcreg::CandidateStage::PLANE_FIT;
    candidates[2].farthest_sq_distance = 2.0;
    candidates[3].stage = dcreg::CandidateStage::SCORE;
    candidates[4].stage = dcreg::CandidateStage::SCORE;
    for (int index = 3; index < 5; ++index)
    {
        candidates[index].farthest_sq_distance = 1.0;
        candidates[index].signed_residual = 0.25 * index;
        candidates[index].score = 0.8;
        candidates[index].lever_world = Eigen::Vector3d(index, 0.0, 0.0);
        candidates[index].normal_world = Eigen::Vector3d::UnitZ();
        candidates[index].jacobian_world << 0.0, -index, 0.0, 0.0, 0.0, 1.0;
    }
    logger.stageFirstCall(context, candidates, nullptr, 0, 2,
                          dcreg::RecordStatus::ZERO_EFFECTIVE,
                          "NO_EFFECTIVE_ROWS", 1.25);
    logger.stageIteration(context, nullptr, 0, std::vector<int>(), 2, true,
                          dcreg::RecordStatus::ZERO_EFFECTIVE,
                          "NO_EFFECTIVE_ROWS");
    ASSERT_TRUE(logger.flushPending(2.5));
    ASSERT_TRUE(logger.close());

    std::ifstream input(path.c_str());
    ASSERT_TRUE(input.good());
    std::string header;
    std::string row;
    ASSERT_TRUE(static_cast<bool>(std::getline(input, header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(input, row)));
    std::string unexpected;
    EXPECT_FALSE(static_cast<bool>(std::getline(input, unexpected)));
    EXPECT_EQ(splitCsv(header).size(), splitCsv(row).size());
    const std::map<std::string, std::string> values = csvRowMap(header, row);
    EXPECT_EQ(values.at("schema_version"), dcreg::kSchemaVersion);
    EXPECT_EQ(values.at("record_status"), "ZERO_EFFECTIVE");
    EXPECT_EQ(values.at("status_reason"), "NO_EFFECTIVE_ROWS");
    EXPECT_EQ(values.at("measurement_model_call_index"), "2");
    EXPECT_EQ(values.at("downsampled_count"), "5");
    EXPECT_EQ(values.at("reject_nn_count"), "1");
    EXPECT_EQ(values.at("reject_nn_distance_count"), "1");
    EXPECT_EQ(values.at("reject_plane_fit_count"), "1");
    EXPECT_EQ(values.at("reject_score_count"), "2");
    EXPECT_EQ(values.at("accepted_count"), "0");
    EXPECT_EQ(values.at("effective_count"), "0");
    EXPECT_EQ(values.at("count_conservation_applicable"), "1");
    EXPECT_EQ(values.at("count_conservation_ok"), "1");
    EXPECT_EQ(values.at("accepted_effective_equal"), "1");
    EXPECT_EQ(values.at("accepted_sr_spectrum_defined"), "0");
    EXPECT_EQ(values.at("accepted_st_spectrum_defined"), "0");

    std::ifstream iteration_input(iteration_path.c_str());
    std::string iteration_header, iteration_row;
    ASSERT_TRUE(static_cast<bool>(std::getline(iteration_input, iteration_header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(iteration_input, iteration_row)));
    const std::map<std::string, std::string> iteration_values =
        csvRowMap(iteration_header, iteration_row);
    EXPECT_EQ(iteration_values.at("first_call"), "1");
    EXPECT_EQ(iteration_values.at("measurement_model_call_index"), "2");
    EXPECT_EQ(iteration_values.at("is_final_valid_call"), "0");
    EXPECT_EQ(iteration_values.at("capture_stage"), "prior_first_call");
    std::remove(path.c_str());
    std::remove(iteration_path.c_str());
}

TEST(DcregCsv, ActualUpdateRowsAreMappedAndAuditedAgainstDirectRows)
{
    const std::string path = "/tmp/lpcsf_test_dcreg_actual_rows.csv";
    std::remove(path.c_str());
    dcreg::CsvLogger logger;
    const std::string hash(64, 'b');
    ASSERT_TRUE(logger.open(path, hash, hash, hash, hash, false,
                            0.0, 1.0, 0.0, 0.0));
    dcreg::ScanContext context;
    context.downsampled_count = 1;
    context.R_WI = Eigen::AngleAxisd(
        0.3, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d normal(0.0, 0.0, 1.0);
    const Eigen::Vector3d point_imu(1.0, 0.0, 2.0);
    const Eigen::Vector3d body_rotation =
        point_imu.cross(context.R_WI.transpose() * normal);
    Vector6d fast_row;
    fast_row << normal, body_rotation;
    const Vector6d direct = dcreg::fastPoseRowToWorldDcreg(fast_row, context.R_WI);

    std::vector<dcreg::CandidateObservation> candidates(1);
    candidates[0].stage = dcreg::CandidateStage::ACCEPTED;
    candidates[0].signed_residual = 0.01;
    candidates[0].score = 0.99;
    candidates[0].lever_world = context.R_WI * point_imu;
    candidates[0].normal_world = normal;
    candidates[0].jacobian_world = direct;
    Eigen::MatrixXd h_x = Eigen::MatrixXd::Zero(1, 12);
    h_x.block<1, 6>(0, 0) = fast_row.transpose();
    logger.stageFirstCall(context, candidates, &h_x, 1, 0,
                          dcreg::RecordStatus::VALID, "OK", 0.0);
    ASSERT_TRUE(logger.flushPending(0.0));
    ASSERT_TRUE(logger.close());

    std::ifstream input(path.c_str());
    std::string header;
    std::string row;
    ASSERT_TRUE(static_cast<bool>(std::getline(input, header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(input, row)));
    EXPECT_EQ(splitCsv(header).size(), splitCsv(row).size());
    const std::map<std::string, std::string> values = csvRowMap(header, row);
    EXPECT_EQ(values.at("accepted_jacobian_compared_count"), "1");
    EXPECT_LT(std::stod(values.at("accepted_jacobian_max_abs_diff")), 1e-14);
    EXPECT_EQ(values.at("accepted_count"), "1");
    EXPECT_EQ(values.at("effective_count"), "1");
    std::remove(path.c_str());
}

TEST(DcregCsv, PreModelSkipHasNoCandidateConservationClaim)
{
    const std::string path = "/tmp/lpcsf_test_dcreg_premodel.csv";
    std::remove(path.c_str());
    dcreg::CsvLogger logger;
    const std::string hash(64, 'c');
    ASSERT_TRUE(logger.open(path, hash, hash, hash, hash, false,
                            0.0, 1.0, 0.0, 0.0));
    dcreg::ScanContext context;
    context.raw_deskewed_count = 4;
    context.downsampled_count = 3;
    logger.stagePreModel(context, "PRE_MODEL_TOO_FEW");
    ASSERT_TRUE(logger.flushPending(0.0));
    ASSERT_TRUE(logger.close());

    std::ifstream input(path.c_str());
    std::string header;
    std::string row;
    ASSERT_TRUE(static_cast<bool>(std::getline(input, header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(input, row)));
    EXPECT_EQ(splitCsv(header).size(), splitCsv(row).size());
    const std::map<std::string, std::string> values = csvRowMap(header, row);
    EXPECT_EQ(values.at("capture_stage"), "pre_model_skip");
    EXPECT_EQ(values.at("reject_nn_count"), "0");
    EXPECT_EQ(values.at("reject_nn_distance_count"), "0");
    EXPECT_EQ(values.at("reject_plane_fit_count"), "0");
    EXPECT_EQ(values.at("reject_score_count"), "0");
    EXPECT_EQ(values.at("accepted_count"), "0");
    EXPECT_EQ(values.at("not_evaluated_count"), "0");
    EXPECT_EQ(values.at("count_conservation_applicable"), "0");
    EXPECT_EQ(values.at("count_conservation_ok"), "0");
    EXPECT_EQ(values.at("plane_valid_h_paper_rx_rx"), "nan");
    std::remove(path.c_str());
}

TEST(DcregCsv, LifecycleAndBinaryCandidateSidecarAreComplete)
{
    const std::string scan_path = "/tmp/lpcsf_test_dcreg_lifecycle.csv";
    const std::string iteration_path = "/tmp/dcreg_iteration_stats.csv";
    const std::string candidate_path = "/tmp/dcreg_candidate_rows.v2.bin";
    const std::string candidate_active_path = candidate_path + ".active";
    std::remove(scan_path.c_str());
    std::remove(iteration_path.c_str());
    std::remove(candidate_path.c_str());
    std::remove(candidate_active_path.c_str());
    const std::string hash(64, 'd');
    dcreg::CsvLogger logger;
    ASSERT_TRUE(logger.open(scan_path, hash, hash, hash, hash, true,
                            100.0, 10.0, 0.0, 10.0));

    dcreg::ScanContext context;
    context.scan_index = 11;
    context.sensor_time = 105.0;
    context.bag_relative_time = 5.0;
    context.raw_deskewed_count = 1;
    context.downsampled_count = 1;
    std::vector<dcreg::CandidateObservation> candidates(1);
    candidates[0].stage = dcreg::CandidateStage::ACCEPTED;
    candidates[0].neighbor_count = 5;
    candidates[0].farthest_sq_distance = 0.5;
    candidates[0].signed_residual = 0.01;
    candidates[0].score = 0.99;
    candidates[0].lever_world = Eigen::Vector3d::UnitX();
    candidates[0].normal_world = Eigen::Vector3d::UnitZ();
    candidates[0].jacobian_world << 0.0, -1.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::MatrixXd h_x = Eigen::MatrixXd::Zero(1, 12);
    h_x.block<1, 6>(0, 0) << 0.0, 0.0, 1.0, 0.0, -1.0, 0.0;
    const std::vector<int> accepted_indices(1, 0);
    // Use a nonzero call index to verify that "first" means the selected
    // first fresh-association call, not the literal call numbered zero.
    logger.stageFirstCall(context, candidates, &h_x, 1, 2,
                          dcreg::RecordStatus::VALID, "OK", 0.1);
    logger.stageIteration(context, &h_x, 1, accepted_indices, 2, true,
                          dcreg::RecordStatus::VALID, "OK");
    logger.stageIteration(context, &h_x, 1, accepted_indices, 3, false,
                          dcreg::RecordStatus::VALID, "OK");
    ASSERT_TRUE(logger.flushPending(0.2));
    EXPECT_TRUE(std::ifstream(candidate_active_path.c_str(), std::ios::binary).good());
    EXPECT_FALSE(std::ifstream(candidate_path.c_str(), std::ios::binary).good());
    ASSERT_TRUE(logger.close());
    EXPECT_FALSE(std::ifstream(candidate_active_path.c_str(), std::ios::binary).good());

    std::ifstream scan_input(scan_path.c_str());
    std::string scan_header, scan_row, extra;
    ASSERT_TRUE(static_cast<bool>(std::getline(scan_input, scan_header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(scan_input, scan_row)));
    EXPECT_FALSE(static_cast<bool>(std::getline(scan_input, extra)));
    EXPECT_EQ(splitCsv(scan_header).size(), splitCsv(scan_row).size());

    std::ifstream iteration_input(iteration_path.c_str());
    std::string iteration_header, first_iteration, final_iteration;
    ASSERT_TRUE(static_cast<bool>(std::getline(iteration_input, iteration_header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(iteration_input, first_iteration)));
    ASSERT_TRUE(static_cast<bool>(std::getline(iteration_input, final_iteration)));
    EXPECT_FALSE(static_cast<bool>(std::getline(iteration_input, extra)));
    EXPECT_EQ(splitCsv(iteration_header).size(), splitCsv(first_iteration).size());
    EXPECT_EQ(splitCsv(iteration_header).size(), splitCsv(final_iteration).size());
    const std::map<std::string, std::string> first_values =
        csvRowMap(iteration_header, first_iteration);
    const std::map<std::string, std::string> final_values =
        csvRowMap(iteration_header, final_iteration);
    EXPECT_EQ(first_values.at("capture_stage"), "prior_first_call");
    EXPECT_EQ(first_values.at("first_call"), "1");
    EXPECT_EQ(first_values.at("measurement_model_call_index"), "2");
    EXPECT_EQ(first_values.at("is_final_valid_call"), "0");
    EXPECT_EQ(final_values.at("capture_stage"), "final_iteration");
    EXPECT_EQ(final_values.at("measurement_model_call_index"), "3");
    EXPECT_EQ(final_values.at("is_final_valid_call"), "1");

    const std::vector<std::uint8_t> candidate_bytes = readBinary(candidate_path);
    // One accepted candidate: 1 stage + 4 neighbor + 8 distance + 14*8 geometry.
    const std::size_t expected_payload_size = 125U;
    ASSERT_EQ(candidate_bytes.size(), 320U + 64U + expected_payload_size + 104U);
    EXPECT_EQ(std::string(candidate_bytes.begin(), candidate_bytes.begin() + 7),
              "DCRBIN2");
    EXPECT_EQ(candidate_bytes[7], 0U);
    EXPECT_EQ(readU32(candidate_bytes, 8U), 0x01020304U);
    EXPECT_EQ(readU32(candidate_bytes, 12U), 2U);
    EXPECT_EQ(readU32(candidate_bytes, 16U), 320U);
    EXPECT_EQ(readU32(candidate_bytes, 20U), 64U);
    EXPECT_EQ(readU32(candidate_bytes, 24U), 104U);
    EXPECT_EQ(std::string(candidate_bytes.begin() + 32,
                          candidate_bytes.begin() + 96), hash);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, 288U), 100.0);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, 296U), 10.0);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, 304U), 0.0);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, 312U), 10.0);

    const std::size_t frame_offset = 320U;
    EXPECT_EQ(std::string(candidate_bytes.begin() + frame_offset,
                          candidate_bytes.begin() + frame_offset + 8),
              "DCRFRAME");
    EXPECT_EQ(readU64(candidate_bytes, frame_offset + 8U), expected_payload_size);
    EXPECT_EQ(readU64(candidate_bytes, frame_offset + 16U), 11U);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, frame_offset + 24U), 105.0);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, frame_offset + 32U), 5.0);
    EXPECT_EQ(readU32(candidate_bytes, frame_offset + 40U), 2U);
    EXPECT_EQ(readU32(candidate_bytes, frame_offset + 44U), 1U);
    EXPECT_EQ(readU32(candidate_bytes, frame_offset + 48U), 1U);
    EXPECT_EQ(readU32(candidate_bytes, frame_offset + 52U), 1U);
    EXPECT_EQ(readU32(candidate_bytes, frame_offset + 56U),
              testCrc32(candidate_bytes, frame_offset + 64U,
                        expected_payload_size));
    EXPECT_EQ(candidate_bytes[frame_offset + 64U],
              static_cast<std::uint8_t>(dcreg::CandidateStage::ACCEPTED));
    EXPECT_EQ(readU32(candidate_bytes, frame_offset + 65U), 5U);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, frame_offset + 69U), 0.5);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, frame_offset + 77U), 0.01);
    EXPECT_DOUBLE_EQ(readDouble(candidate_bytes, frame_offset + 85U), 0.99);

    const std::size_t footer_offset = frame_offset + 64U + expected_payload_size;
    EXPECT_EQ(std::string(candidate_bytes.begin() + footer_offset,
                          candidate_bytes.begin() + footer_offset + 7),
              "DCRDONE");
    EXPECT_EQ(candidate_bytes[footer_offset + 7U], 0U);
    EXPECT_EQ(readU64(candidate_bytes, footer_offset + 8U), 1U);
    EXPECT_EQ(readU64(candidate_bytes, footer_offset + 16U), 1U);
    EXPECT_EQ(readU64(candidate_bytes, footer_offset + 64U), 1U);
    EXPECT_EQ(readU64(candidate_bytes, footer_offset + 72U), expected_payload_size);
    EXPECT_GE(readU64(candidate_bytes, footer_offset + 80U), 1U);
    EXPECT_EQ(readU32(candidate_bytes, footer_offset + 96U), 0U);
    EXPECT_EQ(readU32(candidate_bytes, footer_offset + 100U), 1U);

    std::remove(scan_path.c_str());
    std::remove(iteration_path.c_str());
    std::remove(candidate_path.c_str());
    std::remove(candidate_active_path.c_str());
}

TEST(DcregCsv, BinaryCandidateSidecarNeverOverwritesExistingFinal)
{
    const std::string directory = "/tmp/lpcsf_dcreg_no_overwrite";
    const std::string scan_path = directory + "/dcreg_scan_stats.csv";
    const std::string iteration_path = directory + "/dcreg_iteration_stats.csv";
    const std::string candidate_path = directory + "/dcreg_candidate_rows.v2.bin";
    const std::string active_path = candidate_path + ".active";
    (void)::mkdir(directory.c_str(), 0700);
    std::remove(scan_path.c_str());
    std::remove(iteration_path.c_str());
    std::remove(candidate_path.c_str());
    std::remove(active_path.c_str());
    {
        std::ofstream existing(candidate_path.c_str(), std::ios::binary);
        ASSERT_TRUE(existing.good());
        existing << "ORIGINAL";
    }

    dcreg::CsvLogger logger;
    const std::string hash(64, 'e');
    EXPECT_FALSE(logger.open(scan_path, hash, hash, hash, hash, true,
                             100.0, 10.0, 0.0, 10.0));
    const std::vector<std::uint8_t> bytes = readBinary(candidate_path);
    EXPECT_EQ(std::string(bytes.begin(), bytes.end()), "ORIGINAL");
    EXPECT_FALSE(std::ifstream(active_path.c_str(), std::ios::binary).good());

    std::remove(scan_path.c_str());
    std::remove(iteration_path.c_str());
    std::remove(candidate_path.c_str());
    std::remove(active_path.c_str());
    (void)::rmdir(directory.c_str());
}

}  // namespace
