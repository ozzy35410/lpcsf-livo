#include "dcreg/dcreg_diagnostics.h"

#include <Eigen/Core>

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace
{

void appendMatrix3Header(const std::string &prefix)
{
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            std::cout << ',' << prefix << '_' << row << column;
}

void appendVector3Header(const std::string &prefix)
{
    for (int index = 0; index < 3; ++index)
        std::cout << ',' << prefix << '_' << index;
}

void appendSpectralHeader(const std::string &prefix)
{
    appendVector3Header(prefix + "_raw_eig");
    appendVector3Header(prefix + "_eig");
    appendVector3Header(prefix + "_kappa");
    std::cout << ',' << prefix << "_rank"
              << ',' << prefix << "_weak_dim"
              << ',' << prefix << "_rank_tau"
              << ',' << prefix << "_defined";
    appendMatrix3Header(prefix + "_projector");
}

void appendMatrix3(const Eigen::Matrix3d &matrix)
{
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            std::cout << ',' << matrix(row, column);
}

void appendVector3(const Eigen::Vector3d &vector)
{
    for (int index = 0; index < 3; ++index)
        std::cout << ',' << vector(index);
}

void appendSpectral(const dcreg::Spectral3 &spectrum)
{
    appendVector3(spectrum.raw_eigenvalues);
    appendVector3(spectrum.eigenvalues);
    appendVector3(spectrum.kappa);
    std::cout << ',' << spectrum.rank
              << ',' << spectrum.weak_dimension
              << ',' << spectrum.rank_tolerance
              << ',' << (spectrum.spectrum_defined ? 1 : 0);
    appendMatrix3(spectrum.projector);
}

int writeBinaryFixture(const std::string &scan_path)
{
    const std::string source_hash(64, 'a');
    const std::string config_hash(64, 'b');
    const std::string binary_hash(64, 'c');
    const std::string launch_hash(64, 'd');
    dcreg::CsvLogger logger;
    if (!logger.open(scan_path, source_hash, config_hash, binary_hash,
                     launch_hash, true, 100.0, 20.0, 0.0, 20.0))
        return 4;

    dcreg::ScanContext context;
    context.scan_index = 7;
    context.sensor_time = 110.0;
    context.bag_relative_time = 10.0;
    context.raw_deskewed_count = 5;
    context.downsampled_count = 5;
    std::vector<dcreg::CandidateObservation> candidates(5);
    candidates[0].stage = dcreg::CandidateStage::NN_COUNT;
    candidates[0].neighbor_count = 4;
    candidates[1].stage = dcreg::CandidateStage::NN_DISTANCE;
    candidates[1].neighbor_count = 5;
    candidates[1].farthest_sq_distance = 6.0;
    candidates[2].stage = dcreg::CandidateStage::PLANE_FIT;
    candidates[2].neighbor_count = 5;
    candidates[2].farthest_sq_distance = 2.0;
    candidates[3].stage = dcreg::CandidateStage::SCORE;
    candidates[3].neighbor_count = 5;
    candidates[3].farthest_sq_distance = 1.0;
    candidates[3].signed_residual = 0.2;
    candidates[3].score = 0.8;
    candidates[3].lever_world = Eigen::Vector3d::UnitX();
    candidates[3].normal_world = Eigen::Vector3d::UnitZ();
    candidates[3].jacobian_world << 0.0, -1.0, 0.0, 0.0, 0.0, 1.0;
    candidates[4].stage = dcreg::CandidateStage::ACCEPTED;
    candidates[4].neighbor_count = 5;
    candidates[4].farthest_sq_distance = 0.5;
    candidates[4].signed_residual = 0.01;
    candidates[4].score = 0.95;
    candidates[4].lever_world = Eigen::Vector3d::Zero();
    candidates[4].normal_world = Eigen::Vector3d::UnitX();
    candidates[4].jacobian_world << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;

    Eigen::MatrixXd actual_h_x = Eigen::MatrixXd::Zero(1, 12);
    actual_h_x.block<1, 6>(0, 0) << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    const std::vector<int> accepted_indices(1, 4);
    logger.stageFirstCall(context, candidates, &actual_h_x, 1, 2,
                          dcreg::RecordStatus::VALID, "OK", 0.1);
    logger.stageIteration(context, &actual_h_x, 1, accepted_indices, 2, true,
                          dcreg::RecordStatus::VALID, "OK");
    if (!logger.flushPending(0.2) || !logger.close())
        return 5;
    return 0;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc == 2 && std::string(argv[1]) == "--logger-headers")
    {
        std::cout << "scan," << dcreg::CsvLogger::header() << '\n'
                  << "iteration," << dcreg::CsvLogger::iterationHeader() << '\n'
                  << "candidate," << dcreg::CsvLogger::candidateHeader() << '\n';
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--binary-format")
    {
        std::cout << dcreg::CsvLogger::candidateBinaryFormat() << '\n';
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--write-binary-fixture")
        return writeBinaryFixture(argv[2]);
    if (argc != 1)
    {
        std::cerr << "Usage: dcreg_fixture_cli [--logger-headers|--binary-format|"
                     "--write-binary-fixture SCAN_CSV_PATH]\n";
        return 2;
    }
    std::cout << "fixture_id,h_rank,h_rank_tau";
    appendMatrix3Header("S_R");
    appendMatrix3Header("S_t");
    appendSpectralHeader("H_RR");
    appendSpectralHeader("H_tt");
    appendSpectralHeader("S_R_spec");
    appendSpectralHeader("S_t_spec");
    std::cout << ",schur_R_range_residual,schur_t_range_residual\n";

    std::cout << std::setprecision(17);
    std::string fixture_id;
    while (std::cin >> fixture_id)
    {
        dcreg::Matrix6d hessian;
        for (int row = 0; row < 6; ++row)
            for (int column = 0; column < 6; ++column)
                if (!(std::cin >> hessian(row, column)))
                {
                    std::cerr << "Incomplete Hessian for " << fixture_id << '\n';
                    return 2;
                }
        try
        {
            const dcreg::InformationDiagnostics result =
                dcreg::analyzePaperHessian(hessian, 0);
            std::cout << fixture_id << ',' << result.h_rank
                      << ',' << result.h_rank_tolerance;
            appendMatrix3(result.S_R_paper);
            appendMatrix3(result.S_t_paper);
            appendSpectral(result.H_RR);
            appendSpectral(result.H_tt);
            appendSpectral(result.S_R);
            appendSpectral(result.S_t);
            std::cout << ',' << result.schur_R_range_residual
                      << ',' << result.schur_t_range_residual << '\n';
        }
        catch (const std::exception &error)
        {
            std::cerr << "DCReg analysis failed for " << fixture_id
                      << ": " << error.what() << '\n';
            return 3;
        }
    }
    return std::cin.eof() ? 0 : 2;
}
