// S1 stage note 001 §2 unit tests (no budget): projection against cv::fisheye::projectPoints (<= 1e-6 px),
// analytic Jacobians of the reprojection residual against central differences (relative error <= 1e-5),
// image-time pose interpolation on a synthetic constant-rate motion, and the arm-T frame chain of visual_manager.cpp.
// Build: g++ -O2 -std=c++14 -I../include test_s1_camera.cpp -I/usr/include/eigen3 $(pkg-config --cflags --libs opencv4)
#include <cstdio>
#include <random>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include "visual/s1_camera.h"

using Eigen::Matrix3d;
using Eigen::Vector2d;
using Eigen::Vector3d;

static std::mt19937 rng(7);
static double U(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static Vector3d randVec(double s) { return Vector3d(U(-s, s), U(-s, s), U(-s, s)); }
static Matrix3d randRot() { return s1::expSO3(randVec(M_PI)); }

int main()
{
  // HILTI 2022 cam0 (config/causal_repair/cr_exp01_r_d.yaml, as in workspace/s0_design_20261105/tools/s0_lib.py)
  s1::Fisheye cam;
  cam.fx = 351.31400364193297; cam.fy = 351.4911744656785; cam.cx = 367.8522793375995; cam.cy = 253.8402144980996;
  cam.k1 = -0.03696737352869157; cam.k2 = -0.008917880497032812; cam.k3 = 0.008912969593422046; cam.k4 = -0.0037685977496087313;
  int fails = 0;

  // 1) projection against cv::fisheye::projectPoints (double precision), points up to 85 deg off the axis
  {
    std::vector<cv::Point3d> pts;
    for (int i = 0; i < 20000; i++)
    {
      const double th = U(0.0, 85.0) * M_PI / 180.0, ph = U(-M_PI, M_PI), r = U(0.5, 60.0);
      pts.emplace_back(r * std::sin(th) * std::cos(ph), r * std::sin(th) * std::sin(ph), r * std::cos(th));
    }
    pts.emplace_back(0.0, 0.0, 3.0);  // on the axis
    std::vector<cv::Point2d> proj;
    cv::Mat K = (cv::Mat_<double>(3, 3) << cam.fx, 0, cam.cx, 0, cam.fy, cam.cy, 0, 0, 1);
    cv::Mat D = (cv::Mat_<double>(4, 1) << cam.k1, cam.k2, cam.k3, cam.k4);
    cv::fisheye::projectPoints(pts, proj, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), K, D);
    double worst = 0.0;
    for (size_t i = 0; i < pts.size(); i++)
    {
      Vector2d uv;
      cam.project(Vector3d(pts[i].x, pts[i].y, pts[i].z), uv);
      worst = std::max(worst, (uv - Vector2d(proj[i].x, proj[i].y)).norm());
    }
    const bool ok = worst <= 1e-6;
    fails += !ok;
    std::printf("TEST projection_vs_cv_fisheye: max |du| = %.3e px over %zu points -> %s\n", worst, pts.size(), ok ? "PASS" : "FAIL");
  }

  // 2) Jacobians of z = pi(X_c) - u_obs w.r.t. dp and dtheta (R <- R Exp(dtheta)), central differences
  {
    double worst_p = 0.0, worst_r = 0.0, worst_x = 0.0;
    int n = 0;
    for (int trial = 0; trial < 2000; trial++)
    {
      s1::ImageTimeCamera tc;
      tc.R_ci = randRot(); tc.t_ci = randVec(0.1);
      tc.R_d = s1::expSO3(randVec(0.02)); tc.p_d = randVec(0.02);
      const Matrix3d R_wb = randRot();
      const Vector3d t_wb = randVec(20.0);
      // a landmark in front of the camera, 1-40 m, up to 70 deg off the axis
      const double th = U(0.0, 70.0) * M_PI / 180.0, ph = U(-M_PI, M_PI), r = U(1.0, 40.0);
      const Vector3d xc(r * std::sin(th) * std::cos(ph), r * std::sin(th) * std::sin(ph), r * std::cos(th));
      // invert the chain: xc = R_ci R_d^T (q - p_d) + t_ci, q = R_wb^T (X - t_wb)
      const Vector3d q = tc.R_d * (tc.R_ci.transpose() * (xc - tc.t_ci)) + tc.p_d;
      const Vector3d X = R_wb * q + t_wb;
      if ((tc.toCamera(X, R_wb, t_wb) - xc).norm() > 1e-9) worst_x = std::max(worst_x, (tc.toCamera(X, R_wb, t_wb) - xc).norm());
      const Vector2d obs = Vector2d(U(0, 720), U(0, 540));
      Vector2d z0;
      Eigen::Matrix<double, 2, 6> H;
      if (!tc.reprojection(cam, X, obs, R_wb, t_wb, 0.25, z0, &H)) continue;
      Eigen::Matrix<double, 2, 6> Hn;
      const double h = 1e-6;
      for (int k = 0; k < 6; k++)
      {
        Vector3d d = Vector3d::Zero();
        d(k % 3) = h;
        Vector2d zp, zm;
        if (k < 3)
        {
          tc.reprojection(cam, X, obs, R_wb, t_wb + d, 0.0, zp, nullptr);
          tc.reprojection(cam, X, obs, R_wb, t_wb - d, 0.0, zm, nullptr);
        }
        else
        {
          tc.reprojection(cam, X, obs, R_wb * s1::expSO3(d), t_wb, 0.0, zp, nullptr);
          tc.reprojection(cam, X, obs, R_wb * s1::expSO3(-d), t_wb, 0.0, zm, nullptr);
        }
        Hn.col(k) = (zp - zm) / (2 * h);
      }
      worst_p = std::max(worst_p, (H.leftCols<3>() - Hn.leftCols<3>()).norm() / Hn.leftCols<3>().norm());
      worst_r = std::max(worst_r, (H.rightCols<3>() - Hn.rightCols<3>()).norm() / Hn.rightCols<3>().norm());
      n++;
    }
    const bool ok = worst_p <= 1e-5 && worst_r <= 1e-5 && worst_x <= 1e-9 && n > 1900;
    fails += !ok;
    std::printf("TEST reprojection_jacobian: %d cases, max relative error dp %.2e, dtheta %.2e (chain %.1e) -> %s\n", n, worst_p,
                worst_r, worst_x, ok ? "PASS" : "FAIL");
  }

  // 3) image-time pose on a synthetic constant-rate motion (body rate w, world velocity v), 400 Hz states
  {
    double worst_R = 0.0, worst_p = 0.0;
    for (int trial = 0; trial < 200; trial++)
    {
      const Vector3d w = randVec(1.5), v = randVec(1.5);
      const Matrix3d R0 = randRot();
      const Vector3d p0 = randVec(50.0);
      const double t0 = 1649856228.0 + U(0, 100), T = 0.1;
      auto Rt = [&](double t) { return Matrix3d(R0 * s1::expSO3(w * (t - t0))); };
      auto pt = [&](double t) { return Vector3d(p0 + v * (t - t0)); };
      std::vector<s1::ImuState> st;
      for (double t = t0; t < t0 + T - 1e-9; t += 0.0025) st.push_back({t, Rt(t), pt(t)});
      const s1::ImuState end{t0 + T, Rt(t0 + T), pt(t0 + T)};
      st.push_back(end);
      for (int k = 0; k < 50; k++)
      {
        const double tq = t0 + T + U(-0.03, 0.0125);  // images are 3-30 ms before or up to 12.5 ms after the scan end
        Matrix3d Rd;
        Vector3d pd;
        s1::relativePose(st, end, tq, w, v, Vector3d::Zero(), Rd, pd);
        const Matrix3d Rref = end.R.transpose() * Rt(tq);
        const Vector3d pref = end.R.transpose() * (pt(tq) - end.p);
        worst_R = std::max(worst_R, Eigen::AngleAxisd(Rref.transpose() * Rd).angle());
        worst_p = std::max(worst_p, (pref - pd).norm());
      }
    }
    const bool ok = worst_R <= 1e-9 && worst_p <= 1e-9;
    fails += !ok;
    std::printf("TEST image_time_pose_constant_rate: max rotation error %.2e rad, position %.2e m -> %s\n", worst_R, worst_p,
                ok ? "PASS" : "FAIL");
  }

  // 4) arm-T chain of visual_manager.cpp: a LiDAR point projected with s1_Rcl_/s1_tcl_ and back-projected with its
  //    z-depth returns to the same point in the scan-end body frame
  {
    double worst = 0.0;
    for (int trial = 0; trial < 2000; trial++)
    {
      const Matrix3d R_ci = randRot(), R_il = randRot(), R_d = s1::expSO3(randVec(0.02));
      const Vector3d t_ci = randVec(0.1), t_il = randVec(0.1), p_d = randVec(0.02);
      const Matrix3d A = R_ci * R_d.transpose();
      const Matrix3d Rcl = A * R_il;
      const Vector3d tcl = A * (t_il - p_d) + t_ci;
      const Vector3d p_l = randVec(30.0);
      const Vector3d p_c = Rcl * p_l + tcl;
      if (p_c.z() < 0.5) continue;
      const Vector3d ray(p_c.x() / p_c.z(), p_c.y() / p_c.z(), 1.0);  // the fork back-projects ray * z-depth
      const Vector3d pc2 = ray * p_c.z();
      const Vector3d p_b = R_d * (R_ci.transpose() * (pc2 - t_ci)) + p_d;  // R_imu_cam_ p_c + t_imu_cam_, then T
      worst = std::max(worst, (p_b - (R_il * p_l + t_il)).norm());
    }
    const bool ok = worst <= 1e-9;
    fails += !ok;
    std::printf("TEST arm_T_frame_chain: max error %.2e m -> %s\n", worst, ok ? "PASS" : "FAIL");
  }
  std::printf("SUMMARY %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
