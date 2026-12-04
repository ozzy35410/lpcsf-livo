// S1 stage note 001 (workspace/s1_visual_20261105/docs/S1_STAGE_NOTE_001.md): camera math for the arms T, D, R, P.
//  - equidistant (Kannala-Brandt / OpenCV fisheye) projection and its Jacobian;
//  - the reprojection residual of a world landmark and its Jacobian with respect to the FAST-LIO error state
//    (position dp, rotation dtheta with R <- R Exp(dtheta)), for a camera at the image time;
//  - the IMU pose at the image time from the propagated poses of the scan (arm T).
// Header-only so that test_s1/test_s1_camera.cpp can check it against cv::fisheye and numeric differences.
#ifndef FAST_LIO_VISUAL_S1_CAMERA_H
#define FAST_LIO_VISUAL_S1_CAMERA_H

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace s1
{

struct Fisheye
{
  double fx = 0, fy = 0, cx = 0, cy = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0;

  // Camera-frame point -> pixel. False if the point is not in front (z <= 1e-9). J = d(u, v) / d(X) if given.
  bool project(const Eigen::Vector3d &X, Eigen::Vector2d &uv, Eigen::Matrix<double, 2, 3> *J = nullptr) const
  {
    const double z = X.z();
    if (!(z > 1e-9)) return false;
    const double a = X.x() / z, b = X.y() / z;
    const double r2 = a * a + b * b, r = std::sqrt(r2);
    const double th = std::atan(r);
    const double t2 = th * th, t4 = t2 * t2, t6 = t4 * t2, t8 = t4 * t4;
    const double thd = th * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
    const bool far = r > 1e-8;  // as cv::fisheye::projectPoints
    const double s = far ? thd / r : 1.0;
    uv << fx * s * a + cx, fy * s * b + cy;
    if (J)
    {
      double dsa = 0.0, dsb = 0.0;
      if (far)
      {
        const double dthd = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8;
        const double ds_dr = (dthd * r / (1.0 + r2) - thd) / r2;
        dsa = ds_dr * a / r;
        dsb = ds_dr * b / r;
      }
      Eigen::Matrix2d Jab;
      Jab << fx * (s + a * dsa), fx * a * dsb,
             fy * b * dsa, fy * (s + b * dsb);
      Eigen::Matrix<double, 2, 3> Jx;
      Jx << 1.0 / z, 0.0, -a / z,
            0.0, 1.0 / z, -b / z;
      *J = Jab * Jx;
    }
    return true;
  }
};

inline Eigen::Matrix3d skew(const Eigen::Vector3d &v)
{
  Eigen::Matrix3d S;
  S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return S;
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d &w)
{
  const double a = w.norm();
  if (a < 1e-12) return Eigen::Matrix3d::Identity() + skew(w);
  return Eigen::AngleAxisd(a, w / a).toRotationMatrix();
}

// Camera at the image time. The state is the IMU pose at the scan end (R_wb, t_wb); the image-time IMU pose in the
// scan-end body frame is (R_d, p_d), held fixed during the iterated update; T_ci maps IMU to camera.
struct ImageTimeCamera
{
  Eigen::Matrix3d R_ci = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_ci = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_d = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_d = Eigen::Vector3d::Zero();

  Eigen::Vector3d toCamera(const Eigen::Vector3d &X_w, const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb) const
  {
    const Eigen::Vector3d q = R_wb.transpose() * (X_w - t_wb);
    return R_ci * (R_d.transpose() * (q - p_d)) + t_ci;
  }

  // z = pi(X_c) - uv_obs (2 rows) and H = dz / d(dp, dtheta). False if the landmark is not in front of the camera.
  bool reprojection(const Fisheye &cam, const Eigen::Vector3d &X_w, const Eigen::Vector2d &uv_obs,
                    const Eigen::Matrix3d &R_wb, const Eigen::Vector3d &t_wb, double z_min,
                    Eigen::Vector2d &z, Eigen::Matrix<double, 2, 6> *H) const
  {
    const Eigen::Vector3d q = R_wb.transpose() * (X_w - t_wb);
    const Eigen::Matrix3d A = R_ci * R_d.transpose();
    const Eigen::Vector3d xc = A * (q - p_d) + t_ci;
    if (!(xc.z() > z_min)) return false;
    Eigen::Vector2d uv;
    Eigen::Matrix<double, 2, 3> J;
    if (!cam.project(xc, uv, H ? &J : nullptr)) return false;
    z = uv - uv_obs;
    if (H)
    {
      H->block<2, 3>(0, 0) = -J * A * R_wb.transpose();  // dq/d(dp) = -R_wb^T
      H->block<2, 3>(0, 3) = J * A * skew(q);           // dq/d(dtheta) = [q]x for R_wb <- R_wb Exp(dtheta)
    }
    return true;
  }
};

// One propagated IMU state of the scan (absolute time, world rotation and position).
struct ImuState
{
  double t;
  Eigen::Matrix3d R;
  Eigen::Vector3d p;
};

// IMU pose at absolute time t from states sorted by time (linear in position, slerp in rotation). Before the first
// state: the first state. After the last state: constant rate from it (body angular rate w_body, world velocity v,
// world acceleration a). Returns the pose in the frame of `ref` (R_d = R_ref^T R(t), p_d = R_ref^T (p(t) - p_ref)).
inline void relativePose(const std::vector<ImuState> &s, const ImuState &ref, double t, const Eigen::Vector3d &w_body,
                         const Eigen::Vector3d &v, const Eigen::Vector3d &a, Eigen::Matrix3d &R_d, Eigen::Vector3d &p_d)
{
  Eigen::Matrix3d R;
  Eigen::Vector3d p;
  if (s.empty() || t <= s.front().t)
  {
    R = s.empty() ? ref.R : s.front().R;
    p = s.empty() ? ref.p : s.front().p;
  }
  else if (t >= s.back().t)
  {
    const double dt = t - s.back().t;
    R = s.back().R * expSO3(w_body * dt);
    p = s.back().p + v * dt + 0.5 * a * dt * dt;
  }
  else
  {
    const auto it = std::upper_bound(s.begin(), s.end(), t, [](double x, const ImuState &e) { return x < e.t; });
    const ImuState &h = *(it - 1), &k = *it;
    const double u = (k.t - h.t) > 1e-12 ? (t - h.t) / (k.t - h.t) : 0.0;
    const Eigen::Quaterniond qh(h.R), qk(k.R);
    R = qh.slerp(u, qk).toRotationMatrix();
    p = h.p + u * (k.p - h.p);
  }
  R_d = ref.R.transpose() * R;
  p_d = ref.R.transpose() * (p - ref.p);
}

}  // namespace s1

#endif  // FAST_LIO_VISUAL_S1_CAMERA_H
