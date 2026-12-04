#pragma once
// U3 stage note 005: read-only records of the iterated update, for the velocity-update decomposition.
// Used by esekfom.hpp (hooks) and laserMapping.cpp (writer); both are in one translation unit.
// Per valid iteration i: L = P_inv H_L^T z_L, V = P_inv H_V^T z_V, K_h, T = (K_x - I) dx_new, dx = K_h + T.
#include <Eigen/Core>
#include <algorithm>
#include <vector>

namespace lpcsf_vupd
{
struct Iter
{
    int iter = 0, rows = 0, lidar_rows = 0;
    bool split = false;
    Eigen::VectorXd KhL, KhV, Kh, T, dx;
};

inline bool &enabled() { static bool e = false; return e; }
inline int &lidar_rows() { static int v = 0; return v; }
inline std::vector<Iter> &iters() { static std::vector<Iter> v; return v; }
inline Iter &pending() { static Iter p; return p; }

// called after K_h is formed in the dense branch: the LiDAR rows are the first lidar_rows() rows
template <typename PB, typename HX, typename HV>
inline void split(const PB &Pblk, const HX &hx, const HV &h)
{
    Iter &p = pending();
    const int m = (int)hx.rows();
    const int nl = std::min(std::max(lidar_rows(), 0), m);
    p.rows = m;
    p.lidar_rows = nl;
    p.split = true;
    p.KhL = Pblk * (hx.topRows(nl).transpose() * h.head(nl));
    p.KhV = Pblk * (hx.bottomRows(m - nl).transpose() * h.tail(m - nl));
}

// called after dx_ is formed
template <typename V1, typename V2, typename V3>
inline void finish(int i, const V1 &Kh, const V2 &T, const V3 &dx)
{
    Iter p = pending();
    if (!p.split)
    {
        p.KhL = Eigen::VectorXd::Zero(Kh.size());
        p.KhV = Eigen::VectorXd::Zero(Kh.size());
    }
    p.iter = i;
    p.Kh = Kh;
    p.T = T;
    p.dx = dx;
    iters().push_back(p);
    pending().split = false;
}
}  // namespace lpcsf_vupd
