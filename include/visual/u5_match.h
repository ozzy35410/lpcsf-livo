#pragma once
// U5 stage note 001: best/second candidate tracker and the matching decision, in the order of the existing code
// (no candidate, descriptor gate, ratio test, 3D residual gate). Used by the comparison logger and the unit tests;
// the driving path keeps its own variables. Strict "<" keeps the first-visited candidate on equal distances.
namespace u5
{
enum Reason { ACCEPT = 0, NO_CANDIDATE = 1, DESC_GATE = 2, RATIO = 3, RESIDUAL_GATE = 4 };

template <typename P, typename K>
struct Best2
{
    const P *best = nullptr, *second = nullptr;
    double best_d = 1e9, second_d = 1e9, best_dist = -1.0, second_dist = -1.0;
    K best_key{};
    int n = 0;
    void offer(const P *p, const K &k, double d, double dist)
    {
        n++;
        if (d < best_d) { second_d = best_d; second = best; second_dist = best_dist; best_d = d; best = p; best_key = k; best_dist = dist; }
        else if (d < second_d) { second_d = d; second = p; second_dist = dist; }
    }
};

inline int decide(bool has_best, double best_d, bool has_second, double second_d, double best_dist,
                  double desc_gate, double ratio, double gate_residual)
{
    if (!has_best) return NO_CANDIDATE;
    if (best_d > desc_gate) return DESC_GATE;
    if (has_second && best_d > ratio * second_d) return RATIO;
    if (best_dist > gate_residual) return RESIDUAL_GATE;
    return ACCEPT;
}

template <typename P, typename K>
inline int decide(const Best2<P, K> &b, double desc_gate, double ratio, double gate_residual)
{
    return decide(b.best != nullptr, b.best_d, b.second != nullptr, b.second_d, b.best_dist, desc_gate, ratio, gate_residual);
}
}  // namespace u5
