#pragma once
// U5S stage note 001: scan-image pairing by stamp. B = latest image with stamp <= T, A = earliest image with stamp > T.
// Ready once A exists (the camera topic arrives in stamp order, so no later image can be closer than A).
// Choice: the smaller |stamp - T| of B and A; on an exact tie B (the earlier image).
#include <cmath>

namespace img_sync
{
struct Pick
{
    int b = -1, a = -1, chosen = -1;
    bool ready = false;
};

// stamps: ascending (random access, size())
template <typename Seq>
inline Pick pick(const Seq &stamps, double T)
{
    Pick p;
    for (int i = 0; i < (int)stamps.size(); i++)
    {
        if (stamps[i] <= T) p.b = i;
        else { p.a = i; break; }
    }
    p.ready = p.a >= 0;
    if (p.b >= 0 && p.a >= 0) p.chosen = (std::fabs(stamps[p.a] - T) < std::fabs(stamps[p.b] - T)) ? p.a : p.b;
    else p.chosen = p.b >= 0 ? p.b : p.a;
    return p;
}
}  // namespace img_sync
