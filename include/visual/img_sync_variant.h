#pragma once
// U5S stage note 002: variants of the stamp pairing, each picking a real camera frame (so the cache key stays that
// frame's own stamp). 0 closest (stage note 001), 1 past = B only (a different pairing policy),
// 2 prev = the frame before the closest one, 3 next = the frame after it (defined input perturbations).
// ready: the frames needed to decide have arrived (A for 0-2; the frame after the closest one for 3).
#include "visual/img_sync.h"

namespace img_sync
{
inline int variantIndex(const Pick &p, int n, int variant, bool &ready)
{
    ready = p.ready;
    switch (variant)
    {
    case 1: return p.b;
    case 2: return p.chosen >= 1 ? p.chosen - 1 : -1;
    case 3:
        if (p.chosen < 0) return -1;
        ready = p.ready && p.chosen + 1 < n;
        return p.chosen + 1 < n ? p.chosen + 1 : -1;
    default: return p.chosen;
    }
}
}  // namespace img_sync
