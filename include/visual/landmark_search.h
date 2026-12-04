// U3 (stage note 002): candidate gathering for the visual landmark search, shared by the estimator
// (VisualManager) and the unit tests. Both functions only read the map and the index; they return the
// landmarks that the voxel scan would pass to consider(), in the order it would pass them.
//
// Entry needs: Eigen::Vector3d p_world; uint32_t index_gen; mutable int index_seen.
#ifndef FAST_LIO_VISUAL_LANDMARK_SEARCH_H
#define FAST_LIO_VISUAL_LANDMARK_SEARCH_H

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#include "visual/landmark_index.h"

namespace lm_search
{

inline uint32_t fbits(float v)
{
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return u;
}

// tree point h stands for the current landmark e (same generation, same float coordinates)
template <class Entry>
bool sameIdentity(const LmHit &h, const Entry &e)
{
  return h.gen == e.index_gen && fbits(h.x) == fbits((float)e.p_world.x()) &&
         fbits(h.y) == fbits((float)e.p_world.y()) && fbits(h.z) == fbits((float)e.p_world.z());
}

// The Stage 8 voxel scan: keys of the 11^3 cube visited in the order dx, dy, dz.
template <class Key, class Map, class Entry = typename Map::mapped_type>
void gatherVoxel(const Map &map, const Key &c, int R, std::vector<std::pair<Key, const Entry *>> &out)
{
  out.clear();
  for (int dx = -R; dx <= R; dx++)
    for (int dy = -R; dy <= R; dy++)
      for (int dz = -R; dz <= R; dz++)
      {
        auto it = map.find(Key{c.x + dx, c.y + dy, c.z + dz});
        if (it == map.end()) continue;
        out.emplace_back(it->first, &it->second);
      }
}

// The tree query over the same cube: identity filter against the map, then sorted by key, which is the
// voxel scan's visiting order (one landmark per key).
template <class Key, class Map, class Entry = typename Map::mapped_type>
void gatherTree(LandmarkIndex &index, const Map &map, const Key &c, int R, double voxel,
                std::vector<LmHit> &hits, std::vector<std::pair<Key, const Entry *>> &out)
{
  out.clear();
  index.box({c.x - R, c.y - R, c.z - R}, {c.x + R, c.y + R, c.z + R}, voxel, hits);
  for (const LmHit &h : hits)
  {
    if (h.key.x < c.x - R || h.key.x > c.x + R || h.key.y < c.y - R || h.key.y > c.y + R ||
        h.key.z < c.z - R || h.key.z > c.z + R)
      continue;
    auto it = map.find(Key{h.key.x, h.key.y, h.key.z});
    if (it == map.end() || !sameIdentity(h, it->second)) continue;  // stale point
    out.emplace_back(it->first, &it->second);
  }
  std::sort(out.begin(), out.end(), [](const std::pair<Key, const Entry *> &a, const std::pair<Key, const Entry *> &b) {
    if (a.first.x != b.first.x) return a.first.x < b.first.x;
    if (a.first.y != b.first.y) return a.first.y < b.first.y;
    return a.first.z < b.first.z;
  });
}

// Same keys, same landmark objects, same order.
template <class Key, class Entry>
bool sameList(const std::vector<std::pair<Key, const Entry *>> &a, const std::vector<std::pair<Key, const Entry *>> &b)
{
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++)
    if (!(a[i].first == b[i].first) || a[i].second != b[i].second) return false;
  return true;
}

struct Consistency
{
  long tree_points = 0, valid = 0, stale = 0, duplicates = 0, missing = 0;
  bool ok = false;
};

// Full key-landmark correspondence: every live landmark has exactly one tree point with its identity.
// `stamp` must differ between calls (marks landmarks already seen through index_seen).
template <class Key, class Map>
Consistency checkConsistency(LandmarkIndex &index, const Map &map, std::vector<LmHit> &scratch, int stamp)
{
  Consistency r;
  index.all(scratch);
  r.tree_points = (long)scratch.size();
  for (const LmHit &h : scratch)
  {
    auto it = map.find(Key{h.key.x, h.key.y, h.key.z});
    if (it == map.end() || !sameIdentity(h, it->second)) { r.stale++; continue; }
    if (it->second.index_seen == stamp) { r.duplicates++; continue; }
    it->second.index_seen = stamp;
    r.valid++;
  }
  r.missing = (long)map.size() - r.valid;
  r.ok = r.duplicates == 0 && r.missing == 0;
  return r;
}

}  // namespace lm_search

#endif  // FAST_LIO_VISUAL_LANDMARK_SEARCH_H
