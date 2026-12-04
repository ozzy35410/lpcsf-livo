// U3 (stage note 002): ikd-Tree index of the visual landmark store.
//
// The tree is a namespaced copy of the ikd-Tree (visual/lm_ikd) with synchronous rebuilds only and no rebuild
// thread; it is included only by landmark_index.cpp, never together with the LiDAR tree's header.
// Each tree point carries the landmark's voxel key (normal_x/y/z) and generation (curvature), exact in float.
// Nothing is deleted by coordinates: a replaced or erased landmark leaves a stale point that the identity filter
// (key, generation, coordinate bits) removes from every result; rebuild() replaces the tree by the live set.
#ifndef FAST_LIO_VISUAL_LANDMARK_INDEX_H
#define FAST_LIO_VISUAL_LANDMARK_INDEX_H

#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Core>

struct LmKey
{
  int x, y, z;
};

struct LmHit
{
  LmKey key;
  uint32_t gen;
  float x, y, z;
};

class LandmarkIndex
{
public:
  LandmarkIndex();
  ~LandmarkIndex();
  LandmarkIndex(const LandmarkIndex &) = delete;
  LandmarkIndex &operator=(const LandmarkIndex &) = delete;

  // queue a tree point for (key, generation) at p (stored as float); flush() inserts the queue
  void add(const LmKey &k, const Eigen::Vector3d &p, uint32_t gen);
  void flush();
  // replace the whole tree by these points (the live landmarks)
  void rebuild(const std::vector<LmHit> &live);
  // every point whose position lies in the world box of keys lo..hi (widened by kMargin) is returned
  void box(const LmKey &lo, const LmKey &hi, double voxel, std::vector<LmHit> &out);
  // every point in the tree
  void all(std::vector<LmHit> &out);
  long size();
  long internalRebuilds() const;
  long fullRebuilds() const { return full_rebuilds_; }

  static constexpr double kMargin = 1e-3;  // [m], far above the float rounding of the coordinates

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  long full_rebuilds_ = 0;
};

#endif  // FAST_LIO_VISUAL_LANDMARK_INDEX_H
