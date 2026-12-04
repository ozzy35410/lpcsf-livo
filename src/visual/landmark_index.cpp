// U3 (stage note 002): see visual/landmark_index.h.
#include "visual/landmark_index.h"

#include <cstdlib>
#include <stdexcept>

#include "visual/lm_ikd/ikd_Tree_lm.h"

namespace
{
typedef pcl::PointXYZINormal LmPoint;
typedef std::vector<LmPoint, Eigen::aligned_allocator<LmPoint>> LmPointVector;

const int kExactInt = 16777216;  // 2^24: integers below this are exact in float

LmPoint toPoint(const LmKey &k, float x, float y, float z, uint32_t gen)
{
  if (std::abs(k.x) >= kExactInt || std::abs(k.y) >= kExactInt || std::abs(k.z) >= kExactInt ||
      gen >= (uint32_t)kExactInt)
    throw std::runtime_error("LandmarkIndex: key or generation is not exact in float");
  LmPoint q;
  q.x = x;
  q.y = y;
  q.z = z;
  q.intensity = 0.0f;
  q.normal_x = (float)k.x;
  q.normal_y = (float)k.y;
  q.normal_z = (float)k.z;
  q.curvature = (float)gen;
  return q;
}

LmHit toHit(const LmPoint &q)
{
  return {{(int)q.normal_x, (int)q.normal_y, (int)q.normal_z}, (uint32_t)q.curvature, q.x, q.y, q.z};
}
}  // namespace

struct LandmarkIndex::Impl
{
  lm_ikd::KD_TREE<LmPoint> tree;
  LmPointVector pending;
  LmPointVector scratch;
};

LandmarkIndex::LandmarkIndex() : impl_(new Impl) {}
LandmarkIndex::~LandmarkIndex() = default;

void LandmarkIndex::add(const LmKey &k, const Eigen::Vector3d &p, uint32_t gen)
{
  impl_->pending.push_back(toPoint(k, (float)p.x(), (float)p.y(), (float)p.z(), gen));
}

void LandmarkIndex::flush()
{
  if (impl_->pending.empty()) return;
  if (impl_->tree.Root_Node == nullptr)
    impl_->tree.Build(impl_->pending);
  else
    impl_->tree.Add_Points(impl_->pending, false);
  impl_->pending.clear();
}

void LandmarkIndex::rebuild(const std::vector<LmHit> &live)
{
  LmPointVector pts;
  pts.reserve(live.size());
  for (const LmHit &h : live) pts.push_back(toPoint(h.key, h.x, h.y, h.z, h.gen));
  impl_->pending.clear();
  impl_->tree.Build(pts);  // deletes the old tree first; an empty set leaves an empty tree
  full_rebuilds_++;
}

void LandmarkIndex::box(const LmKey &lo, const LmKey &hi, double voxel, std::vector<LmHit> &out)
{
  lm_ikd::BoxPointType b;
  const int l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
  for (int a = 0; a < 3; a++)
  {
    b.vertex_min[a] = (float)(l[a] * voxel - kMargin);
    b.vertex_max[a] = (float)((h[a] + 1) * voxel + kMargin);
  }
  out.clear();
  impl_->tree.Box_Search(b, impl_->scratch);
  for (const LmPoint &q : impl_->scratch) out.push_back(toHit(q));
}

void LandmarkIndex::all(std::vector<LmHit> &out)
{
  out.clear();
  impl_->scratch.clear();
  impl_->tree.flatten(impl_->tree.Root_Node, impl_->scratch, lm_ikd::NOT_RECORD);
  for (const LmPoint &q : impl_->scratch) out.push_back(toHit(q));
}

long LandmarkIndex::size() { return impl_->tree.validnum(); }

long LandmarkIndex::internalRebuilds() const { return impl_->tree.lm_internal_rebuilds; }
