#include "visual/cached_extractor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

#include <ros/console.h>

#include "visual/visual_manager.h"

bool readFeatureCache(const std::string &path, bool &binary, int &dim, std::vector<CachedFrame> &frames)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[8];
  int32_t bin = 0, d = 0, n_frames = 0;
  in.read(magic, 8);
  in.read(reinterpret_cast<char *>(&bin), 4);
  in.read(reinterpret_cast<char *>(&d), 4);
  in.read(reinterpret_cast<char *>(&n_frames), 4);
  if (!in || std::strncmp(magic, "LPCSFC1", 7) != 0) return false;
  binary = bin != 0;
  dim = d;
  frames.assign(n_frames, CachedFrame());
  for (auto &f : frames)
  {
    int32_t n = 0;
    in.read(reinterpret_cast<char *>(&f.stamp), 8);
    in.read(reinterpret_cast<char *>(&n), 4);
    std::vector<float> xy(2 * n), score(n);
    in.read(reinterpret_cast<char *>(xy.data()), 8 * n);
    in.read(reinterpret_cast<char *>(score.data()), 4 * n);
    f.descs = binary ? cv::Mat(n, d, CV_8U) : cv::Mat(n, d, CV_32F);
    if (n > 0) in.read(reinterpret_cast<char *>(f.descs.data), (long)n * d * (binary ? 1 : 4));
    f.kps.resize(n);
    for (int i = 0; i < n; i++) f.kps[i] = cv::KeyPoint(xy[2 * i], xy[2 * i + 1], 31.f, -1.f, score[i]);
    if (!in) return false;
  }
  return true;
}

bool writeFeatureCache(const std::string &path, bool binary, int dim, const std::vector<CachedFrame> &frames)
{
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  const char magic[8] = "LPCSFC1";
  int32_t bin = binary ? 1 : 0, d = dim, n_frames = (int32_t)frames.size();
  out.write(magic, 8);
  out.write(reinterpret_cast<const char *>(&bin), 4);
  out.write(reinterpret_cast<const char *>(&d), 4);
  out.write(reinterpret_cast<const char *>(&n_frames), 4);
  for (const auto &f : frames)
  {
    int32_t n = (int32_t)f.kps.size();
    out.write(reinterpret_cast<const char *>(&f.stamp), 8);
    out.write(reinterpret_cast<const char *>(&n), 4);
    for (const auto &k : f.kps) { out.write(reinterpret_cast<const char *>(&k.pt.x), 4); out.write(reinterpret_cast<const char *>(&k.pt.y), 4); }
    for (const auto &k : f.kps) out.write(reinterpret_cast<const char *>(&k.response), 4);
    if (n > 0) out.write(reinterpret_cast<const char *>(f.descs.data), (long)n * dim * (binary ? 1 : 4));
  }
  return (bool)out;
}

CachedExtractor::CachedExtractor(const VisualParams &prm)
    : path_(prm.cache_path), min_score_(prm.cache_min_score), normalize_(prm.cache_normalize_scores)
{
  ok_ = readFeatureCache(path_, binary_, dim_, frames_);
  std::sort(frames_.begin(), frames_.end(), [](const CachedFrame &a, const CachedFrame &b) { return a.stamp < b.stamp; });
  if (ok_)
    ROS_INFO("[visual] cached extractor: %zu frames from %s (%s, dim %d)", frames_.size(), path_.c_str(),
             binary_ ? "binary" : "float", dim_);
  else
    ROS_ERROR("[visual] cached extractor: cannot read %s", path_.c_str());
}

CachedExtractor::~CachedExtractor()
{
  std::fprintf(stderr, "CACHED_EXTRACTOR_SUMMARY hits=%ld misses=%ld path=%s\n", hits_, misses_, path_.c_str());
}

void CachedExtractor::extract(const cv::Mat &, std::vector<cv::KeyPoint> &kps, cv::Mat &descs)
{
  kps.clear();
  descs.release();
  auto it = std::lower_bound(frames_.begin(), frames_.end(), stamp_,
                             [](const CachedFrame &f, double s) { return f.stamp < s; });
  const CachedFrame *best = nullptr;
  double best_dt = 1e-3;
  for (auto c : {it, it == frames_.begin() ? it : it - 1})
    if (c != frames_.end() && std::fabs(c->stamp - stamp_) <= best_dt) { best_dt = std::fabs(c->stamp - stamp_); best = &*c; }
  if (!best)
  {
    misses_++;
    ROS_WARN_THROTTLE(5.0, "[visual] cached extractor: no cache entry within 1 ms of image stamp %.6f (misses %ld)", stamp_, misses_);
    return;
  }
  hits_++;
  if (min_score_ > 0.0)
  {
    // Stage 5: strict filter; a frame without keypoints above the threshold stays empty.
    for (int i = 0; i < (int)best->kps.size(); i++)
      if (best->kps[i].response >= min_score_)
      {
        kps.push_back(best->kps[i]);
        descs.push_back(best->descs.row(i));
      }
  }
  else
  {
    kps = best->kps;
    descs = best->descs.clone();
  }
  if (normalize_)
  {
    // Same normalization as the live ORB path (orb_extractor.cpp).
    float max_resp = 1e-6f;
    for (const auto &k : kps) max_resp = std::max(max_resp, k.response);
    for (auto &k : kps) k.response = std::min(1.f, k.response / max_resp);
  }
  else
  {
    for (auto &k : kps) k.response = std::min(1.f, std::max(0.f, k.response));
  }
}

std::unique_ptr<BaseExtractor> makeCachedExtractor(const VisualParams &prm)
{
  return std::unique_ptr<BaseExtractor>(new CachedExtractor(prm));
}
