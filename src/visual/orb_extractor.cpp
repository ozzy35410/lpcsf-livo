#include "visual/orb_extractor.h"

#include <algorithm>
#include <cmath>

#include <ros/console.h>

#include "visual/visual_manager.h"
#include "visual/cached_extractor.h"

namespace
{
// Bucketed retention: keep the strongest keypoints per grid cell so the
// budget is spread over the image instead of clustering in the most textured
// region. Keeps keypoint/descriptor rows aligned. With `soft`, the remaining
// budget is topped up from the globally strongest discarded keypoints, so
// total kept = min(budget, detected) — spatial spread without starvation
// (the hard-quota variant measurably starved the channel, see
// ORB_IMPROVED_ABLATION.md).
void gridRetain(std::vector<cv::KeyPoint> &kps, cv::Mat &descs,
                int img_w, int img_h, int cols, int rows, int budget, bool soft,
                bool deterministic)
{
  if (kps.empty()) return;
  const int per_cell = std::max(1, budget / (cols * rows));
  const double cw = (double)img_w / cols, ch = (double)img_h / rows;

  std::vector<std::vector<int>> cells(cols * rows);
  for (size_t i = 0; i < kps.size(); i++)
  {
    int cx = std::min(cols - 1, (int)(kps[i].pt.x / cw));
    int cy = std::min(rows - 1, (int)(kps[i].pt.y / ch));
    cells[cy * cols + cx].push_back((int)i);
  }

  // Tie-broken comparator only in deterministic mode; the default comparator
  // is kept verbatim so default-mode retention stays bit-compatible.
  auto by_resp = [&](int a, int b) { return kps[a].response > kps[b].response; };
  auto by_resp_det = [&](int a, int b) {
    if (kps[a].response != kps[b].response) return kps[a].response > kps[b].response;
    return a < b;
  };

  std::vector<int> keep, leftovers;
  keep.reserve(budget);
  for (auto &cell : cells)
  {
    if ((int)cell.size() > per_cell)
    {
      if (deterministic)
        std::partial_sort(cell.begin(), cell.begin() + per_cell, cell.end(), by_resp_det);
      else
        std::partial_sort(cell.begin(), cell.begin() + per_cell, cell.end(), by_resp);
    }
    for (int k = 0; k < std::min(per_cell, (int)cell.size()); k++)
      keep.push_back(cell[k]);
    if (soft)
      for (int k = per_cell; k < (int)cell.size(); k++)
        leftovers.push_back(cell[k]);
  }
  if (soft && (int)keep.size() < budget && !leftovers.empty())
  {
    const int need = std::min(budget - (int)keep.size(), (int)leftovers.size());
    if (deterministic)
      std::partial_sort(leftovers.begin(), leftovers.begin() + need, leftovers.end(), by_resp_det);
    else
      std::partial_sort(leftovers.begin(), leftovers.begin() + need, leftovers.end(), by_resp);
    keep.insert(keep.end(), leftovers.begin(), leftovers.begin() + need);
  }

  std::vector<cv::KeyPoint> kps_out;
  kps_out.reserve(keep.size());
  cv::Mat descs_out((int)keep.size(), descs.cols, descs.type());
  for (size_t i = 0; i < keep.size(); i++)
  {
    kps_out.push_back(kps[keep[i]]);
    descs.row(keep[i]).copyTo(descs_out.row((int)i));
  }
  kps.swap(kps_out);
  descs = descs_out;
}

// Canonical total order on keypoints (response desc, then y, x, octave),
// applied with descriptor-row realignment. With OpenCV forced single-threaded
// the detected SET is already fixed; this fixes the ORDER, so every
// downstream index-order-dependent step (retention, matching, map insertion)
// becomes replay-stable.
void canonicalSort(std::vector<cv::KeyPoint> &kps, cv::Mat &descs)
{
  if (kps.empty()) return;
  std::vector<int> idx(kps.size());
  for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    const cv::KeyPoint &ka = kps[a], &kb = kps[b];
    if (ka.response != kb.response) return ka.response > kb.response;
    if (ka.pt.y != kb.pt.y) return ka.pt.y < kb.pt.y;
    if (ka.pt.x != kb.pt.x) return ka.pt.x < kb.pt.x;
    return ka.octave < kb.octave;
  });
  std::vector<cv::KeyPoint> kps_out(kps.size());
  cv::Mat descs_out(descs.rows, descs.cols, descs.type());
  for (size_t i = 0; i < idx.size(); i++)
  {
    kps_out[i] = kps[idx[i]];
    descs.row(idx[i]).copyTo(descs_out.row((int)i));
  }
  kps.swap(kps_out);
  descs = descs_out;
}
}  // namespace

OrbExtractor::OrbExtractor(const VisualParams &prm)
{
  max_features_ = prm.max_features;
  adaptive_ = prm.orb_adaptive;
  grid_soft_ = prm.orb_grid_soft;
  deterministic_ = prm.deterministic_en;
  const bool grid = (prm.orb_grid_cols > 0 && prm.orb_grid_rows > 0);
  if (grid) { grid_cols_ = prm.orb_grid_cols; grid_rows_ = prm.orb_grid_rows; }

  // Detection budget: explicit multiplier wins; the auto default (0) keeps
  // the original behavior — ~2x the budget with the grid on, 1x otherwise.
  const int detect_budget =
      prm.orb_detect_mult > 0.0
          ? std::max(max_features_, (int)std::lround(prm.orb_detect_mult * max_features_))
          : (grid ? 2 * max_features_ : max_features_);
  orb_ = cv::ORB::create(detect_budget, (float)prm.orb_scale_factor,
                         prm.orb_n_levels, 19, 0, 2, cv::ORB::HARRIS_SCORE, 31,
                         prm.orb_fast_threshold);
  if (adaptive_)
    orb_low_ = cv::ORB::create(detect_budget, (float)prm.orb_scale_factor,
                               prm.orb_n_levels, 19, 0, 2, cv::ORB::HARRIS_SCORE, 31,
                               std::max(1, prm.orb_fast_threshold / 2));
  if (prm.orb_clahe) clahe_ = cv::createCLAHE(3.0, cv::Size(8, 8));

  if (grid || adaptive_ || prm.orb_clahe || prm.orb_detect_mult > 0.0 ||
      prm.orb_fast_threshold != 10 || prm.orb_n_levels != 8 ||
      prm.orb_scale_factor != 1.2)
    ROS_INFO("[visual] ORB options: clahe=%d grid=%dx%d soft=%d detect=%d adaptive=%d "
             "fast_thr=%d levels=%d scale=%.2f",
             (int)prm.orb_clahe, grid_cols_, grid_rows_, (int)grid_soft_, detect_budget,
             (int)adaptive_, prm.orb_fast_threshold, prm.orb_n_levels,
             prm.orb_scale_factor);
}

void OrbExtractor::extract(const cv::Mat &gray,
                           std::vector<cv::KeyPoint> &kps, cv::Mat &descs)
{
  const cv::Mat *img = &gray;
  if (clahe_)
  {
    clahe_->apply(gray, clahe_buf_);
    img = &clahe_buf_;
  }

  orb_->detectAndCompute(*img, cv::noArray(), kps, descs);

  // Adaptive retry: a starved frame (dark / low texture) gets one second
  // pass with a halved FAST threshold; keep whichever found more.
  if (adaptive_ && (int)kps.size() < max_features_ / 4)
  {
    std::vector<cv::KeyPoint> kps2;
    cv::Mat descs2;
    orb_low_->detectAndCompute(*img, cv::noArray(), kps2, descs2);
    if (kps2.size() > kps.size())
    {
      kps.swap(kps2);
      descs = descs2;
    }
  }

  if (deterministic_ && !kps.empty()) canonicalSort(kps, descs);

  if (grid_cols_ > 0 && !kps.empty())
    gridRetain(kps, descs, img->cols, img->rows, grid_cols_, grid_rows_,
               max_features_, grid_soft_, deterministic_);

  // Interface contract: response = confidence in [0,1] (same arithmetic the
  // manager used inline before the refactor).
  float max_resp = 1e-6f;
  for (const auto &k : kps) max_resp = std::max(max_resp, k.response);
  for (auto &k : kps) k.response = std::min(1.f, k.response / max_resp);
}

std::unique_ptr<BaseExtractor> makeExtractor(const VisualParams &prm)
{
  if (prm.extractor == "orb")
    return std::unique_ptr<BaseExtractor>(new OrbExtractor(prm));
  if (prm.extractor == "cached")   // Stage 4: features replayed from a cache file
    return makeCachedExtractor(prm);
  // Recognized-but-unavailable names ("aliked" pending the ONNX round,
  // "superpoint_stub"/"rdd_stub" documented extension points) and unknown
  // names all return null; the caller handles the fallback policy.
  return nullptr;
}
