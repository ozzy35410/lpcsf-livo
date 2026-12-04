// FAST-LIO-VF: ORB extractor (CPU baseline / fallback).
//
// With all orb_* options at their defaults this reproduces the original
// inline pipeline bit-for-bit: cv::ORB::create(max_features, 1.2, 8, 19, 0,
// 2, HARRIS_SCORE, 31, 10) on the raw gray image, responses normalized by
// the per-frame maximum. The optional stages (CLAHE, grid-bucketed retention,
// adaptive threshold retry) are individually config-gated and OFF by default.
#ifndef FAST_LIO_VISUAL_ORB_EXTRACTOR_H
#define FAST_LIO_VISUAL_ORB_EXTRACTOR_H

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include "visual/base_extractor.h"

class OrbExtractor : public BaseExtractor
{
public:
  explicit OrbExtractor(const VisualParams &prm);

  void extract(const cv::Mat &gray,
               std::vector<cv::KeyPoint> &kps, cv::Mat &descs) override;

  int normType() const override { return cv::NORM_HAMMING; }
  double defaultDescGate() const override { return 64.0; }
  const char *name() const override { return "orb"; }
  bool ready() const override { return true; }

private:
  cv::Ptr<cv::ORB>   orb_;
  cv::Ptr<cv::ORB>   orb_low_;    // adaptive retry variant (halved FAST threshold)
  cv::Ptr<cv::CLAHE> clahe_;      // non-null only when orb_clahe
  cv::Mat            clahe_buf_;

  int  max_features_ = 600;
  int  grid_cols_ = 0, grid_rows_ = 0;  // >0 on both => bucketed retention
  bool grid_soft_ = false;              // top up budget from strongest leftovers
  bool adaptive_ = false;
  bool deterministic_ = false;          // canonical ordering + tie-broken retention
};

#endif
