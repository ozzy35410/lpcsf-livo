#ifndef FAST_LIO_VISUAL_CACHED_EXTRACTOR_H
#define FAST_LIO_VISUAL_CACHED_EXTRACTOR_H

// Stage 4: replay keypoints and descriptors from a feature cache file.
//
// File layout (little endian):
//   char[8]  magic "LPCSFC1"
//   int32    binary (1 = 8-bit descriptors, Hamming; 0 = float32, L2)
//   int32    dim    (bytes per descriptor if binary, floats per descriptor otherwise)
//   int32    frames
//   per frame: float64 stamp, int32 n, float32 xy[2n], float32 score[n], descriptors[n*dim]
//
// Frames are matched by image stamp (camera time plus calibration offset, as
// buffered by VisualManager) within 1 ms. Responses are normalized as the live
// ORB path does: divided by the frame's largest response and capped at 1.

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "visual/base_extractor.h"

struct VisualParams;

struct CachedFrame
{
  double stamp = 0.0;
  std::vector<cv::KeyPoint> kps;
  cv::Mat descs;
};

bool readFeatureCache(const std::string &path, bool &binary, int &dim, std::vector<CachedFrame> &frames);
bool writeFeatureCache(const std::string &path, bool binary, int dim, const std::vector<CachedFrame> &frames);

class CachedExtractor : public BaseExtractor
{
public:
  explicit CachedExtractor(const VisualParams &prm);
  ~CachedExtractor() override;

  void extract(const cv::Mat &gray, std::vector<cv::KeyPoint> &kps, cv::Mat &descs) override;
  void setImageStamp(double stamp) override { stamp_ = stamp; }
  int normType() const override { return binary_ ? cv::NORM_HAMMING : cv::NORM_L2; }
  double defaultDescGate() const override { return binary_ ? 64.0 : 0.91; }
  const char *name() const override { return "cached"; }
  bool ready() const override { return ok_; }

private:
  std::vector<CachedFrame> frames_;
  bool binary_ = false, ok_ = false;
  int dim_ = 0;
  double stamp_ = -1.0;
  long hits_ = 0, misses_ = 0;
  std::string path_;
  double min_score_ = 0.0;     // Stage 5: strict filter on the raw cached score
  bool normalize_ = true;      // Stage 5: per-frame normalization as for ORB
};

std::unique_ptr<BaseExtractor> makeCachedExtractor(const VisualParams &prm);

#endif
