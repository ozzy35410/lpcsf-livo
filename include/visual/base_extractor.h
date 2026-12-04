// FAST-LIO-VF: visual feature extractor interface.
//
// One implementation per front-end (ORB baseline; learned extractors join
// behind the same interface). The manager stores descriptors as type-agnostic
// cv::Mat rows, so binary (CV_8U) and float (CV_32F) descriptors both work;
// descriptor distances must be computed with this extractor's normType().
#ifndef FAST_LIO_VISUAL_BASE_EXTRACTOR_H
#define FAST_LIO_VISUAL_BASE_EXTRACTOR_H

#include <memory>
#include <vector>

#include <opencv2/core.hpp>

struct VisualParams;

class BaseExtractor
{
public:
  virtual ~BaseExtractor() = default;

  // Gray image in; keypoints plus one descriptor row per keypoint out.
  // Contract: KeyPoint::response is a confidence already normalized to [0,1].
  virtual void extract(const cv::Mat &gray,
                       std::vector<cv::KeyPoint> &kps, cv::Mat &descs) = 0;

  virtual int normType() const = 0;            // cv::NORM_HAMMING | cv::NORM_L2
  virtual double defaultDescGate() const = 0;  // distance gate if config gives none
  virtual const char *name() const = 0;
  virtual bool ready() const = 0;              // false => factory caller falls back
  // Stage 4: stamp of the image passed to the next extract() call (camera time
  // plus calibration offset). Live extractors ignore it.
  virtual void setImageStamp(double) {}
};

// Returns null when the requested extractor is not available in this build
// ("aliked" without VF_WITH_ONNX, "superpoint_stub", "rdd_stub", unknown
// names); the caller decides whether to fall back to ORB.
std::unique_ptr<BaseExtractor> makeExtractor(const VisualParams &prm);

#endif
