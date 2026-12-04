// Stage 4: write an ORB feature cache with the estimator's own ORB code.
//   dump_orb_cache LIST_FILE OUT_FILE
// LIST_FILE: one line per image: "<stamp> <png path>" (stamp = camera time plus
// calibration offset). ORB settings are the estimator's defaults with the
// deterministic pipeline on, as in cr_exp01_r_d.yaml.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "visual/cached_extractor.h"
#include "visual/orb_extractor.h"
#include "visual/visual_manager.h"

int main(int argc, char **argv)
{
  if (argc != 3) { std::fprintf(stderr, "usage: dump_orb_cache LIST_FILE OUT_FILE\n"); return 2; }
  VisualParams prm;
  prm.deterministic_en = true;
  cv::setNumThreads(1);
  OrbExtractor orb(prm);
  std::ifstream list(argv[1]);
  std::vector<CachedFrame> frames;
  std::string line;
  while (std::getline(list, line))
  {
    std::istringstream ss(line);
    CachedFrame f;
    std::string path;
    if (!(ss >> f.stamp >> path)) continue;
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
    orb.extract(img, f.kps, f.descs);
    frames.push_back(f);
  }
  if (!writeFeatureCache(argv[2], true, 32, frames)) return 1;
  std::printf("wrote %zu frames to %s\n", frames.size(), argv[2]);
  return 0;
}
