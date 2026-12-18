# Feature extractor comparison (PRO1)

I compared four feature extractors on 4,608 images and 4,586 image pairs from seven HILTI 2022 recordings.
I measured which keypoints receive LiDAR depth and how accurately they match across images.

[Read the PRO1 report (PDF)](https://oguzhanoguz.vercel.app/dd2414/feature-extractors.pdf) ·
[View the filter results](../README.md#results-on-hilti-2022)

| Extractor | Implementation | Descriptor | Runs on |
|---|---|---|---|
| ORB | OpenCV, the filter's settings (FAST threshold 10, 8 levels, scale 1.2) | 256 bits | CPU |
| SuperPoint | LightGlue, official Magic Leap weights | 256 floats | GPU |
| ALIKED-n16 | LightGlue, official weights | 128 floats | GPU |
| RDD v3 | [official repository](https://github.com/xtcpete/rdd), branch v3 | 256 floats | GPU |

All four keep at most 600 keypoints per image, the budget of the filter.

## Method

- **Images.** An anchor scan every 10 scans, and the scans 1, 5 and 10 later (0.1, 0.5 and 1 s). For each scan,
  the camera image nearest the scan end, as the filter picks it.
- **Depth.** The LiDAR points of the scan are deskewed with the reference poses (20 time bins) and projected into
  the image with the fisheye model. A keypoint has depth when a projected point lies within 3 px.
- **Matching.** Mutual nearest neighbour with ratio test 0.8.
- **Correct match.** The LiDAR point of the first keypoint is moved by the reference relative pose and projected
  into the second image. The match is correct when it lands within 4 px of the matched keypoint.
- **Thresholds.** Features are extracted with score threshold 0. `--thr` then drops keypoints below a threshold
  (0.0005 for SuperPoint and 0.2 for ALIKED are their defaults). This gives the same keypoints as detecting with
  the threshold.

The reference is the dense ground truth on exp16 and exp18 and a LiDAR-only estimate on the
other five recordings. Match labels therefore depend on reference quality. The 4 px tolerance
is an offline evaluation rule. The online filter uses a separate uncertainty-dependent pixel gate.

## Run

```bash
# ROS Python: images, projected LiDAR points and reference poses
python3 extract_frames.py exp18.bag exp18_corridor_lower_gallery_2_imu.txt data/exp18 --from-s 9

# Python with PyTorch and LightGlue (and RDD_DIR for RDD)
python3 bench.py features data/exp18 aliked
python3 bench.py pairs data/exp18 aliked
python3 bench.py pairs data/exp18 aliked --thr 0.2
```

`exp18.bag` is a recording converted by `../scripts/hilti_canonical_bag.py`. I start the evaluation at 9 s
because the reference jumps near 8 s. `bench.py pairs` prints, for each time gap, the median number of matches,
of matches with depth and of correct matches, and the precision. The per-pair rows are written next to the frames.

**RDD.** Clone the repository (branch v3), put `RDD-v3.pth` in its `weights/` folder and set `RDD_DIR` to the
clone. Without a CUDA compiler RDD's deformable attention runs in PyTorch and does not fit a 6 GB GPU at 720 x 540.
`extractors.py` then sums the feature levels one at a time instead (same arithmetic, see `check_rdd_patch`).

## Main findings

| Extractor | Median per image | What mattered for the filter |
|:--|--:|:--|
| ORB | 4 ms | Many corridor matches, but roughly half of the correct matches counted a location twice across pyramid levels. |
| SuperPoint | 21 ms | Most correct matches at large image motion, with a lower fraction of correct matches overall. |
| ALIKED | 27 ms | Precise keypoint locations and the most correct matches at small image motion before score filtering. |
| RDD | 282 ms | Precise locations, but inference took nearly three 100 ms scan periods. |

ORB ran on the CPU and the learned extractors on an RTX 3060 laptop GPU. These are extractor
timings at 720 × 540. The filter experiments used cached ALIKED outputs.

I chose ALIKED because most consecutive scans have small image motion. Its 0.2 score threshold
suppressed spurious matches in black frames, but it also removed useful points in low contrast.
Even a correct match can contribute little if the point barely moves in the direction the LiDAR
measures poorly. The offline comparison guided the choice of extractor. The full filter tests
measure the resulting trajectory error.
