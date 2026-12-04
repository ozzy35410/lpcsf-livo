# Feature extractor comparison (PRO1)

Offline comparison of four feature extractors on HILTI 2022 images, measured for what the filter needs: keypoints
that get LiDAR depth, and matches to later images that are correct.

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

The reference is the dense ground truth where it exists (exp16, exp18), and a good LiDAR-only run elsewhere. So a
"correct" match is correct with respect to that trajectory.

## Run

```bash
# ROS Python: images, projected LiDAR points and reference poses
python3 extract_frames.py exp18.bag exp18_corridor_lower_gallery_2_imu.txt data/exp18 --from-s 9

# Python with PyTorch and LightGlue (and RDD_DIR for RDD)
python3 bench.py features data/exp18 aliked
python3 bench.py pairs data/exp18 aliked
python3 bench.py pairs data/exp18 aliked --thr 0.2
```

`exp18.bag` is a recording converted by `../scripts/hilti_canonical_bag.py`. exp18 starts at 9 s because its
ground truth is tilted in the first 8.5 s. `bench.py pairs` prints, for each time gap, the median number of matches,
of matches with depth and of correct matches, and the precision. The per-pair rows are written next to the frames.

**RDD.** Clone the repository (branch v3), put `RDD-v3.pth` in its `weights/` folder and set `RDD_DIR` to the
clone. Without a CUDA compiler RDD's deformable attention runs in PyTorch and does not fit a 6 GB GPU at 720 x 540.
`extractors.py` then sums the feature levels one at a time instead (same arithmetic, see `check_rdd_patch`).

## Main findings

On seven recordings (4608 images, 4586 image pairs):
- ALIKED with its threshold has the fewest wrong matches in dark images. It needs a GPU (27 ms per image).
- SuperPoint has the most correct matches 0.5 and 1 s apart on the hard recordings, but the lowest precision and the
  most wrong matches in the dark.
- ORB (4 ms, CPU) wins the corridor, but its keypoints lie close together and it loses matches fastest with time.
- RDD has good precision but takes 282 ms per image.

Times were measured on an RTX 3060 laptop GPU.
