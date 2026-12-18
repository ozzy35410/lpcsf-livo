# LPCSF-LIVO

**When does a camera help LiDAR–inertial odometry?** I added learned visual features to
[FAST-LIO2](https://github.com/hku-mars/FAST_LIO) and studied how they affect motion estimates on eight
[Hilti–Oxford 2022 recordings](https://hilti-challenge.com/dataset-2022.html).

KTH DD2414 · July–December 2026 · Oguzhan Oguz

Supervisor: Yixi Cai · Examiner: Patric Jensfelt

[Project and video replays](https://oguzhanoguz.vercel.app/projects/lpcsf-livo#replays) ·
[Final presentation (PDF)](https://oguzhanoguz.vercel.app/dd2414/final-presentation.pdf) ·
[Feature comparison (PDF)](https://oguzhanoguz.vercel.app/dd2414/feature-extractors.pdf) ·
[Per-run results (CSV)](doc/runs.csv)

On the first flight of stairs in exp18, adding the camera reduced the median one-second vertical
motion error from 8.2 to 3.1 cm. On the second flight, it changed from 8.9 to 9.1 cm. The
[results below](#results-on-hilti-2022) show where the same design helped, where it had little effect
and where it made the estimate worse.

## What is added to FAST-LIO2

![The IMU predicts the pose. LiDAR point-to-plane distances and camera reprojection errors enter one iterated Kalman update. Each map is updated separately.](doc/system.png)

The IMU predicts the pose. FAST-LIO2 matches LiDAR scan points to local planes. I added a separate
3D landmark map and a camera measurement to the same iterated Kalman filter. In the diagram, **zL**
contains point-to-plane distances and **zC** contains horizontal and vertical pixel errors. The two
Jacobians describe how these measurements change with the state.

**Camera channel** ([implementation](src/visual/visual_manager.cpp) · [settings](config/hilti2022.yaml))

1. Select the image closest to the scan end. Read up to 600 ALIKED keypoints from the offline cache
   and apply the 0.2 score threshold.
2. Assign depth from a LiDAR return projected within 3 px. Place the 3D point on the keypoint ray.
   The visual map keeps one landmark per 0.2 m cell.
3. Search the visual ikd-Tree within 1 m of the predicted point. Check descriptor distance (at most
   0.91), the nearest-neighbour ratio (at most 0.8 when a second candidate exists) and 3D distance
   (at most 0.5 m). Multiple observations can match the same landmark in the normal update.
4. In TRS, project the stored landmark into the fisheye image. Accept reprojection errors up to the
   larger of 8 px and three estimated pixel standard deviations. Each accepted match contributes
   two rows to the filter update.

At 29.1 s in exp18, 107 of 568 keypoints received depth. The filter accepted 37 matches, adding
74 camera rows to 411 LiDAR rows. [See the annotated frame](https://oguzhanoguz.vercel.app/dd2414/matches.jpg).

**Final settings (TRS)**, set as switches in `launch/mapping_hilti2022.launch`
- **T**: the image is paired with the scan by time stamp, and the camera pose is taken at the image time.
- **R**: reprojection residual in the image.
- **S**: after at least 50 valid historical samples, the filter flags a scan if its smallest position
  information eigenvalue falls below 30% of the preceding 120 s median. Landmarks stored then get
  higher uncertainty. This reduces their weight and can widen their pixel gate.

**The earlier version (U6)** is the camera channel with only the ikd-Tree search and the pairing by time stamp,
without T, R, S and T2. I fixed it before I opened exp14 and exp16. Run it with `system:=u6`.

**LiDAR outages (T2)**. These switches only act when a scan is missing or nearly empty.
- The update then uses the camera alone.
- A matched landmark takes the new descriptor, so it can still be found while the view changes.
- New keypoints take their depth from the LiDAR map instead of the scan: the keypoint's ray is intersected with a
  plane fitted to the map points around it.

The ALIKED features are computed offline and read by the filter from a cache file, keyed by image time stamp.
ALIKED itself does not run inside the filter. ORB still runs inside the filter (`visual/extractor: "orb"`), but
the final system and the results below use ALIKED.

## Results on HILTI 2022

The table covers the original sensor recordings. All four columns are local replays. **K3** is my
tuned FAST-LIO2 baseline with the camera off. **U6** adds 3D point residuals at scan time.
**TRS** uses pixel residuals at image time with adaptive landmark uncertainty. **FAST-LIVO2** is
the full system with its own HILTI settings. Compare K3 with TRS to assess the camera in my filter.

Median RMSE in metres, lower is better. A single start gives one measurement.

| Recording | Metric | Starts | K3 | U6 | TRS | FAST-LIVO2 |
|:--|:--|--:|--:|--:|--:|--:|
| exp09 | Survey | 5 | >5 | 7.591 | 0.826 | 0.217 |
| exp18 | APE | 5 | 0.151 | 0.136 | 0.106 | 0.106 |
| exp03 | Survey | 5 | 0.354* | 0.368 | 0.328 | 0.728 |
| exp11 | Survey | 5 | 0.242* | 0.010 | 0.016 | 0.045 |
| exp16 | APE | 5 | 0.780 | 0.662 | 1.120 | 0.672† |
| exp01 | Survey | 1 | 0.0139 | 0.0146 | 0.0134 | 0.0094 |
| exp07 | Survey | 1 | 0.0420 | 0.0383 | 0.0405 | 0.0543 |
| exp14 | APE | 1 | 0.0662 | 0.0724 | 0.0663 | 0.0386 |

- **Survey** measures device-tip error at surveyed control points after one rigid alignment.
  **APE** measures IMU position error against the dense reference after an SE(3) alignment.
  I scored exp18 from 9 s onward because the reference jumps near 8 s.
- **Starts** are replay offsets of 0, 0.1, 0.2, 0.3 and 0.4 s. K3 and TRS share these five
  offsets on exp09, exp18 and exp16. Rows with one start use 0 s.
- **\*** K3 repeated the 0 s start twice on exp03 and five times on exp11. The other systems used
  all five offsets. Two TRS runs on exp11 exceeded 0.10 m despite the low median.
- **†** Two FAST-LIVO2 runs stopped early on exp16. Ranking these last gives 0.672 m across five
  attempts. The three completed runs alone give a median of 0.472 m. On exp01 I repeated a
  memory-limited FAST-LIVO2 run with a higher limit and scored the completed replay at all 13 points.
- [runs.csv](doc/runs.csv) contains the 109 attempts used for this table. Group by recording and
  system. Keep separate repeats at the same offset. Rank stopped attempts after all completed ones
  and leave their errors blank. The CSV retains full-scale errors above 5 m.
- I inspected exp16 while developing TRS. Its results describe sensitivity on a known recording.

### What the five starts reveal

- **exp09.** Four K3 runs exceeded 5 m and one stopped early. TRS completed all five at 0.696–1.272 m.
  During the close approach to a wall, the camera contributed no updates from 120 to 130 s in any
  start. The improvement applies to the whole recording.
- **exp18.** TRS reduced position error in all five pairs. Median one-second translation error
  fell from 0.070 to 0.055 m, while rotation error rose from 0.934° to 1.075°. On the second flight
  of stairs, removing S reduced vertical error from 9.1 to 5.4 cm. The gate and weight changed together.
- **exp16.** TRS improved three paired runs but had a higher median. Across the same 6.6 s without
  visual updates, TRS drift ranged from 0.13 to 5.44 m. K3 drift ranged from 0.12 to 6.06 m.
  Earlier state and map differences may affect later associations. I have yet to isolate the cause.

### Additional comparisons

Median translation error over approximately one second (RPE, metres). The last column is a
separate replay of FAST-LIVO2 with images disabled.

| Recording | K3 | U6 | TRS | FAST-LIVO2 | FAST-LIVO2 LiDAR + IMU |
|:--|--:|--:|--:|--:|--:|
| exp18 | 0.070 | 0.065 | 0.055 | 0.021 | 0.027 |
| exp16 | 0.085 | 0.067 | 0.124 | 0.061† | 0.033 |

The same two stops on exp16 apply here. In FAST-LIVO2, image timestamps also change how scans
are split. See [slide 39](https://oguzhanoguz.vercel.app/dd2414/final-presentation.pdf#page=39)
for the timing-only control.

### Separate experiments with modified sensor inputs

**Corridor.** In a separate test on exp07, I kept only the LiDAR points on surfaces facing across the corridor, so the scans no
longer fix the motion along it. The survey error was then 1.22 m with the camera off, 0.17 m with ORB and 0.14 m
with ALIKED.

**Outages.** I removed the LiDAR for 5 to 20 s at 9 places in exp01, exp07 and exp18. With T2 the filter recovered
in 6 of 9 cases, with the IMU alone in 3 of 9, and FAST-LIVO2 in 0 of the 6 windows it could run. These outages
were made by me and are not part of the dataset. A 10 s outage on exp01 still leaves about 2 degrees of yaw drift.
Runs with an outage do not repeat exactly. I ran the same 10 s outage on exp18 three times. Each run was 0.43 to
0.45 m from the run without outage when the LiDAR came back, and 0.01 m ten seconds later. Later in the recording
the three runs differed by up to 0.57 m. Without an outage, the exp18 run from this repository gives exactly the same
trajectory as my original run.

## Requirements

Tested on Ubuntu 20.04 with:
- ROS Noetic, PCL 1.10, Eigen 3.3.7, OpenCV 4.2 (the ROS default), `python3-dev` (for matplotlib-cpp)
- [livox_ros_driver](https://github.com/Livox-SDK/livox_ros_driver), only for its message types, as in FAST-LIO2
- For the feature cache: Python 3 with PyTorch and [LightGlue](https://github.com/cvg/LightGlue), and a GPU.
  I used PyTorch 2.4.1 with CUDA 12.1 on an RTX 3060 laptop GPU (6 GB).

## Build

```bash
cd ~/catkin_ws/src
git clone https://github.com/ozzy35410/lpcsf-livo.git
cd .. && catkin_make
source devel/setup.bash
```

The ROS package is called `fast_lio`, as in FAST-LIO2. Do not build it in the same workspace as FAST-LIO2.

## Run on HILTI 2022

**1. Download and convert a recording.** The official bags are on the
[HILTI 2022 page](https://hilti-challenge.com/dataset-2022.html). The script renames the topics and writes each
message with its header stamp as record time, so `rosbag play` publishes the three sensors in stamp order.

```bash
python3 scripts/hilti_canonical_bag.py exp18_corridor_lower_gallery_2.bag exp18.bag
```

**2. Make the ALIKED feature cache.** `export_images.py` needs the ROS Python, `make_aliked_cache.py` needs
PyTorch and LightGlue.

```bash
python3 scripts/export_images.py exp18.bag exp18_frames            # images the filter can pick
python3 scripts/make_aliked_cache.py exp18_frames/list.txt exp18_aliked.bin
```

For exp18 this takes about 2 minutes on the GPU, and the cache is about 1.4 GB.

**3. Run the filter and record the odometry.**

```bash
roslaunch fast_lio mapping_hilti2022.launch cache:=$PWD/exp18_aliked.bin
rosbag record -O odom.bag /Odometry          # second terminal
rosbag play exp18.bag                        # third terminal
python3 scripts/odom_to_tum.py odom.bag exp18_trs.tum
```

Add `system:=u6` to run the earlier version. The filter loads the whole cache into memory at the start. Allow
the cache size plus a few GB.

**4. Check the trajectory** with [evo](https://github.com/MichaelGrupp/evo) against the dense reference.
The example uses the full overlap. For comparison with the exp18 table, restrict both trajectories
to the interval starting 9 s after the recording began before alignment. The example alone does
not reproduce the five-start evaluation.

```bash
evo_ape tum exp18_corridor_lower_gallery_2_imu.txt exp18_trs.tum -a
```

### Simulate a LiDAR outage

Start the relay before `rosbag play` and point the filter at its topic. Inside the window, each scan keeps only
the points that fix its end time, so the filter has nothing to register but its timing is unchanged.

```bash
python3 scripts/lidar_outage_relay.py --start 1649856267.623466 --duration 10
roslaunch fast_lio mapping_hilti2022.launch cache:=$PWD/exp18_aliked.bin lid_topic:=/lidar/points_outage
```

`--start` is an absolute header stamp in seconds (here 40 s after the start of exp18). Run the relay with the ROS
Python, in the same ROS session as the filter.

## Feature extractor comparison

`pro1/` holds the offline comparison of ORB, SuperPoint, ALIKED and RDD on HILTI images: which keypoints get
LiDAR depth, and how many of their matches 0.1, 0.5 and 1 s later are correct. See [pro1/README.md](pro1/README.md).

<p align="center"><img src="doc/extractors_corridor.jpg" width="85%"></p>
<p align="center"><sub>exp07, corridor. Filled: keypoints with LiDAR depth. Open: without depth. Pink: projected LiDAR points.</sub></p>

## Code map

| Path | Content |
|---|---|
| `src/laserMapping.cpp` | FAST-LIO2 main loop, with the camera rows added to the update, the S guard and the outage path |
| `src/visual/visual_manager.cpp` | image pairing, depth association, landmarks, matching, camera residuals |
| `src/visual/cached_extractor.cpp` | reads the feature cache |
| `src/visual/orb_extractor.cpp` | ORB inside the filter |
| `include/visual/s1_camera.h` | fisheye projection, reprojection residual and its Jacobian |
| `src/visual/lm_ikd/` | ikd-Tree for landmark search |
| `config/hilti2022.yaml`, `launch/mapping_hilti2022.launch` | settings of the final system |
| `scripts/` | bag conversion, feature cache, outage relay, trajectory export |
| `pro1/` | offline feature extractor comparison |

The `LPCSF_*` environment variables in the launch file are the switches of the final system. The code has more
switches from experiments that did not make it into the final system. They are all off by default.

## Acknowledgements

- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO), [ikd-Tree](https://github.com/hku-mars/ikd-Tree) and
  [IKFoM](https://github.com/hku-mars/IKFoM) by the HKU MARS Lab. This repository is a modified copy of FAST-LIO2.
- [ALIKED](https://github.com/Shiaoming/ALIKED) and [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork),
  used through [LightGlue](https://github.com/cvg/LightGlue). [RDD](https://github.com/xtcpete/rdd) for the comparison.
- The [HILTI SLAM Challenge 2022](https://hilti-challenge.com/dataset-2022.html) dataset
  (CC BY-NC-SA 3.0; the data is not included here).
- [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2), the system I compare with.

## License

GPL-2.0, as FAST-LIO2. See [LICENSE](LICENSE). The network weights are not included and keep the licences of their
authors.
