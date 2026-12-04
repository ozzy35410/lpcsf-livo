# LPCSF-LIVO

LiDAR-inertial odometry with learned camera features, built on [FAST-LIO2](https://github.com/hku-mars/FAST_LIO).

FAST-LIO2 registers each LiDAR scan to a map of planes. Where the geometry is weak, for example in a long corridor,
the scan does not fix every direction and the estimate can drift. This repository adds a camera channel to the
same filter. Keypoints from a learned extractor (ALIKED) take their depth from the LiDAR points and become 3D
landmarks. Later images match these landmarks, and their reprojection errors enter the same iterated Kalman
update as the LiDAR residuals.

<p align="center"><img src="doc/system.png" width="85%"></p>

The system was developed and tested on the [HILTI SLAM Challenge 2022](https://hilti-challenge.com/dataset-2022.html)
recordings (Hesai PandarXT-32, Alphasense camera and IMU).

## What is added to FAST-LIO2

**Camera channel** (`src/visual/`)
- A keypoint takes the depth of a projected LiDAR point of the current scan that lies within 3 px. At a depth
  edge the nearer point wins. The 3D landmark lies on the keypoint's ray.
- One landmark per 0.2 m voxel. Landmarks near the predicted position are found with an ikd-Tree and
  matched by descriptor (distance gate, ratio test 0.8, one-to-one).
- The residual is the reprojection error in pixels, with an equidistant (fisheye) camera model.
- Keypoints without depth are not used.

**Final settings (TRS)**, set as switches in `launch/mapping_hilti2022.launch`
- **T**: the image is paired with the scan by time stamp, and the camera pose is taken at the image time.
- **R**: reprojection residual in the image.
- **S**: landmarks made while the LiDAR is weak get a larger position uncertainty. A scan counts as weak when its
  smallest LiDAR position information is below 0.3 of the median over the last 120 s.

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

All runs were made by me on the same computer. Each system was started five times, with the start shifted by
0, 0.1, ..., 0.4 s. The tables show the median.

| Error (m) | Ours (TRS) | Ours (U6) | FAST-LIVO2, full | Ours, camera off | FAST-LIVO2, camera off |
|---|---|---|---|---|---|
| exp09, survey | 0.83 | 7.6 (3 of 5 diverged) | **0.22** | lost in 5 of 5 | **0.22** |
| exp03, survey | **0.33** | 0.37 | 0.73 | 0.35 | 0.69 |
| exp11, survey | 0.016 (2 of 5 runs above 0.1) | **0.010** | 0.045 | 0.242 | 0.072 |
| exp18, APE | **0.106** | 0.136 | **0.106** | 0.151 | 0.091 |
| exp16, APE | 1.12 (0.53 to 2.30) | 0.66 | 0.67 (2 of 5 stopped) | 0.85 | 0.13 |
| error within 1 s, exp18 / exp16 | 0.055 / 0.124 | 0.065 / 0.067 | **0.021** / 0.061 | 0.070 / 0.094 | 0.027 / 0.033 |

- **Survey**: RMSE of the device tip at the surveyed points (millimetre ground truth), after one rigid alignment.
- **APE**: RMSE of the position after an SE(3) alignment to the dense ground truth. exp18 is evaluated from 9 s on,
  because its ground truth is tilted before.
- **Camera off** is FAST-LIO2 with my settings (blind radius 0.6 m, map voxel 0.2 m). With its standard settings,
  unmodified FAST-LIO2 fails on 5 of the 8 recordings I used.
- FAST-LIVO2 ran with its own HILTI configuration.
- Ours with the camera off: five starts on exp09 and exp18, repeats of the first start elsewhere.
- **Diverged** means an error above 5 m.
- exp16 is a held-out result for U6, but not for TRS: I had already looked at it when I designed TRS.
- Neither version is better everywhere. TRS is steadier on exp09, U6 on exp11 and exp16.

**Where the camera helps.** On exp09 the camera-off filter is lost in all five starts, U6 diverges in three and
TRS in none. In a
constructed test on exp07, I kept only the LiDAR points on surfaces facing across the corridor, so the scans no
longer fix the motion along it. The survey error was then 1.22 m with the camera off, 0.17 m with ORB and 0.14 m
with ALIKED.

**Where it does not help.** In narrow passages most LiDAR points are closer than 0.6 m. The filter drops them, so
keypoints get no depth and the camera adds nothing (exp16 at 137 to 147 s, exp09 at 120 to 129 s). On the stairs
of exp18 the camera reduces the height error on the first flight (about 0.3 m to 0.1 m) but not on the second.
My explanation is that the landmarks take their depth from scans whose height is already wrong; I did not test it.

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

**4. Evaluate**, for example with [evo](https://github.com/MichaelGrupp/evo) against the dense ground truth:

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
