#!/usr/bin/env python3
"""Frames for the PRO1 feature-extractor comparison (ROS Python).

  extract_frames.py BAG REFERENCE_TUM OUT_DIR [--from-s 0] [--anchor-step 10] [--gaps 1,5,10] [--config ...]

BAG is a recording converted by scripts/hilti_canonical_bag.py. REFERENCE_TUM holds IMU poses (stamp x y z qx qy qz qw),
for example the HILTI dense ground truth (*_imu.txt) or a good LiDAR-only run. For anchor scans every ANCHOR_STEP scans
and the scans GAP later, it stores in OUT_DIR:
- the camera image nearest the scan end (after the camera time offset), as the filter selects it;
- the scan's LiDAR points that project into that image, deskewed to the scan end with the reference (20 time bins);
- the reference pose (IMU) at the scan end.
--from-s skips the first seconds of the recording (exp18: 9, its ground truth is tilted in the first 8.5 s).
"""
import argparse
import json
import pathlib

import cv2
import numpy as np
import rosbag
import yaml

TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def to_array(msg):
    dtype = np.dtype({"names": [f.name for f in msg.fields], "formats": [TYPES[f.datatype] for f in msg.fields],
                      "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
    return np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)


def calibration(path):
    cfg = yaml.safe_load(open(path))
    t_cam_imu = np.array(cfg["visual"]["T_cam_imu"], dtype=float).reshape(4, 4)
    r_imu_lidar = np.array(cfg["mapping"]["extrinsic_R"], dtype=float).reshape(3, 3)
    t_imu_lidar = np.array(cfg["mapping"]["extrinsic_T"], dtype=float)
    return cfg, t_cam_imu, r_imu_lidar, t_imu_lidar


def camera_azimuth_in_lidar(t_cam_imu, r_imu_lidar):
    axis = r_imu_lidar.T @ (t_cam_imu[:3, :3].T @ np.array([0.0, 0.0, 1.0]))
    return float(np.arctan2(axis[1], axis[0]))


def quat_to_rot(q):
    x, y, z, w = np.asarray(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def rot_to_quat(r):
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def rotvec(r):
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if angle < 1e-9:
        return np.zeros(3)
    return angle / (2 * np.sin(angle)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def exp(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


class Reference:
    """Pose interpolation (position linear, rotation geodesic) between samples at most MAX_GAP apart."""
    MAX_GAP = 0.25

    def __init__(self, path):
        traj = np.loadtxt(path)[:, :8]
        traj = traj[np.argsort(traj[:, 0])]
        self.t, self.p = traj[:, 0], traj[:, 1:4]
        self.r = [quat_to_rot(q) for q in traj[:, 4:8]]

    def __call__(self, t):
        k = int(np.searchsorted(self.t, t))
        if k < 1 or k >= len(self.t) or self.t[k] - self.t[k - 1] > self.MAX_GAP:
            return None
        a = (t - self.t[k - 1]) / (self.t[k] - self.t[k - 1])
        r = self.r[k - 1] @ exp(a * rotvec(self.r[k - 1].T @ self.r[k]))
        return r, (1 - a) * self.p[k - 1] + a * self.p[k]


def main():
    here = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("reference")
    ap.add_argument("out_dir")
    ap.add_argument("--from-s", type=float, default=0.0)
    ap.add_argument("--anchor-step", type=int, default=10)
    ap.add_argument("--gaps", default="1,5,10")
    ap.add_argument("--config", default=str(here.parent / "config/hilti2022.yaml"))
    args = ap.parse_args()
    gaps = [int(g) for g in args.gaps.split(",")]
    ref = Reference(args.reference)
    out = pathlib.Path(args.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "pts").mkdir(exist_ok=True)
    cfg, t_cam_imu, r_il, t_il = calibration(args.config)
    vis = cfg["visual"]
    lidar_topic, image_topic = cfg["common"]["lid_topic"], vis["image_topic"]
    fx, fy, cx, cy = vis["intrinsics"]
    k1, k2, k3, k4 = vis["distortion"]
    frames = []
    with rosbag.Bag(args.bag) as bag:
        bag_start = bag.get_start_time()
        t_start = bag_start + args.from_s
        img_entries = list(bag._get_entries(list(bag._get_connections([image_topic]))))
        img_times = np.array([e.time.to_sec() for e in img_entries]) + vis["cam_time_offset"]
        lidar_entries = list(bag._get_entries(list(bag._get_connections([lidar_topic]))))
        wanted = set()
        for a in range(0, len(lidar_entries), args.anchor_step):
            if all(a + g < len(lidar_entries) for g in gaps):
                wanted.update([a] + [a + g for g in gaps])
        for number in sorted(wanted):
            _, msg, _ = bag._read_message(lidar_entries[number].position)
            cloud = to_array(msg)
            t_pts = cloud["timestamp"].astype(np.float64)
            t_end = float(t_pts.max())
            if t_end < t_start:
                continue
            end = ref(t_end)
            j = int(np.argmin(np.abs(img_times - t_end)))
            if end is None or abs(img_times[j] - t_end) > vis["max_img_dt"]:
                continue
            r1, p1 = end
            xyz = np.column_stack([cloud["x"], cloud["y"], cloud["z"]]).astype(np.float64)
            azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
            rng2 = (xyz ** 2).sum(axis=1)
            p_imu = xyz @ r_il.T + t_il
            # deskew to the scan end: reference pose at each of 20 time bins of the scan
            t0 = float(t_pts.min())
            edges = np.linspace(t0, t_end, 21)
            bins = np.clip(np.searchsorted(edges, t_pts, side="right") - 1, 0, 19)
            p_world = np.empty_like(p_imu)
            ok_bins = True
            for b in range(20):
                m = bins == b
                if not m.any():
                    continue
                pose = ref(0.5 * (edges[b] + edges[b + 1]))
                if pose is None:
                    ok_bins = False
                    break
                rb, pb = pose
                p_world[m] = p_imu[m] @ rb.T + pb
            if not ok_bins:
                continue
            p_end = (p_world - p1) @ r1
            p_cam = p_end @ t_cam_imu[:3, :3].T + t_cam_imu[:3, 3]
            z = p_cam[:, 2]
            rad = np.hypot(p_cam[:, 0], p_cam[:, 1])
            theta = np.arctan2(rad, z)
            th = theta * (1 + k1 * theta ** 2 + k2 * theta ** 4 + k3 * theta ** 6 + k4 * theta ** 8)
            scale = np.where(rad > 1e-9, th / np.maximum(rad, 1e-9), 1.0)
            u, v = fx * scale * p_cam[:, 0] + cx, fy * scale * p_cam[:, 1] + cy
            depth = np.linalg.norm(p_cam, axis=1)
            ok = ((z > 0.05) & (u >= 0) & (u < vis["image_width"]) & (v >= 0) & (v < vis["image_height"])
                  & (depth > vis["depth_min"]) & (depth < vis["depth_max"]) & (rng2 > 0.36))
            _, imsg, _ = bag._read_message(img_entries[j].position)
            image = np.frombuffer(imsg.data, dtype=np.uint8).reshape(imsg.height, imsg.step)[:, :imsg.width]
            name = f"{number:05d}"
            cv2.imwrite(str(out / "img" / f"{name}.png"), image)
            np.savez_compressed(out / "pts" / f"{name}.npz", uv=np.column_stack([u[ok], v[ok]]).astype(np.float32),
                                p_cam=p_cam[ok].astype(np.float32), azimuth=azimuth[ok].astype(np.float32))
            frames.append({"scan": number, "t_end": t_end, "t_rel": t_end - bag_start, "image_stamp": float(img_times[j]),
                           "pose_p": p1.tolist(), "pose_q": rot_to_quat(r1).tolist(), "points_in_image": int(ok.sum())})
    meta = {"bag": args.bag, "reference": args.reference, "anchor_step": args.anchor_step, "gaps": gaps,
            "T_cam_imu": t_cam_imu.tolist(), "intrinsics": [fx, fy, cx, cy], "distortion": [k1, k2, k3, k4],
            "camera_azimuth_in_lidar": camera_azimuth_in_lidar(t_cam_imu, r_il), "frames": frames}
    (out / "frames.json").write_text(json.dumps(meta) + "\n")
    print(args.bag, "frames", len(frames), "median points in image", int(np.median([f["points_in_image"] for f in frames])), flush=True)


if __name__ == "__main__":
    main()
