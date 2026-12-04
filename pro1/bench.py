#!/usr/bin/env python3
"""PRO1 feature-extractor comparison on the frames of extract_frames.py (no ROS needed; torch for the learned ones).

  bench.py features DATA_DIR EXTRACTOR          extract features of every frame, with depth from the LiDAR points
  bench.py pairs DATA_DIR EXTRACTOR [--thr T]   match anchor images with the images 0.1, 0.5 and 1 s later

EXTRACTOR is orb, superpoint, aliked or rdd. A keypoint has depth when a projected LiDAR point lies within 3 px.
Matching: mutual nearest neighbour with ratio test 0.8. A match whose first keypoint has depth is correct when that
LiDAR point, moved by the reference relative pose and projected into the second image, lies within 4 px of the
matched keypoint. --thr drops keypoints with a score below T before matching (as if detected with that threshold;
the default thresholds are 0.0005 for SuperPoint and 0.2 for ALIKED).
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extractors as E  # noqa: E402

GAPS = {1: "0.1 s", 5: "0.5 s", 10: "1 s"}
ASSOC_PX, RATIO, TOL_PX, CELL = 3.0, 0.8, 4.0, 90


def quat_to_rot(q):
    x, y, z, w = np.asarray(q) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def distances(da, db, binary):
    if binary:
        bits = np.unpackbits(da, axis=1).astype(np.float32)
        bitsb = np.unpackbits(db, axis=1).astype(np.float32)
        return bits.sum(1)[:, None] + bitsb.sum(1)[None] - 2 * bits @ bitsb.T
    return np.sqrt(np.maximum(2 - 2 * da @ db.T, 0))


def match(da, db, binary):
    """Mutual nearest neighbours that pass the ratio test: index pairs and distances."""
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    d = distances(da, db, binary)
    order = np.argsort(d, axis=1)[:, :2]
    best, second = d[np.arange(len(da)), order[:, 0]], d[np.arange(len(da)), order[:, 1]]
    back = np.argmin(d, axis=0)
    ok = (back[order[:, 0]] == np.arange(len(da))) & (best < RATIO * second)
    idx = np.nonzero(ok)[0]
    return np.column_stack([idx, order[idx, 0]]), best[idx]


def project(p_cam, intr, dist):
    """Equidistant (fisheye) projection."""
    fx, fy, cx, cy = intr
    k1, k2, k3, k4 = dist
    rad = np.hypot(p_cam[:, 0], p_cam[:, 1])
    theta = np.arctan2(rad, p_cam[:, 2])
    th = theta * (1 + k1 * theta ** 2 + k2 * theta ** 4 + k3 * theta ** 6 + k4 * theta ** 8)
    scale = np.where(rad > 1e-9, th / np.maximum(rad, 1e-9), 1.0)
    return np.column_stack([fx * scale * p_cam[:, 0] + cx, fy * scale * p_cam[:, 1] + cy])


def feat_path(data, name):
    return data / f"features_{name}.npz"


def image_stats(img):
    return {"brightness": float(img.mean()), "contrast": float(img.std()),
            "sharpness": float(cv2.Laplacian(img, cv2.CV_64F).var())}


def depth_index(kp, pts):
    """Index of the nearest LiDAR point within ASSOC_PX of each keypoint, -1 if none."""
    uv = pts["uv"]
    if len(uv) == 0 or len(kp) == 0:
        return np.full(len(kp), -1)
    import torch
    a = torch.from_numpy(np.ascontiguousarray(kp, np.float32)).cuda()
    b = torch.from_numpy(np.ascontiguousarray(uv, np.float32)).cuda()
    d, j = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1)
    d, j = d.cpu().numpy(), j.cpu().numpy()
    return np.where(d <= ASSOC_PX, j, -1)


def cells(kp):
    return len({(int(u // CELL), int(v // CELL)) for u, v in kp})


def cmd_features(data, name):
    meta = json.loads((data / "frames.json").read_text())
    ext = E.make(name)
    store, rows = {}, []
    warm = cv2.imread(str(data / "img" / f"{meta['frames'][0]['scan']:05d}.png"), cv2.IMREAD_GRAYSCALE)
    for _ in range(3):
        E.timed(ext, warm)
    for f in meta["frames"]:
        key = f"{f['scan']:05d}"
        img = cv2.imread(str(data / "img" / f"{key}.png"), cv2.IMREAD_GRAYSCALE)
        (kp, sc, de), ms = E.timed(ext, img)
        if not ext.binary and len(de):
            de = de / np.maximum(np.linalg.norm(de, axis=1, keepdims=True), 1e-12)
        idx = depth_index(kp, np.load(data / "pts" / f"{key}.npz"))
        store[f"kp_{key}"], store[f"sc_{key}"], store[f"de_{key}"], store[f"dx_{key}"] = kp, sc, de, idx
        rows.append({"scan": f["scan"], "t_rel": f["t_rel"], "ms": ms, "keypoints": int(len(kp)),
                     "with_depth": int((idx >= 0).sum()), "cells": cells(kp), "cells_with_depth": cells(kp[idx >= 0]),
                     "lidar_points_in_image": f["points_in_image"], **image_stats(img)})
    np.savez_compressed(feat_path(data, name), **store)
    (data / f"frames_{name}.json").write_text(json.dumps(rows) + "\n")
    ms = np.array([r["ms"] for r in rows])
    print(json.dumps({"data": str(data), "extractor": name, "frames": len(rows), "ms_p50": float(np.median(ms)),
                      "ms_p95": float(np.percentile(ms, 95)), "kp_med": float(np.median([r["keypoints"] for r in rows])),
                      "depth_med": float(np.median([r["with_depth"] for r in rows]))}), flush=True)


class Thresholded:
    """Cached features with keypoints below a score threshold removed (as if detected with that threshold)."""

    def __init__(self, feats, thr):
        self.f, self.thr = feats, thr

    def __getitem__(self, key):
        kind, scan = key.split("_")
        keep = self.f[f"sc_{scan}"] >= self.thr
        return self.f[key][keep]


def cmd_pairs(data, name, thr=None):
    meta = json.loads((data / "frames.json").read_text())
    feats = np.load(feat_path(data, name))
    if thr is not None:
        feats = Thresholded(feats, thr)
    binary = name == "orb"
    frames = {f["scan"]: f for f in meta["frames"]}
    t_ci = np.array(meta["T_cam_imu"])
    r_ci, p_ci = t_ci[:3, :3], t_ci[:3, 3]
    rows = []
    anchors = sorted(s for s in frames if any(s + g in frames for g in GAPS) and s % meta["anchor_step"] == 0)
    for a in anchors:
        ka = f"{a:05d}"
        kp_a, de_a, idx_a = feats[f"kp_{ka}"], feats[f"de_{ka}"], feats[f"dx_{ka}"]
        pc_a = np.load(data / "pts" / f"{ka}.npz")["p_cam"]
        fa = frames[a]
        ra, pa = quat_to_rot(fa["pose_q"]), np.array(fa["pose_p"])
        for g, gap in GAPS.items():
            b = a + g
            if b not in frames:
                continue
            kb = f"{b:05d}"
            kp_b, de_b = feats[f"kp_{kb}"], feats[f"de_{kb}"]
            pairs, _ = match(de_a, de_b, binary)
            has = idx_a[pairs[:, 0]] >= 0 if len(pairs) else np.zeros(0, bool)
            correct = np.zeros(len(pairs), bool)
            if has.any():
                fb = frames[b]
                rb, pb = quat_to_rot(fb["pose_q"]), np.array(fb["pose_p"])
                pc = pc_a[idx_a[pairs[has, 0]]].astype(np.float64)
                p_w = ((pc - p_ci) @ r_ci) @ ra.T + pa
                p_cam_b = ((p_w - pb) @ rb) @ r_ci.T + p_ci
                uv = project(p_cam_b, meta["intrinsics"], meta["distortion"])
                err = np.linalg.norm(uv - kp_b[pairs[has, 1]], axis=1)
                correct[np.nonzero(has)[0]] = (err <= TOL_PX) & (p_cam_b[:, 2] > 0.05)
            rows.append({"anchor": a, "t_rel": fa["t_rel"], "gap": gap, "kp_a": int(len(kp_a)), "kp_b": int(len(kp_b)),
                         "depth_a": int((idx_a >= 0).sum()), "matches": int(len(pairs)), "matches_with_depth": int(has.sum()),
                         "correct": int(correct.sum()), "correct_cells": cells(kp_a[pairs[correct, 0]]) if correct.any() else 0})
    (data / f"pairs_{name}{'' if thr is None else '_thr'}.json").write_text(json.dumps(rows) + "\n")
    for gap in GAPS.values():
        mine = [r for r in rows if r["gap"] == gap]
        c = np.array([r["correct"] for r in mine])
        m = np.array([r["matches_with_depth"] for r in mine])
        print("%-10s %-5s pairs %4d | matches %4.0f | with depth %4.0f | correct %4.0f | precision %.2f" % (
            name, gap, len(mine), np.median([r["matches"] for r in mine]), np.median(m), np.median(c),
            c.sum() / max(1, m.sum())), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["features", "pairs"])
    ap.add_argument("data_dir")
    ap.add_argument("extractor", choices=E.NAMES)
    ap.add_argument("--thr", type=float, default=None)
    a = ap.parse_args()
    data = pathlib.Path(a.data_dir)
    if a.command == "features":
        cmd_features(data, a.extractor)
    else:
        cmd_pairs(data, a.extractor, a.thr)


if __name__ == "__main__":
    sys.exit(main())
