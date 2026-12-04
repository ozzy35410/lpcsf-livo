#!/usr/bin/env python3
"""Write an ALIKED feature cache in the filter's cache format (step 2 of the feature cache).

  make_aliked_cache.py LIST_FILE OUT_FILE [--device cuda]

LIST_FILE comes from export_images.py. ALIKED-n16 from LightGlue (https://github.com/cvg/LightGlue), 600 keypoints,
full resolution, detection threshold 0; the score threshold of 0.2 is applied by the filter (visual/cache_min_score).
Needs a Python with torch and lightglue; ROS is not needed.

Format: b"LPCSFC1\\0", int32 binary flag (0), int32 descriptor size (128), int32 frame count; then per frame
float64 stamp, int32 n, n x 2 float32 keypoints (u, v), n float32 scores, n x 128 float32 descriptors.
"""
import argparse
import struct

import cv2
import numpy as np
import torch
from lightglue import ALIKED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("list_file")
    parser.add_argument("out_file")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    entries = [line.split() for line in open(args.list_file) if line.strip()]
    model = ALIKED(model_name="aliked-n16", max_num_keypoints=600, detection_threshold=0.0).eval().to(args.device)
    with open(args.out_file, "wb") as out:
        out.write(b"LPCSFC1\0" + struct.pack("<iii", 0, 128, len(entries)))
        for stamp, path in entries:
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            x = torch.from_numpy(image).float().div(255.0)[None].to(args.device)
            with torch.no_grad():
                res = model.extract(x.repeat(3, 1, 1), resize=None)
            kp = res["keypoints"][0].cpu().numpy().astype("<f4")
            sc = res["keypoint_scores"][0].cpu().numpy().astype("<f4")
            de = res["descriptors"][0].cpu().numpy().astype("<f4")
            out.write(struct.pack("<di", float(stamp), len(kp)))
            out.write(kp.tobytes())
            out.write(sc.tobytes())
            out.write(np.ascontiguousarray(de).tobytes())
    print("wrote", len(entries), "frames to", args.out_file)


if __name__ == "__main__":
    main()
