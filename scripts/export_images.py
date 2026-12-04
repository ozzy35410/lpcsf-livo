#!/usr/bin/env python3
"""Export the camera images the filter can pair with a LiDAR scan (step 1 of the feature cache).

  export_images.py BAG OUT_DIR [--config config/hilti2022.yaml]

For every scan, the images around its end time (largest per-point stamp) are exported, so the image the filter
picks is always in the cache. Stamps are the header stamp plus visual/cam_time_offset, as the filter buffers
them. Writes OUT_DIR/img/<n>.png and OUT_DIR/list.txt ("stamp path" per line). Run with the ROS Python, on a
bag converted by hilti_canonical_bag.py.
"""
import argparse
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


def main():
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("bag")
    parser.add_argument("out_dir")
    parser.add_argument("--config", default=str(here.parent / "config/hilti2022.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    offset = float(cfg["visual"]["cam_time_offset"])
    lidar_topic, image_topic = cfg["common"]["lid_topic"], cfg["visual"]["image_topic"]
    out = pathlib.Path(args.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)

    with rosbag.Bag(args.bag) as bag:
        img_t = np.array([t.to_sec() for _, _, t in bag.read_messages(topics=[image_topic], raw=True)])
        wanted = set()
        for _, msg, _ in bag.read_messages(topics=[lidar_topic]):
            t_end = float(to_array(msg)["timestamp"].max()) - offset
            j = int(np.searchsorted(img_t, t_end))
            wanted.update(k for k in (j - 2, j - 1, j, j + 1) if 0 <= k < len(img_t))
        lines = []
        for k, (_, msg, _) in enumerate(bag.read_messages(topics=[image_topic])):
            if k not in wanted:
                continue
            image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
            path = out / "img" / f"{k:06d}.png"
            cv2.imwrite(str(path), image)
            lines.append(f"{msg.header.stamp.to_sec() + offset:.9f} {path}")
    (out / "list.txt").write_text("\n".join(lines) + "\n")
    print("images exported:", len(lines), "of", len(img_t))


if __name__ == "__main__":
    main()
