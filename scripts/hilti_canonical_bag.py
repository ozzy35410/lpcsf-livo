#!/usr/bin/env python3
"""Convert an official HILTI 2022 bag into the topic names that config/hilti2022.yaml expects.

  hilti_canonical_bag.py IN_BAG OUT_BAG

/alphasense/cam0/image_raw -> /camera/image_raw, /alphasense/imu -> /imu/data, /hesai/pandar -> /lidar/points.
Every message is written with its header stamp as the record time, so rosbag play publishes the three
streams in stamp order. Messages are streamed; the input is never loaded whole. Run with the ROS Python.
"""
import sys

import rosbag

MAP = {"/alphasense/cam0/image_raw": "/camera/image_raw", "/alphasense/imu": "/imu/data", "/hesai/pandar": "/lidar/points"}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src_path, out_path = sys.argv[1], sys.argv[2]
    counts = {v: 0 for v in MAP.values()}
    with rosbag.Bag(src_path) as src:
        topics = src.get_type_and_topic_info().topics
        missing = [t for t in MAP if t not in topics]
        if missing:
            raise SystemExit(f"missing topics in {src_path}: {missing}; available: {sorted(topics)}")
        with rosbag.Bag(out_path, "w") as out:
            for topic, msg, _ in src.read_messages(topics=list(MAP)):
                out.write(MAP[topic], msg, msg.header.stamp)
                counts[MAP[topic]] += 1
    print(out_path, counts)


if __name__ == "__main__":
    main()
