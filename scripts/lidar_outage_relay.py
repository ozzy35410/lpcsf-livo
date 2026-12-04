#!/usr/bin/env python3
"""Simulate a LiDAR outage: republish /lidar/points as /lidar/points_outage, nearly empty inside a time window.

  lidar_outage_relay.py --start STAMP --duration SECONDS

STAMP is an absolute header stamp in seconds. Inside [STAMP, STAMP + SECONDS) only the points that fix the
scan end time are kept: the last point of the scan and the last point beyond each blind radius (0.6 m and 1.0 m).
The filter then has no LiDAR points to register, but its scan timing stays the same. Outside the window every
scan passes unchanged. Start it before rosbag play and launch the filter with lid_topic:=/lidar/points_outage.
"""
import argparse

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2

TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def to_array(msg):
    dtype = np.dtype({"names": [f.name for f in msg.fields], "formats": [TYPES[f.datatype] for f in msg.fields],
                      "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
    return np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)


def timing_points(cloud, header_stamp):
    keep = np.zeros(len(cloud), dtype=bool)
    if not len(cloud):
        return keep
    offset_ms = (cloud["timestamp"] - header_stamp) * 1000.0
    keep |= offset_ms >= offset_ms.max()
    # same arithmetic as the filter's Hesai handler: squared range summed in single precision
    x, y, z = cloud["x"].astype(np.float32), cloud["y"].astype(np.float32), cloud["z"].astype(np.float32)
    r2 = (x * x + y * y + z * z).astype(np.float64)
    for blind in (0.6, 1.0):
        beyond = np.nonzero(r2 > blind * blind)[0]
        if len(beyond):
            keep[beyond[-1]] = True
    return keep


class Relay:
    def __init__(self, start, duration):
        self.start, self.end = start, start + duration
        self.pub = rospy.Publisher("/lidar/points_outage", PointCloud2, queue_size=1000)
        rospy.Subscriber("/lidar/points", PointCloud2, self.callback, queue_size=1000)

    def callback(self, msg):
        stamp = msg.header.stamp.to_sec()
        if not self.start <= stamp < self.end:
            self.pub.publish(msg)
            return
        cloud = to_array(msg)
        kept = cloud[timing_points(cloud, stamp)]
        out = PointCloud2()
        out.header, out.height, out.fields = msg.header, 1, msg.fields
        out.is_bigendian, out.point_step, out.is_dense = msg.is_bigendian, msg.point_step, msg.is_dense
        out.width, out.row_step = len(kept), msg.point_step * len(kept)
        out.data = kept.tobytes()
        self.pub.publish(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--duration", type=float, required=True)
    args = parser.parse_args(rospy.myargv()[1:])
    rospy.init_node("lidar_outage_relay")
    Relay(args.start, args.duration)
    rospy.spin()


if __name__ == "__main__":
    main()
