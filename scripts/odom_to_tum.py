#!/usr/bin/env python3
"""Write the /Odometry messages of a recorded bag as a TUM trajectory (stamp x y z qx qy qz qw).

  odom_to_tum.py ODOM_BAG OUT.tum
"""
import sys

import numpy as np
import rosbag


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rows = []
    with rosbag.Bag(sys.argv[1]) as bag:
        for _, msg, _ in bag.read_messages(topics=["/Odometry"]):
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            rows.append([msg.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    np.savetxt(sys.argv[2], np.array(rows), fmt="%.9f")
    print(len(rows), "poses written to", sys.argv[2])


if __name__ == "__main__":
    main()
