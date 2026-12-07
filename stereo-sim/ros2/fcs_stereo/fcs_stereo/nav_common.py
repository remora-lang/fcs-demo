"""Helpers shared by the SLAM, path-planning and obstacle-avoidance nodes.

Frames
------
map   ROS ENU convention (x = east, y = north, z = up), origin at the point
      where PX4's EKF started, i.e. where the quadcopter stood at start-up
      ("home"). In this simulation it coincides with the Gazebo world frame.
base  vehicle body, ROS FLU convention (x = forward, y = left, z = up).

PX4 uses NED / FRD instead; the conversions are here.
"""

import json
import math

import numpy as np
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

# QoS that matches the PX4 uXRCE-DDS client.
PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
# Latched topics (map, path): a late subscriber still gets the last message.
LATCHED_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)

NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])

# Occupancy values in nav_msgs/OccupancyGrid.
UNKNOWN = -1
OCCUPIED_MIN = 65   # >= this: occupied
FREE_MAX = 35       # <= this: free


def quat_to_rot(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def px4_odom_to_enu(msg):
    """px4_msgs/VehicleOdometry (NED, FRD) -> (position ENU, R body FLU -> ENU, yaw ENU)."""
    pos_ned = np.array(msg.position, dtype=float)
    r_ned_frd = quat_to_rot(*[float(v) for v in msg.q])
    r_enu_flu = NED_TO_ENU @ r_ned_frd @ FRD_TO_FLU
    pos = NED_TO_ENU @ pos_ned
    yaw = math.atan2(r_enu_flu[1, 0], r_enu_flu[0, 0])
    return pos, r_enu_flu, yaw


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_to_quat(yaw):
    """(x, y, z, w) of a rotation about z."""
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def quat_to_yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def grid_from_msg(msg):
    """nav_msgs/OccupancyGrid -> (int8 array [rows=y, cols=x], resolution, origin x, origin y)."""
    info = msg.info
    data = np.array(msg.data, dtype=np.int8)  # array.array('b'): copied via the buffer protocol
    return (data.reshape(info.height, info.width), float(info.resolution),
            float(info.origin.position.x), float(info.origin.position.y))


def to_json(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False)
