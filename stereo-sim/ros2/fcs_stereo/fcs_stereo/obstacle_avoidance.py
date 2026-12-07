"""Obstacle-avoidance node: follows the planned path and keeps the vehicle safe.

Inputs
------
/nav/path                 nav_msgs/Path from path_planner (map frame)
/slam/pose                geometry_msgs/PoseStamped from slam
/slam/map                 nav_msgs/OccupancyGrid from slam
/stereo/forward_distance  std_msgs/Float32 from stereo_depth: nearest obstacle in
                          the flight corridor straight ahead (NaN = clear)
/stereo/obstacle_grid     std_msgs/Float32MultiArray from stereo_depth: nearest
                          obstacle per image sector
/stereo/coverage          std_msgs/Float32 from stereo_depth: how much of the view
                          ahead has valid depth

Outputs
-------
/nav/cmd_vel     geometry_msgs/Twist, body frame (x forward, y left, z up; angular.z =
                 yaw rate, counter-clockwise). Sent at 20 Hz; the flight interface
                 (web_teleop) forwards it to PX4 while an autonomous mode is active.
/nav/blocked     std_msgs/String: the way ahead is blocked; asks path_planner to
                 re-plan on the latest map
/nav/avoidance   std_msgs/String, JSON status for the UI

Path following (pure pursuit)
-----------------------------
The vehicle steers towards a point ``lookahead`` metres further along the
path and always faces the direction it flies in, so that the forward-looking
stereo camera sees what is ahead. If the heading error is large it first
turns on the spot. At the end of the path it turns to the final heading.

Safety layers, applied to every command
---------------------------------------
1. Live stereo depth (reacts within one depth frame, ~0.1 s, also to
   obstacles that are not in the map yet):
   - forward speed limited to slow_gain * (forward_distance - stop_distance),
     i.e. it slows down from ``slow_distance`` and stops at ``stop_distance``;
   - closer than ``backoff_distance``: back away slowly;
   - stopped by an obstacle: report /nav/blocked so the planner re-plans;
   - low depth coverage ("uncertain": too close or no texture): creep;
   - depth stale (no stereo for 0.6 s): no forward motion at all.
2. Side sectors of the obstacle grid: something close to the left/right
   edge of the view pushes the vehicle sideways, away from it.
3. SLAM map: the next ``check_ahead`` metres of the path are checked against
   the latest map; if a newly mapped obstacle lies on it, stop and re-plan.
"""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from scipy.ndimage import distance_transform_edt
from std_msgs.msg import Float32, Float32MultiArray, String

from .nav_common import LATCHED_QOS, OCCUPIED_MIN, grid_from_msg, quat_to_yaw, to_json, wrap


class ObstacleAvoidance(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance')
        dp = self.declare_parameter
        dp('max_speed', 0.8)            # m/s
        dp('lookahead', 1.0)            # m
        dp('goal_tolerance', 0.25)      # m
        dp('yaw_gain', 1.5)             # 1/s
        dp('max_yaw_rate', 0.6)         # rad/s (SLAM skips frames above 0.9)
        dp('turn_in_place', 35.0)       # deg heading error: turn before moving on
        dp('stop_distance', 1.0)        # m, stop if an obstacle is this close ahead
        dp('slow_distance', 2.5)        # m, start slowing down here
        dp('backoff_distance', 0.6)     # m, back away if closer
        dp('side_distance', 1.0)        # m, side-sector depth that pushes sideways
        dp('side_speed', 0.3)           # m/s, strongest sideways push
        dp('uncertain_speed', 0.25)     # m/s when the view ahead is "uncertain"
        dp('low_coverage', 0.4)
        dp('robot_radius', 0.45)        # m, for the map check
        dp('check_ahead', 2.0)          # m of path checked against the map
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.vmax = float(p('max_speed'))
        self.lookahead = float(p('lookahead'))
        self.tol = float(p('goal_tolerance'))
        self.k_yaw = float(p('yaw_gain'))
        self.max_wz = float(p('max_yaw_rate'))
        self.turn_angle = math.radians(float(p('turn_in_place')))
        self.d_stop, self.d_slow = float(p('stop_distance')), float(p('slow_distance'))
        self.d_back = float(p('backoff_distance'))
        self.d_side, self.v_side = float(p('side_distance')), float(p('side_speed'))
        self.v_uncertain = float(p('uncertain_speed'))
        self.low_cov = float(p('low_coverage'))
        self.rr = float(p('robot_radius'))
        self.check_ahead = float(p('check_ahead'))

        self.path = []                  # [(x, y, yaw)]
        self.seg = 0                    # current path segment
        self.pose = None
        self.pose_time = 0.0
        self.forward = None
        self.depth_time = 0.0
        self.coverage = 1.0
        self.grid = None                # (rows, cols, array)
        self.map_dist = None            # (dist [m] array, res, ox, oy)
        self.last_blocked = 0.0
        self.blocked_count = 0
        self.status = {}

        self.create_subscription(Path, '/nav/path', self.on_path, LATCHED_QOS)
        self.create_subscription(PoseStamped, '/slam/pose', self.on_pose, 10)
        self.create_subscription(OccupancyGrid, '/slam/map', self.on_map, LATCHED_QOS)
        self.create_subscription(Float32, '/stereo/forward_distance', self.on_forward, 10)
        self.create_subscription(Float32MultiArray, '/stereo/obstacle_grid', self.on_grid, 10)
        self.create_subscription(Float32, '/stereo/coverage', self.on_coverage, 10)
        self.cmd_pub = self.create_publisher(Twist, '/nav/cmd_vel', 10)
        self.blocked_pub = self.create_publisher(String, '/nav/blocked', 10)
        self.status_pub = self.create_publisher(String, '/nav/avoidance', 10)
        self.create_timer(0.05, self.control)
        self.create_timer(0.2, lambda: self.status_pub.publish(String(data=to_json(self.status))))

    # ------------------------------------------------------------------ inputs
    def on_path(self, msg):
        self.path = [(ps.pose.position.x, ps.pose.position.y, quat_to_yaw(ps.pose.orientation)) for ps in msg.poses]
        self.seg = 0

    def on_pose(self, msg):
        self.pose = (msg.pose.position.x, msg.pose.position.y, quat_to_yaw(msg.pose.orientation))
        self.pose_time = time.monotonic()

    def on_map(self, msg):
        data, res, ox, oy = grid_from_msg(msg)
        occ = data >= OCCUPIED_MIN
        dist = distance_transform_edt(~occ) * res if occ.any() else np.full(data.shape, 1e3, np.float32)
        self.map_dist = (dist, res, ox, oy)

    def on_forward(self, msg):
        self.forward = float(msg.data) if math.isfinite(msg.data) else None
        self.depth_time = time.monotonic()

    def on_coverage(self, msg):
        self.coverage = float(msg.data)

    def on_grid(self, msg):
        if len(msg.layout.dim) == 2:
            r, c = msg.layout.dim[0].size, msg.layout.dim[1].size
            self.grid = np.array(msg.data, np.float32).reshape(r, c)

    # ------------------------------------------------------------------ control
    def control(self):
        now = time.monotonic()
        cmd = Twist()
        if self.pose is None or now - self.pose_time > 0.5 or not self.path:
            self.status = {'state': 'idle' if not self.path else 'no pose', 'reason': ''}
            self.cmd_pub.publish(cmd)
            return
        x, y, yaw = self.pose
        fwd_w, left_w, wz, state = self.follow(x, y, yaw)
        # World-frame velocity -> body frame.
        c, s = math.cos(yaw), math.sin(yaw)
        v_fwd = fwd_w * c + left_w * s
        v_left = -fwd_w * s + left_w * c
        v_fwd, v_left, state, reason = self.avoid(v_fwd, v_left, state, now)
        cmd.linear.x, cmd.linear.y, cmd.angular.z = float(v_fwd), float(v_left), float(wz)
        self.cmd_pub.publish(cmd)
        self.status = {'state': state, 'reason': reason, 'cmd': [round(v_fwd, 2), round(v_left, 2), round(wz, 2)],
                       'forward': self.forward, 'blocked_count': self.blocked_count}

    def follow(self, x, y, yaw):
        """Pure pursuit. Returns (vx, vy) in the map frame, yaw rate, state."""
        path = self.path
        if len(path) == 1:  # turn on the spot, holding position
            tx, ty, tyaw = path[0]
            vx, vy = self.hold_towards(x, y, tx, ty)
            return vx, vy, self.yaw_rate(wrap(tyaw - yaw)), 'turning'
        fx, fy, fyaw = path[-1]
        d_end = math.hypot(fx - x, fy - y)
        if d_end < self.tol:
            vx, vy = self.hold_towards(x, y, fx, fy)
            err = wrap(fyaw - yaw)
            return vx, vy, self.yaw_rate(err), 'arrived' if abs(err) < math.radians(10) else 'turning'

        # Closest point on the path (searching a few segments ahead).
        best = None
        for k in range(self.seg, min(self.seg + 4, len(path) - 1)):
            ax, ay, _ = path[k]
            bx, by, _ = path[k + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            px, py = ax + t * dx, ay + t * dy
            d = math.hypot(x - px, y - py)
            if best is None or d < best[0] - 1e-3:
                best = (d, k, t)
        _, self.seg, t = best
        # Walk `lookahead` metres along the path from there.
        remaining = self.lookahead
        k = self.seg
        ax, ay, _ = path[k]
        bx, by, _ = path[k + 1]
        px, py = ax + t * (bx - ax), ay + t * (by - ay)
        while True:
            seg_left = math.hypot(bx - px, by - py)
            if seg_left >= remaining or k + 2 >= len(path):
                f = 1.0 if seg_left < 1e-9 else min(1.0, remaining / seg_left)
                tx, ty = px + f * (bx - px), py + f * (by - py)
                break
            remaining -= seg_left
            k += 1
            px, py = bx, by
            bx, by, _ = path[k + 1]
        heading = math.atan2(ty - y, tx - x)
        err = wrap(heading - yaw)
        wz = self.yaw_rate(err)
        if abs(err) > self.turn_angle:
            return 0.0, 0.0, wz, 'turning'
        speed = min(self.vmax, 0.6 * d_end + 0.15) * max(0.0, math.cos(err)) ** 2
        n = math.hypot(tx - x, ty - y) or 1.0
        return speed * (tx - x) / n, speed * (ty - y) / n, wz, 'following'

    def yaw_rate(self, err):
        return max(-self.max_wz, min(self.max_wz, self.k_yaw * err))

    @staticmethod
    def hold_towards(x, y, tx, ty, gain=0.8, vmax=0.3):
        vx, vy = gain * (tx - x), gain * (ty - y)
        n = math.hypot(vx, vy)
        if n > vmax:
            vx, vy = vx * vmax / n, vy * vmax / n
        return vx, vy

    def avoid(self, v_fwd, v_left, state, now):
        reason = ''
        limit = self.vmax
        depth_live = now - self.depth_time < 0.6
        if not depth_live:
            limit, reason = 0.0, 'no stereo depth'
        else:
            if self.coverage < self.low_cov:
                limit, reason = self.v_uncertain, 'view ahead uncertain'
            if self.forward is not None:
                slow_gain = self.vmax / (self.d_slow - self.d_stop)
                lim = max(0.0, slow_gain * (self.forward - self.d_stop))
                if lim < limit:
                    limit, reason = lim, f'obstacle {self.forward:.1f} m ahead'
        if v_fwd > limit:
            if v_fwd > 0.05 and limit <= 0.0 and depth_live:
                state = 'blocked'
                self.report_blocked(now, reason)
            elif state == 'following':
                state = 'slowing'
            scale = limit / v_fwd
            v_fwd = limit
            v_left *= scale
        if depth_live and self.forward is not None and self.forward < self.d_back:
            v_fwd, state, reason = -0.2, 'backing off', f'obstacle {self.forward:.1f} m ahead'

        # Side sectors (middle row of the grid): push away from close things.
        if depth_live and self.grid is not None and state != 'turning':
            row = self.grid[self.grid.shape[0] // 2]
            ncol = len(row)
            push = 0.0
            for c, d in enumerate(row):
                if not math.isfinite(d) or d >= self.d_side or c == ncol // 2:
                    continue
                side = 1.0 if c < ncol // 2 else -1.0   # obstacle on the left -> push right (negative y)
                push -= side * self.v_side * (self.d_side - d) / self.d_side
            if push:
                v_left += max(-self.v_side, min(self.v_side, push))
                reason = reason or 'obstacle beside'

        # Path ahead against the map (catches obstacles mapped after planning).
        if v_fwd > 0.05 and self.map_path_blocked():
            v_fwd, v_left = 0.0, 0.0
            state, reason = 'blocked', 'mapped obstacle on path'
            self.report_blocked(now, reason)
        return v_fwd, v_left, state, reason

    def map_path_blocked(self):
        if self.map_dist is None or self.pose is None or len(self.path) < 2:
            return False
        dist, res, ox, oy = self.map_dist
        x, y, _ = self.pose
        travelled = 0.0
        px, py = x, y
        for k in range(self.seg + 1, len(self.path)):
            bx, by, _ = self.path[k]
            L = math.hypot(bx - px, by - py)
            n = max(1, int(L / 0.1))
            for i in range(1, n + 1):
                sx, sy = px + (bx - px) * i / n, py + (by - py) * i / n
                along = travelled + L * i / n
                if along > self.check_ahead:
                    return False
                if along < 0.5:
                    continue
                cx, cy = int((sx - ox) / res), int((sy - oy) / res)
                if 0 <= cy < dist.shape[0] and 0 <= cx < dist.shape[1] and dist[cy, cx] < self.rr - 0.1:
                    return True
            travelled += L
            px, py = bx, by
        return False

    def report_blocked(self, now, reason):
        if now - self.last_blocked > 1.0:
            self.last_blocked = now
            self.blocked_count += 1
            self.blocked_pub.publish(String(data=reason))


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidance()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
