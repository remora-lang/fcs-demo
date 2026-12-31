"""SLAM node: 2D occupancy-grid mapping with scan-to-map localization.

Builds a map of the obstacles at flight height from the stereo depth images,
and keeps the vehicle's pose in that map.

Inputs
------
/stereo/depth                 sensor_msgs/Image 32FC1 from stereo_depth (left
                              camera, metres; stamped with ROS time)
/fmu/out/vehicle_odometry     px4_msgs/VehicleOdometry: PX4's EKF pose (NED),
                              used as the motion prior

Outputs
-------
/slam/map    nav_msgs/OccupancyGrid, frame "map" (ENU, origin = start point),
             0 = free, 100 = occupied, -1 = unknown. Latched, published at 1 Hz.
/slam/pose   geometry_msgs/PoseStamped, vehicle pose in the map (~25 Hz)
/slam/info   std_msgs/String, JSON: correction, match score, mapped area, the
             latest scan (for display), ...

How it works (per depth image, up to ``max_rate`` per second)
-----------------------------------------------------------
1. Pose prior: the PX4 odometry sample closest in time to the image (both
   by ROS arrival time), with the current SLAM correction applied (position
   offset + heading offset).
2. 3D points: every 4th depth pixel is back-projected through the camera
   model, then transformed into the map frame with that pose.
3. Height band: only points at flight height (``band_min``..``band_max``
   above the floor) are obstacles to the vehicle; the floor, low walls and
   anything above it are ignored.
4. Scan: per 1-degree bearing bin, the nearest band point (the 3rd nearest,
   to reject stray false matches) becomes a "virtual laser" range.
5. Localization (scan-to-map matching): the band points are matched against
   a likelihood field of the existing map (Gaussian of the distance to the
   nearest occupied cell). A brute-force search over small position and
   heading offsets around the prior picks the best fit, with a penalty on
   straying far from PX4's estimate (GPS-aided, so it does not drift; the
   penalty stops the fit sliding along featureless walls). The correction is
   updated only if the fit is clearly better, and only part of the way, so a
   single bad frame cannot pull the map apart.
6. Mapping: each scan ray marks the cells it passes through as free and its
   end cell as occupied (log-odds update), so walls that are seen again get
   more certain and stray readings are erased by later observations.

The map is 2D at the cruise altitude: the vehicle is expected to fly level at
about 1.4 m. Frames are only integrated within ``altitude_window`` of that
altitude and while turning slower than ``max_yaw_rate``.
"""

import array
import math
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from px4_msgs.msg import VehicleOdometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.ndimage import distance_transform_edt
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .nav_common import LATCHED_QOS, PX4_QOS, px4_odom_to_enu, rot_z, to_json, wrap as wrap_angle, yaw_to_quat


class Slam(Node):
    def __init__(self):
        super().__init__('slam')
        dp = self.declare_parameter
        # Map.
        dp('resolution', 0.1)            # m per cell
        dp('size', 36.0)                 # m, square map centred on the start point
        # Camera: must match stereo-sim/models/x500_stereo/model.sdf (left camera).
        dp('hfov', 1.4)                  # rad
        dp('camera_offset', [0.33, 0.06, 0.07])  # m, left camera in the body frame (FLU)
        dp('camera_tilt', 0.14)          # rad, nose-down
        dp('body_height_landed', 0.24)   # m, PX4 local z = 0 is this high above the floor
        # Which points are obstacles: height band at cruise altitude (above the floor).
        dp('cruise_altitude', 1.4)       # m, PX4 altitude the vehicle flies at
        dp('band_min', 1.30)             # m above floor: above the 1.2 m low wall
        dp('band_max', 1.90)             # m above floor: below the 2.0 m archway lintel
        dp('altitude_window', 0.3)       # m, integrate only this close to cruise altitude
        dp('max_yaw_rate', 0.9)          # rad/s, skip frames while turning faster
        dp('max_range', 6.0)             # m, longest ray used (stereo error grows with range^2)
        dp('pixel_step', 4)              # use every n-th depth pixel
        dp('max_rate', 6.0)              # Hz, frames processed per second at most
        dp('image_latency', 0.03)        # s from rendering to the depth stamp (arrival of the pair)
        # Log-odds occupancy update.
        dp('l_hit', 0.85)
        dp('l_miss', 0.4)
        dp('l_min', -2.5)
        dp('l_max', 3.5)
        # Scan matching.
        dp('scan_matching', True)
        dp('match_xy', 0.2)              # m, search +- this around the prior
        dp('match_xy_step', 0.05)
        dp('match_yaw', 2.0)             # deg
        dp('match_yaw_step', 0.5)
        dp('match_sigma', 0.12)          # m, likelihood-field width
        dp('match_range', 4.0)           # m, only nearer points are matched (stereo error ~ range^2)
        dp('match_gain', 0.3)            # fraction of the found offset applied per frame
        dp('prior_xy', 0.15)             # m: how far the correction may plausibly drift from PX4
        dp('prior_yaw', 1.5)             # deg
        dp('prior_weight', 0.05)

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.res = float(p('resolution'))
        self.n = int(round(float(p('size')) / self.res))
        self.origin = -self.n * self.res / 2.0
        self.logodds = np.zeros((self.n, self.n), np.float32)   # [row = y, col = x]
        self.hfov = float(p('hfov'))
        self.cam_off = np.array(p('camera_offset'), dtype=float)
        tilt = float(p('camera_tilt'))
        # Camera optical (x right, y down, z forward) -> body FLU, tilted nose-down.
        r_flu_opt = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        c, s = math.cos(tilt), math.sin(tilt)
        r_pitch = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # +pitch = nose down
        self.r_body_opt = r_pitch @ r_flu_opt
        self.h0 = float(p('body_height_landed'))
        self.cruise = float(p('cruise_altitude'))
        self.band = (float(p('band_min')), float(p('band_max')))
        self.alt_window = float(p('altitude_window'))
        self.max_yaw_rate = float(p('max_yaw_rate'))
        self.max_range = float(p('max_range'))
        self.step = int(p('pixel_step'))
        self.min_period = 1.0 / float(p('max_rate'))
        self.latency = float(p('image_latency'))
        self.l_hit, self.l_miss = float(p('l_hit')), float(p('l_miss'))
        self.l_min, self.l_max = float(p('l_min')), float(p('l_max'))
        self.matching = bool(p('scan_matching'))
        xy, xys = float(p('match_xy')), float(p('match_xy_step'))
        yw, yws = math.radians(float(p('match_yaw'))), math.radians(float(p('match_yaw_step')))
        g = np.arange(-xy, xy + 1e-6, xys)
        self.m_dx, self.m_dy = [a.ravel() for a in np.meshgrid(g, g)]
        self.m_dyaw = np.arange(-yw, yw + 1e-6, yws)
        self.m_sigma = float(p('match_sigma'))
        self.m_gain = float(p('match_gain'))
        self.m_range = float(p('match_range'))
        self.prior = (float(p('prior_xy')), math.radians(float(p('prior_yaw'))), float(p('prior_weight')))

        # State.
        self.lock = threading.Lock()
        self.odom = deque(maxlen=200)    # (t [s], pos ENU, R body->ENU, yaw, yaw rate)
        self.corr_xy = np.zeros(2)       # map = odom + corr_xy (position)
        self.corr_yaw = 0.0              # map yaw = odom yaw + corr_yaw
        self.depth_msg = None
        self.field = None                # likelihood field for matching
        self.field_dirty = True
        self.last_scan = []              # [[x, y], ...] latest hits, for display
        self.stats = {'frames': 0, 'integrated': 0, 'skipped': '', 'match': None, 'match_points': 0,
                      'proc_ms': 0.0}
        self.last_pose_pub = 0.0

        self.create_subscription(Image, '/stereo/depth', self.on_depth, qos_profile_sensor_data)
        for t in ('/fmu/out/vehicle_odometry', '/fmu/out/vehicle_odometry_v1'):
            self.create_subscription(VehicleOdometry, t, self.on_odom, PX4_QOS)
        self.map_pub = self.create_publisher(OccupancyGrid, '/slam/map', LATCHED_QOS)
        self.pose_pub = self.create_publisher(PoseStamped, '/slam/pose', 10)
        self.info_pub = self.create_publisher(String, '/slam/info', 10)
        self.create_timer(1.0, self.publish_map)

        self.cond = threading.Condition()
        threading.Thread(target=self.run, daemon=True).start()
        self.get_logger().info(
            f'SLAM: {self.n}x{self.n} cells of {self.res} m, obstacle band {self.band[0]}-{self.band[1]} m above '
            f'floor, cruise altitude {self.cruise} m, scan matching {"on" if self.matching else "off"}')

    # ------------------------------------------------------------------ inputs
    def on_odom(self, msg):
        if msg.pose_frame != VehicleOdometry.POSE_FRAME_NED or not all(math.isfinite(v) for v in msg.position):
            return
        pos, rot, yaw = px4_odom_to_enu(msg)
        yaw_rate = -float(msg.angular_velocity[2])  # FRD z down -> FLU z up
        # Arrival time, not PX4's timestamp: PX4 SITL runs on its own clock,
        # which drifts against ROS time when the simulation is slower than real time.
        t = self.get_clock().now().nanoseconds * 1e-9
        with self.lock:
            self.odom.append((t, pos, rot, yaw, yaw_rate))
            cxy, cyaw = self.corr_xy.copy(), self.corr_yaw
        now = time.monotonic()
        if now - self.last_pose_pub >= 0.04:
            self.last_pose_pub = now
            ps = PoseStamped()
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.header.frame_id = 'map'
            ps.pose.position.x = float(pos[0] + cxy[0])
            ps.pose.position.y = float(pos[1] + cxy[1])
            ps.pose.position.z = float(pos[2])
            q = yaw_to_quat(yaw + cyaw)
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
            self.pose_pub.publish(ps)

    def on_depth(self, msg):
        if msg.encoding != '32FC1':
            return
        with self.cond:
            self.depth_msg = msg
            self.cond.notify()

    def odom_at(self, t):
        with self.lock:
            if not self.odom:
                return None
            best = min(self.odom, key=lambda o: abs(o[0] - t))
        return best if abs(best[0] - t) < 0.06 else None

    # ------------------------------------------------------------------ processing
    def run(self):
        last = 0.0
        while rclpy.ok():
            with self.cond:
                self.cond.wait_for(lambda: self.depth_msg is not None, timeout=1.0)
                msg, self.depth_msg = self.depth_msg, None
            if msg is None:
                continue
            wait = self.min_period - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            try:
                t0 = time.perf_counter()
                self.process(msg)
                self.stats['proc_ms'] = 0.9 * self.stats['proc_ms'] + 0.1 * (time.perf_counter() - t0) * 1000
            except Exception as e:  # keep mapping even if one frame is bad
                self.get_logger().error(f'SLAM frame failed: {e}', throttle_duration_sec=5.0)

    def skip(self, why):
        self.stats['skipped'] = why

    def process(self, msg):
        self.stats['frames'] += 1
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 - self.latency
        od = self.odom_at(t)
        if od is None:
            return self.skip('no odometry at image time')
        _, pos, rot, _, yaw_rate = od
        altitude = pos[2]
        if abs(altitude - self.cruise) > self.alt_window:
            return self.skip(f'altitude {altitude:.1f} m: maps only at {self.cruise:.1f} +- {self.alt_window:.1f} m')
        if abs(yaw_rate) > self.max_yaw_rate:
            return self.skip('turning too fast')

        # Back-project the sub-sampled depth image (optical frame).
        depth = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        h, w = depth.shape
        fx = (w / 2) / math.tan(self.hfov / 2)
        s = self.step
        d = depth[s // 2::s, s // 2::s]
        v, u = np.mgrid[s // 2:h:s, s // 2:w:s]
        ok = np.isfinite(d) & (d > 0.3)
        d, u, v = d[ok], u[ok].astype(np.float32), v[ok].astype(np.float32)
        pts_opt = np.stack([(u - (w - 1) / 2) / fx * d, (v - (h - 1) / 2) / fx * d, d])

        with self.lock:
            cxy, cyaw = self.corr_xy.copy(), self.corr_yaw
        # Body -> map: PX4 attitude with the SLAM heading correction, PX4
        # position with the SLAM position correction.
        r_map_body = rot_z(cyaw) @ rot
        cam = r_map_body @ self.cam_off + pos + np.array([cxy[0], cxy[1], 0.0])
        pts = (r_map_body @ self.r_body_opt) @ pts_opt + cam[:, None]
        height = pts[2] + self.h0
        rel = pts[:2] - cam[:2, None]
        rng = np.hypot(rel[0], rel[1])
        band = (height > self.band[0]) & (height < self.band[1]) & (rng < 20.0)
        if band.sum() < 20:
            return self.skip('nothing at flight height in view')
        bx, by, brng = pts[0, band], pts[1, band], rng[band]

        # Scan matching against the existing map.
        near = brng < self.m_range
        if self.matching:
            self.match(np.stack([bx[near], by[near]]), cam[:2])
            with self.lock:
                dxy, dyaw = self.corr_xy - cxy, wrap_angle(self.corr_yaw - cyaw)
            if dyaw or dxy.any():  # move this frame's points with the new correction
                rz = rot_z(dyaw)[:2, :2]
                p2 = rz @ (np.stack([bx, by]) - cam[:2, None]) + cam[:2, None] + dxy[:, None]
                bx, by = p2[0], p2[1]
                cam = cam.copy()
                cam[:2] += dxy

        # Virtual laser scan: nearest band point per 1-degree bearing bin
        # (3rd nearest, so a couple of stray points cannot create an obstacle).
        bearing = np.arctan2(by - cam[1], bx - cam[0])
        b_idx = np.floor(np.degrees(bearing)).astype(np.int32) + 180
        order = np.lexsort((brng, b_idx))
        b_sorted, r_sorted = b_idx[order], brng[order]
        bins, start, counts = np.unique(b_sorted, return_index=True, return_counts=True)
        keep = counts >= 3
        bins, r_hit = bins[keep], r_sorted[start[keep] + 2]
        angles = np.radians(bins - 180 + 0.5)
        self.update_map(cam[:2], angles, r_hit)

        hit = r_hit < self.max_range
        self.last_scan = [[round(float(cam[0] + r * math.cos(a)), 2), round(float(cam[1] + r * math.sin(a)), 2)]
                          for a, r in zip(angles[hit], r_hit[hit])]
        self.stats['integrated'] += 1
        self.stats['skipped'] = ''

    def match(self, pts, center):
        """Scan-to-map matching: refine the correction so the points fit the map."""
        if pts.shape[1] < 30:
            return
        field = self.likelihood_field()
        if field is None:
            return
        if pts.shape[1] > 400:
            pts = pts[:, np.random.default_rng().choice(pts.shape[1], 400, replace=False)]
        rel = pts - center[:, None]
        best = (-1.0, 0.0, 0.0, 0.0)
        base = None
        with self.lock:
            cx0, cy0, cyaw0 = float(self.corr_xy[0]), float(self.corr_xy[1]), self.corr_yaw
        s_xy, s_yaw, w = self.prior
        prior_xy = w * ((cx0 + self.m_dx) ** 2 + (cy0 + self.m_dy) ** 2) / s_xy ** 2
        for dyaw in self.m_dyaw:
            c, s = math.cos(dyaw), math.sin(dyaw)
            rx = c * rel[0] - s * rel[1] + center[0]
            ry = s * rel[0] + c * rel[1] + center[1]
            ix = np.floor((rx[None, :] + self.m_dx[:, None] - self.origin) / self.res).astype(np.int32)
            iy = np.floor((ry[None, :] + self.m_dy[:, None] - self.origin) / self.res).astype(np.int32)
            inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
            vals = np.where(inside, field[np.clip(iy, 0, self.n - 1), np.clip(ix, 0, self.n - 1)], 0.0)
            # Prior: PX4's GPS-aided pose is good, so the total correction
            # should stay small. Without it the fit slides along a flat
            # wall, where any position along the wall fits equally well.
            score = vals.mean(axis=1) - prior_xy - w * ((cyaw0 + dyaw) / s_yaw) ** 2
            i = int(np.argmax(score))
            if score[i] > best[0]:
                best = (float(score[i]), float(self.m_dx[i]), float(self.m_dy[i]), float(dyaw))
            if abs(dyaw) < 1e-9:
                base = float(score[np.argmin(self.m_dx ** 2 + self.m_dy ** 2)])
        score, dx, dy, dyaw = best
        self.stats['match'] = round(score, 3)
        self.stats['match_points'] = int(pts.shape[1])
        if base is None or score < 0.3 or score < base + 0.03:
            return
        g = self.m_gain
        with self.lock:
            # Rotate about the camera, then shift: same as applying the offset
            # to the vehicle's heading and position.
            self.corr_yaw = wrap_angle(self.corr_yaw + g * dyaw)
            self.corr_xy += g * np.array([dx, dy])

    def likelihood_field(self):
        if self.field_dirty or self.field is None:
            occ = self.logodds > 0.8
            if occ.sum() < 150:
                return None  # map too young to localize against
            dist = distance_transform_edt(~occ) * self.res
            self.field = np.exp(-0.5 * (dist / self.m_sigma) ** 2).astype(np.float32)
            self.field_dirty = False
        return self.field

    def update_map(self, cam, angles, ranges):
        """Ray-cast the scan into the log-odds grid."""
        free_r = np.minimum(ranges, self.max_range) - 0.12
        step = self.res / 2
        n_steps = np.maximum((free_r / step).astype(np.int32), 0)
        total = int(n_steps.sum())
        if total:
            ray = np.repeat(np.arange(len(angles)), n_steps)
            k = np.arange(total) - np.repeat(np.cumsum(n_steps) - n_steps, n_steps)
            r = k * step
            fx = cam[0] + r * np.cos(angles[ray])
            fy = cam[1] + r * np.sin(angles[ray])
            free = self.cells(fx, fy)
        else:
            free = np.empty(0, np.int64)
        hit = ranges < self.max_range
        occ = self.cells(cam[0] + ranges[hit] * np.cos(angles[hit]), cam[1] + ranges[hit] * np.sin(angles[hit]))
        free = np.setdiff1d(np.unique(free), occ)
        lo = self.logodds.ravel()
        lo[free] = np.maximum(lo[free] - self.l_miss, self.l_min)
        occ = np.unique(occ)
        lo[occ] = np.minimum(lo[occ] + self.l_hit, self.l_max)
        self.field_dirty = True

    def cells(self, x, y):
        ix = np.floor((x - self.origin) / self.res).astype(np.int64)
        iy = np.floor((y - self.origin) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return iy[ok] * self.n + ix[ok]

    # ------------------------------------------------------------------ outputs
    def publish_map(self):
        lo = self.logodds
        grid = np.full(lo.shape, -1, np.int8)
        known = np.abs(lo) > 0.2
        grid[known] = np.round(100.0 / (1.0 + np.exp(-lo[known]))).astype(np.int8)
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = self.res
        msg.info.width = msg.info.height = self.n
        msg.info.origin.position.x = msg.info.origin.position.y = self.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', grid.tobytes())
        self.map_pub.publish(msg)

        with self.lock:
            cxy, cyaw = self.corr_xy.copy(), self.corr_yaw
        info = dict(self.stats)
        info.update({
            'correction': [round(float(cxy[0]), 3), round(float(cxy[1]), 3), round(math.degrees(cyaw), 2)],
            'mapped_m2': round(float(known.sum()) * self.res ** 2, 1),
            'occupied_cells': int((lo > 0.8).sum()),
            'scan': self.last_scan,
            'proc_ms': round(self.stats['proc_ms'], 1),
        })
        self.info_pub.publish(String(data=to_json(info)))


def main(args=None):
    rclpy.init(args=args)
    node = Slam()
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
