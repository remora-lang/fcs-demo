"""Stereo depth perception node (OpenCV semi-global block matching).

Continuously turns the quadcopter's stereo camera pair into a depth map and
a summary of how far away things in front of the vehicle are.

Inputs
------
/stereo/left/image/compressed, /stereo/right/image/compressed
    sensor_msgs/CompressedImage from the Gazebo bridge. Left and right images
    rendered in the same simulation step share a timestamp; only such exact
    pairs are matched.
/fmu/out/vehicle_attitude, /fmu/out/vehicle_local_position (optional)
    PX4 roll/pitch and altitude, used to tell the floor apart from obstacles.

Outputs
-------
/stereo/depth                     sensor_msgs/Image, 32FC1, metres along the
                                  optical axis, NaN where unknown; left camera frame.
                                  Stamped with the ROS time the image pair arrived
                                  (Gazebo's own stamps are simulation time).
/stereo/depth/colormap/compressed sensor_msgs/CompressedImage (JPEG), depth
                                  colour-coded with TURBO: red = near, blue = far,
                                  black = unknown
/stereo/obstacle_grid             std_msgs/Float32MultiArray, rows x cols image
                                  sectors, nearest obstacle (not floor) depth per
                                  sector in metres, NaN = nothing seen
/stereo/forward_distance          std_msgs/Float32, forward distance to the
                                  nearest obstacle inside the flight corridor
                                  straight ahead, NaN = clear (up to max_depth)
/stereo/coverage                  std_msgs/Float32, fraction (0..1) of the central
                                  image window with valid depth. Low coverage means
                                  the view ahead could not be matched (too close,
                                  no texture), so "clear" cannot be trusted.

Pipeline per frame pair
-----------------------
1. JPEG decode, grey scale.
2. cv2.StereoSGBM.compute(left, right) -> disparity d (1/16 px fixed point),
   on images padded on the left so the full width gets depth. The simulated
   pair is already rectified (parallel cameras, identical intrinsics), so no
   rectification is needed. Objects closer than fx * baseline /
   num_disparities (0.36 m by default) cannot be measured.
3. depth Z = fx * baseline / d, with fx = (width / 2) / tan(hfov / 2).
4. Each pixel is back-projected to 3D and rotated into a gravity-aligned
   frame (camera tilt + vehicle roll/pitch). Points less than ``ground_margin``
   above the floor are treated as floor, not obstacles.
5. Clean-up: saturated disparities and structures thinner than ~5 px are
   discarded (false matches at sky edges and along repetitive lines).
6. Obstacle summaries: per-sector nearest depth, and the nearest obstacle
   inside a corridor as wide/high as the vehicle plus margin (from 0.15 m
   above to 0.40 m below the camera: the 2 m archway lintel does not block
   a vehicle flying at the 1.4 m cruise altitude, the 1.2 m low wall neither). A distance only
   counts once at least ``min_obstacle_pixels`` pixels agree on it.

Work runs in a background thread on the newest pair only, so a slow frame
never builds a backlog: the node always reports the latest view.
"""

import math
import threading
import time

import cv2
import numpy as np
import rclpy
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float32, Float32MultiArray, MultiArrayDimension

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


def stamp_key(msg):
    return (msg.header.stamp.sec, msg.header.stamp.nanosec)


class StereoDepth(Node):
    def __init__(self):
        super().__init__('stereo_depth')
        # Camera geometry: must match stereo-sim/models/x500_stereo/model.sdf.
        self.declare_parameter('baseline', 0.12)          # m
        self.declare_parameter('hfov', 1.4)               # rad
        self.declare_parameter('camera_tilt', 0.14)       # rad, nose-down mount angle
        self.declare_parameter('camera_height', 0.31)     # m above the floor when landed
        # SGBM tuning.
        self.declare_parameter('scale', 1.0)              # process at this fraction of full resolution
        self.declare_parameter('num_disparities', 128)    # multiple of 16; min depth = fx*B/num
        self.declare_parameter('block_size', 5)
        self.declare_parameter('uniqueness_ratio', 10)
        self.declare_parameter('speckle_window_size', 100)
        self.declare_parameter('speckle_range', 2)
        # Obstacle summaries.
        self.declare_parameter('max_depth', 20.0)         # m, ignore anything further
        self.declare_parameter('colormap_max_depth', 10.0)  # m, colour scale of the depth image
        self.declare_parameter('ground_margin', 0.25)     # m, points lower than this are floor
        self.declare_parameter('corridor_half_width', 0.6)   # m, vehicle half-width + margin
        self.declare_parameter('corridor_above', 0.15)    # m above the camera (vehicle top + margin)
        self.declare_parameter('corridor_below', 0.40)    # m below the camera (landing gear + margin)
        self.declare_parameter('min_obstacle_pixels', 200)  # pixels that must agree on a distance
        self.declare_parameter('grid_rows', 3)
        self.declare_parameter('grid_cols', 5)

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.baseline = float(p('baseline'))
        self.hfov = float(p('hfov'))
        self.tilt = float(p('camera_tilt'))
        self.cam_height_landed = float(p('camera_height'))
        self.scale = float(p('scale'))
        self.num_disp = int(p('num_disparities')) // 16 * 16
        self.max_depth = float(p('max_depth'))
        self.cmap_max = float(p('colormap_max_depth'))
        self.ground_margin = float(p('ground_margin'))
        self.corr_w = float(p('corridor_half_width'))
        self.corr_up = float(p('corridor_above'))
        self.corr_down = float(p('corridor_below'))
        self.rows, self.cols = int(p('grid_rows')), int(p('grid_cols'))
        self.min_px = int(p('min_obstacle_pixels'))
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bs = int(p('block_size'))
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=self.num_disp, blockSize=bs,
            P1=8 * bs * bs, P2=32 * bs * bs, disp12MaxDiff=1,
            uniquenessRatio=int(p('uniqueness_ratio')),
            speckleWindowSize=int(p('speckle_window_size')), speckleRange=int(p('speckle_range')),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

        self.lock = threading.Condition()
        self.left, self.right = {}, {}     # stamp -> msg, a few recent frames each
        self.pair = None                   # newest complete (left, right) pair
        self.attitude_q = None             # PX4 body FRD -> NED quaternion (w, x, y, z)
        self.altitude = None               # m, vehicle above the take-off point
        self.rays = None                   # cached per-pixel unit-depth rays
        self.frames = 0
        self.proc_ms = 0.0

        self.create_subscription(CompressedImage, '/stereo/left/image/compressed',
                                 lambda m: self.on_image(m, self.left), qos_profile_sensor_data)
        self.create_subscription(CompressedImage, '/stereo/right/image/compressed',
                                 lambda m: self.on_image(m, self.right), qos_profile_sensor_data)
        for t in ('/fmu/out/vehicle_attitude', '/fmu/out/vehicle_attitude_v1'):
            self.create_subscription(VehicleAttitude, t, self.on_attitude, PX4_QOS)
        for t in ('/fmu/out/vehicle_local_position', '/fmu/out/vehicle_local_position_v1'):
            self.create_subscription(VehicleLocalPosition, t, self.on_local_position, PX4_QOS)

        self.depth_pub = self.create_publisher(Image, '/stereo/depth', 2)
        self.cmap_pub = self.create_publisher(CompressedImage, '/stereo/depth/colormap/compressed', 2)
        self.grid_pub = self.create_publisher(Float32MultiArray, '/stereo/obstacle_grid', 5)
        self.fwd_pub = self.create_publisher(Float32, '/stereo/forward_distance', 5)
        self.cov_pub = self.create_publisher(Float32, '/stereo/coverage', 5)

        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()
        self.create_timer(5.0, self.report)
        fx = 320 / math.tan(self.hfov / 2)
        self.get_logger().info(
            f'SGBM: {self.num_disp} disparities, block {bs}, scale {self.scale}; baseline {self.baseline} m, '
            f'fx {fx:.1f} px (full res) -> depth range {fx * self.scale * self.baseline / self.num_disp:.2f}'
            f'..{self.max_depth:.0f} m')

    # ------------------------------------------------------------------ inputs
    def on_image(self, msg, store):
        with self.lock:
            store[stamp_key(msg)] = msg
            while len(store) > 4:
                del store[min(store)]
            common = set(self.left) & set(self.right)
            if common:
                k = max(common)
                self.pair = (self.left.pop(k), self.right.pop(k), self.get_clock().now().to_msg())
                for s in (self.left, self.right):  # drop anything older than the pair
                    for old in [x for x in s if x < k]:
                        del s[old]
                self.lock.notify()

    def on_attitude(self, msg):
        self.attitude_q = tuple(float(v) for v in msg.q)

    def on_local_position(self, msg):
        if msg.z_valid:
            self.altitude = -float(msg.z)

    # ------------------------------------------------------------------ processing
    def run(self):
        while rclpy.ok():
            with self.lock:
                self.lock.wait_for(lambda: self.pair is not None, timeout=1.0)
                pair, self.pair = self.pair, None
            if pair is None:
                continue
            try:
                t0 = time.perf_counter()
                self.process(*pair)
                self.proc_ms = 0.9 * self.proc_ms + 0.1 * (time.perf_counter() - t0) * 1000
                self.frames += 1
            except Exception as e:  # keep perceiving even if one frame is bad
                self.get_logger().error(f'stereo frame failed: {e}', throttle_duration_sec=5.0)

    def decode(self, msg):
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.scale != 1.0:
            img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return img

    def process(self, left_msg, right_msg, arrival):
        left, right = self.decode(left_msg), self.decode(right_msg)
        h, w = left.shape
        fx = (w / 2) / math.tan(self.hfov / 2)

        # Pad both images on the left by the search range, so pixels near the
        # left edge also get a full disparity search (otherwise the leftmost
        # num_disparities columns would have no depth at all).
        pad = self.num_disp
        lp = cv2.copyMakeBorder(left, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        rp = cv2.copyMakeBorder(right, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
        disp = self.sgbm.compute(lp, rp)[:, pad:].astype(np.float32) / 16.0
        # Saturated disparities (at the end of the search range) are almost
        # always mismatches, e.g. against featureless sky.
        valid = (disp > 0.5) & (disp < self.num_disp - 1)
        # Drop thin structures (< ~5 px wide): typically false matches along
        # object/sky boundaries or along repetitive lines. The grey-level
        # opening also catches thin "near" streaks that touch a real surface
        # (e.g. along the top edge of a wall against the sky).
        valid = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_OPEN, self.open_kernel).astype(bool)
        valid &= (disp - cv2.morphologyEx(disp, cv2.MORPH_OPEN, self.open_kernel)) < 1.0
        depth = np.full(disp.shape, np.nan, np.float32)
        depth[valid] = fx * self.baseline / disp[valid]
        depth[depth > self.max_depth] = np.nan

        # Gazebo stamps images with simulation time, but PX4 data arrives in
        # ROS (system) time. Stamp the results with the ROS time the image
        # pair arrived, so SLAM can look up the vehicle pose at that moment.
        header = left_msg.header
        header.stamp = arrival
        header.frame_id = 'stereo_left_optical'
        self.publish_depth(depth, header)
        self.publish_colormap(depth, header)
        self.publish_obstacles(depth, fx, header)

    def publish_depth(self, depth, header):
        msg = Image()
        msg.header = header
        msg.height, msg.width = depth.shape
        msg.encoding = '32FC1'
        msg.is_bigendian = 0
        msg.step = msg.width * 4
        msg.data = depth.tobytes()
        self.depth_pub.publish(msg)

    def publish_colormap(self, depth, header):
        norm = 1.0 - np.clip(np.nan_to_num(depth, nan=self.cmap_max) / self.cmap_max, 0, 1)
        vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[np.isnan(depth)] = 0
        ok, buf = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            msg = CompressedImage()
            msg.header = header
            msg.format = 'jpeg'
            msg.data = buf.tobytes()
            self.cmap_pub.publish(msg)

    def level_points(self, depth, fx):
        """3D points in a gravity-aligned, vehicle-heading frame: (forward, right, down) [m]."""
        h, w = depth.shape
        if self.rays is None or self.rays[0].shape != depth.shape:
            u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            # Optical frame (x right, y down, z forward) for unit depth.
            self.rays = ((u - (w - 1) / 2) / fx, (v - (h - 1) / 2) / fx)
        xr, yd = self.rays
        # Optical -> body FRD with the camera pitched down by `tilt`.
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        fwd = depth * (ct - yd * st)
        right = depth * xr
        down = depth * (st + yd * ct)
        # Body -> level frame: undo vehicle roll and pitch (not yaw).
        roll = pitch = 0.0
        if self.attitude_q is not None:
            qw, qx, qy, qz = self.attitude_q
            roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        # R = Ry(pitch) @ Rx(roll) applied to (fwd, right, down).
        right_l = right * cr - down * sr
        down_r = right * sr + down * cr
        fwd_l = fwd * cp + down_r * sp
        down_l = -fwd * sp + down_r * cp
        return fwd_l, right_l, down_l

    def publish_obstacles(self, depth, fx, header):
        fwd, right, down = self.level_points(depth, fx)
        known = ~np.isnan(depth)
        obstacle = known
        if self.altitude is not None:
            cam_height = max(self.altitude, 0.0) + self.cam_height_landed
            obstacle = known & (down < cam_height - self.ground_margin)  # above the floor

        # Per-sector nearest depth: the distance that at least `min_px` pixels
        # (or 5 % of the sector's obstacle pixels, if more) are closer than.
        # Robust to stray false matches.
        h, w = depth.shape
        grid = np.full((self.rows, self.cols), np.nan, np.float32)
        for r in range(self.rows):
            for c in range(self.cols):
                ys = slice(r * h // self.rows, (r + 1) * h // self.rows)
                xs = slice(c * w // self.cols, (c + 1) * w // self.cols)
                vals = depth[ys, xs][obstacle[ys, xs]]
                k = max(self.min_px, int(0.05 * vals.size))
                if vals.size >= k:
                    grid[r, c] = np.partition(vals, k - 1)[k - 1]
        g = Float32MultiArray()
        g.layout.dim = [MultiArrayDimension(label='rows', size=self.rows, stride=self.rows * self.cols),
                        MultiArrayDimension(label='cols', size=self.cols, stride=self.cols)]
        g.data = grid.ravel().tolist()
        self.grid_pub.publish(g)

        # Corridor straight ahead: what the vehicle would hit flying forward.
        corridor = (obstacle & (np.abs(right) < self.corr_w) & (down > -self.corr_up) & (down < self.corr_down)
                    & (fwd > 0))
        vals = fwd[corridor]
        k = self.min_px
        forward = float(np.partition(vals, k - 1)[k - 1]) if vals.size >= k else float('nan')
        self.fwd_pub.publish(Float32(data=forward))

        # Valid-depth coverage of the central window (middle 40 % x 40 %).
        # Sky has no depth, so an open view reads about 0.7-0.8; below ~0.4
        # most of the view ahead failed to match.
        cw = known[int(0.3 * h):int(0.7 * h), int(0.3 * w):int(0.7 * w)]
        self.cov_pub.publish(Float32(data=float(cw.mean())))

    def report(self):
        if self.frames:
            self.get_logger().info(f'{self.frames / 5.0:.1f} depth frames/s, {self.proc_ms:.0f} ms each')
        else:
            self.get_logger().info('waiting for stereo images...')
        self.frames = 0


def main(args=None):
    rclpy.init(args=args)
    node = StereoDepth()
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
