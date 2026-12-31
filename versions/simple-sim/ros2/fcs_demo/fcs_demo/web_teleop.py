"""Web teleoperation node for the PX4 + Gazebo quadcopter demo.

One ROS 2 node that

* subscribes to the JPEG camera images bridged from Gazebo
  (``/fpv/image/compressed`` and ``/overview/image/compressed``) and serves
  them to browsers as MJPEG streams,
* talks to PX4 over the uXRCE-DDS bridge (``/fmu/in/*`` and ``/fmu/out/*``):
  it streams offboard setpoints, sends arm / take-off / land / mode commands
  and reads back vehicle status and position,
* runs a small HTTP server (Python standard library only) that serves the
  browser UI in ``share/fcs_demo/web`` plus a JSON API used by that UI.

HTTP API
--------
GET  /                       browser UI
GET  /stream/fpv.mjpg        onboard (FPV) camera, MJPEG
GET  /stream/overview.mjpg   overhead camera, MJPEG
GET  /api/state              telemetry as JSON
POST /api/command            {"action": "takeoff" | "land" | "hold" | "arm" | "disarm" | "kill"}
POST /api/velocity           {"forward": f, "right": r, "up": u, "yaw": y}, each in [-1, 1],
                             body frame, scaled by the max_* parameters. Must be resent
                             at least every ``command_timeout`` seconds while moving.

Flight logic
------------
The OffboardControlMode heartbeat is streamed at 20 Hz from start-up, as PX4
requires before it accepts Offboard mode. Trajectory setpoints are sent only
while PX4 is in Offboard. While a velocity command is active the vehicle flies
in velocity mode, holding its altitude unless climbing or descending. When
the sticks are released it brakes, then locks the
position and heading it stopped at and holds them in position mode. Moving
the sticks while armed in another mode (Hold, Land) switches back to Offboard.
"""

import json
import math
import mimetypes
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLandDetected,
    VehicleLocalPosition,
    VehicleStatus,
)
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CompressedImage

NAN = float('nan')

# QoS that matches the PX4 uXRCE-DDS client.
PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

NAV_STATE_NAMES = {
    getattr(VehicleStatus, n): n[len('NAVIGATION_STATE_'):]
    for n in dir(VehicleStatus)
    if n.startswith('NAVIGATION_STATE_') and n != 'NAVIGATION_STATE_MAX'
}
VEHICLE_CMD_NAMES = {
    getattr(VehicleCommand, n): n[len('VEHICLE_CMD_'):]
    for n in dir(VehicleCommand)
    if n.startswith('VEHICLE_CMD_') and isinstance(getattr(VehicleCommand, n), int)
}
ACK_RESULT_NAMES = {
    0: 'accepted', 1: 'temporarily rejected', 2: 'denied', 3: 'unsupported',
    4: 'failed', 5: 'in progress', 6: 'cancelled',
}

# PX4 custom main/sub modes used with VEHICLE_CMD_DO_SET_MODE.
PX4_MAIN_MODE_AUTO = 4.0
PX4_MAIN_MODE_OFFBOARD = 6.0
PX4_AUTO_SUB_MODE_LOITER = 3.0
FORCE_DISARM_MAGIC = 21196.0


class CameraStream:
    """Latest JPEG frame of one camera, shared by all MJPEG clients.

    Frames arrive as sensor_msgs/CompressedImage from image_transport's
    "compressed" plugin (JPEG, encoded in C++ by the ros_gz_image bridge), so
    no per-frame image processing happens in Python. Raw ROS images over DDS
    were too large (~1 MB each) and arrived at a fraction of the camera rate.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self.last_stamp = 0.0

    def push(self, msg):
        data = bytes(msg.data)
        if 'jpeg' not in msg.format:  # e.g. PNG: re-encode as JPEG
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return
            data = buf.tobytes()
        with self._cond:
            self._jpeg = data
            self._seq += 1
            self.last_stamp = time.monotonic()
            self._cond.notify_all()

    def wait_jpeg(self, after_seq, timeout=1.0):
        """Block until a frame newer than ``after_seq`` exists; return (seq, jpeg)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after_seq, timeout):
                return after_seq, None
            return self._seq, self._jpeg


class WebTeleop(Node):
    def __init__(self):
        super().__init__('web_teleop')
        self.declare_parameter('http_host', '0.0.0.0')
        self.declare_parameter('http_port', 8080)
        self.declare_parameter('web_root', os.path.join(get_package_share_directory('fcs_demo'), 'web'))
        self.declare_parameter('takeoff_altitude', 2.0)    # m above the take-off point
        self.declare_parameter('max_altitude', 12.0)       # m above the take-off point
        self.declare_parameter('max_speed_xy', 3.0)        # m/s
        self.declare_parameter('max_speed_z', 1.5)         # m/s
        self.declare_parameter('max_yaw_rate', 90.0)       # deg/s
        self.declare_parameter('command_timeout', 0.5)     # s without /api/velocity -> stop

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.takeoff_alt = float(p('takeoff_altitude'))
        self.max_alt = float(p('max_altitude'))
        self.max_xy = float(p('max_speed_xy'))
        self.max_z = float(p('max_speed_z'))
        self.max_yaw_rate = math.radians(float(p('max_yaw_rate')))
        self.cmd_timeout = float(p('command_timeout'))
        self.web_root = p('web_root')

        self.lock = threading.Lock()
        self.status = None
        self.status_time = 0.0
        self.lpos = None
        self.landed = True
        self.ground_z = 0.0             # NED z of the last landed position
        self.vel_cmd = (0.0, 0.0, 0.0, 0.0)
        self.vel_cmd_time = 0.0
        self.hold = None                # (x, y, z, yaw) position-hold target, NED
        self.alt_hold = None            # NED z to hold while flying horizontally
        self.takeoff_until = 0.0        # keep the take-off target until this time
        self.last_offboard_request = 0.0
        self.pending_cmds = []
        self.sent_cmds = set()          # command ids we sent, to filter acks
        self.events = []                # recent messages for the UI log
        self.event_seq = 0

        self.cameras = {'fpv': CameraStream(), 'overview': CameraStream()}
        for name, cam in self.cameras.items():
            self.create_subscription(CompressedImage, f'/{name}/image/compressed', cam.push, qos_profile_sensor_data)

        # PX4 >= 1.16 appends a version suffix to versioned messages
        # (vehicle_status -> vehicle_status_v1); listen on both names.
        for topic in ('/fmu/out/vehicle_status', '/fmu/out/vehicle_status_v1'):
            self.create_subscription(VehicleStatus, topic, self.on_status, PX4_QOS)
        for topic in ('/fmu/out/vehicle_local_position', '/fmu/out/vehicle_local_position_v1'):
            self.create_subscription(VehicleLocalPosition, topic, self.on_local_position, PX4_QOS)
        self.create_subscription(VehicleLandDetected, '/fmu/out/vehicle_land_detected', self.on_land_detected, PX4_QOS)
        self.create_subscription(VehicleCommandAck, '/fmu/out/vehicle_command_ack', self.on_ack, PX4_QOS)

        self.ocm_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', PX4_QOS)
        self.sp_pub = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', PX4_QOS)
        self.cmd_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', PX4_QOS)

        self.create_timer(0.05, self.control_loop)
        self.log_event('info', 'Teleop node started, waiting for PX4...')

    # ------------------------------------------------------------------ PX4 input
    def on_status(self, msg):
        with self.lock:
            prev = self.status
            self.status = msg
            self.status_time = time.monotonic()
        if prev is None:
            self.log_event('info', 'Connected to PX4')
        elif prev.nav_state != msg.nav_state:
            self.log_event('info', f'Mode: {NAV_STATE_NAMES.get(msg.nav_state, msg.nav_state)}')
        if prev is not None and prev.arming_state != msg.arming_state:
            self.log_event('info', 'Armed' if self.is_armed(msg) else 'Disarmed')
        if prev is not None and msg.failsafe and not prev.failsafe:
            self.log_event('warn', 'PX4 failsafe triggered')

    def on_local_position(self, msg):
        with self.lock:
            self.lpos = msg

    def on_land_detected(self, msg):
        with self.lock:
            self.landed = bool(msg.landed)

    def on_ack(self, msg):
        if msg.command not in self.sent_cmds:
            return  # ack for a command PX4 or another client issued
        name = VEHICLE_CMD_NAMES.get(msg.command, str(msg.command))
        result = ACK_RESULT_NAMES.get(msg.result, str(msg.result))
        level = 'info' if msg.result in (0, 5) else 'warn'
        self.log_event(level, f'{name}: {result}')

    @staticmethod
    def is_armed(status):
        return status is not None and status.arming_state == VehicleStatus.ARMING_STATE_ARMED

    # ------------------------------------------------------------------ UI input
    def log_event(self, level, text):
        with self.lock:
            self.event_seq += 1
            self.events.append({'id': self.event_seq, 'level': level, 'text': text, 't': time.time()})
            del self.events[:-50]
        (self.get_logger().warning if level == 'warn' else self.get_logger().info)(text)

    def set_velocity(self, forward, right, up, yaw):
        clamp = lambda v: max(-1.0, min(1.0, float(v)))  # noqa: E731
        with self.lock:
            self.vel_cmd = (clamp(forward), clamp(right), clamp(up), clamp(yaw))
            self.vel_cmd_time = time.monotonic()

    def handle_action(self, action):
        with self.lock:
            status, lpos = self.status, self.lpos
        if status is None or lpos is None:
            return False, 'PX4 is not connected yet'
        if action == 'takeoff':
            if not (lpos.xy_valid and lpos.z_valid):
                return False, 'No position estimate yet (wait for EKF / GPS)'
            with self.lock:
                base_z = lpos.z if self.landed else self.ground_z
                self.hold = (lpos.x, lpos.y, base_z - self.takeoff_alt, lpos.heading)
                self.takeoff_until = time.monotonic() + 8.0
            self.queue_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, PX4_MAIN_MODE_OFFBOARD)
            if not self.is_armed(status):
                self.queue_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            return True, f'Taking off to {self.takeoff_alt:.1f} m'
        if action == 'land':
            self.queue_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            return True, 'Landing'
        if action == 'hold':
            self.queue_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, PX4_MAIN_MODE_AUTO, PX4_AUTO_SUB_MODE_LOITER)
            return True, 'Switching to Hold'
        if action == 'arm':
            self.queue_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            return True, 'Arming'
        if action == 'disarm':
            self.queue_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)
            return True, 'Disarming'
        if action == 'kill':
            self.queue_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0, FORCE_DISARM_MAGIC)
            return True, 'Emergency stop: force disarm'
        return False, f'Unknown action {action!r}'

    def queue_cmd(self, command, p1=0.0, p2=0.0, p3=0.0):
        with self.lock:
            self.pending_cmds.append((command, p1, p2, p3))

    def publish_cmd(self, command, p1=0.0, p2=0.0, p3=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.now_us()
        msg.command = int(command)
        msg.param1, msg.param2, msg.param3 = float(p1), float(p2), float(p3)
        msg.param4, msg.param5, msg.param6, msg.param7 = NAN, NAN, NAN, NAN
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.sent_cmds.add(msg.command)
        self.cmd_pub.publish(msg)

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    # ------------------------------------------------------------------ control loop
    def control_loop(self):
        now = time.monotonic()
        with self.lock:
            cmds, self.pending_cmds = self.pending_cmds, []
            status, lpos = self.status, self.lpos
            vel = self.vel_cmd if now - self.vel_cmd_time < self.cmd_timeout else (0.0, 0.0, 0.0, 0.0)
            landed = self.landed
        for c in cmds:
            self.publish_cmd(*c)
        if lpos is None or not (lpos.xy_valid and lpos.z_valid):
            return

        armed = self.is_armed(status)
        offboard = status is not None and status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        moving = any(abs(v) > 0.02 for v in vel)
        yaw_now = lpos.heading if math.isfinite(lpos.heading) else 0.0

        with self.lock:
            if landed and not armed:
                self.ground_z = lpos.z
            taking_off = now < self.takeoff_until
            climbing = abs(vel[2]) > 0.02
            if moving and armed:
                if self.hold is not None and self.alt_hold is None:
                    self.alt_hold = self.hold[2]
                self.hold = None
                self.takeoff_until = 0.0
                if climbing:
                    self.alt_hold = None
                elif self.alt_hold is None and abs(lpos.vz) < 0.2:
                    self.alt_hold = lpos.z  # stopped climbing: lock this altitude
                if not offboard and now - self.last_offboard_request > 1.0:
                    self.last_offboard_request = now
                    self.publish_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, PX4_MAIN_MODE_OFFBOARD)
            elif not offboard and not taking_off:
                # Not in control: keep the hold target on the vehicle so that
                # switching to Offboard later does not make it jump.
                self.hold = (lpos.x, lpos.y, lpos.z, yaw_now)
                self.alt_hold = None
            elif self.hold is None:
                # Sticks released: brake, then lock the position once slow.
                if math.hypot(lpos.vx, lpos.vy) < 0.25 and abs(lpos.vz) < 0.2:
                    z = self.alt_hold if self.alt_hold is not None else lpos.z
                    self.hold = (lpos.x, lpos.y, z, yaw_now)
            hold, alt_hold = self.hold, self.alt_hold

        ocm = OffboardControlMode()
        ocm.timestamp = self.now_us()
        sp = TrajectorySetpoint()
        sp.timestamp = ocm.timestamp
        sp.acceleration = [NAN, NAN, NAN]
        sp.jerk = [NAN, NAN, NAN]

        if hold is not None:
            ocm.position = True
            sp.position = [float(hold[0]), float(hold[1]), float(hold[2])]
            sp.velocity = [NAN, NAN, NAN]
            sp.yaw = float(hold[3])
            sp.yawspeed = NAN
        else:
            # Horizontal velocity from the sticks (body frame -> NED). Vertical:
            # climb-rate command while climbing, otherwise hold the altitude
            # (take-off height, or wherever the climb stopped).
            fwd, right, up, yaw = vel if moving else (0.0, 0.0, 0.0, 0.0)
            c, s = math.cos(yaw_now), math.sin(yaw_now)
            vn = (fwd * c - right * s) * self.max_xy
            ve = (fwd * s + right * c) * self.max_xy
            vd = -up * self.max_z
            altitude = self.ground_z - lpos.z
            if vd < 0 and altitude >= self.max_alt:
                vd = 0.0
            ocm.velocity = True
            if alt_hold is not None and not climbing:
                ocm.position = True
                sp.position = [NAN, NAN, float(alt_hold)]
                sp.velocity = [float(vn), float(ve), NAN]
            else:
                sp.position = [NAN, NAN, NAN]
                sp.velocity = [float(vn), float(ve), float(vd)]
            sp.yaw = NAN
            sp.yawspeed = float(yaw * self.max_yaw_rate)

        # The OffboardControlMode heartbeat is always sent: PX4 only accepts a
        # switch to Offboard while it is present. Trajectory setpoints are only
        # sent while in Offboard, because the DDS bridge writes them into the
        # same uORB topic PX4's own flight modes use (Land, Hold, ...), and the
        # two streams would fight each other.
        self.ocm_pub.publish(ocm)
        if offboard:
            self.sp_pub.publish(sp)

    # ------------------------------------------------------------------ state for UI
    def state_json(self):
        now = time.monotonic()
        with self.lock:
            st, lp, landed = self.status, self.lpos, self.landed
            events = list(self.events)
            hold = self.hold
            ground_z = self.ground_z
        connected = st is not None and now - self.status_time < 2.0
        out = {
            'connected': connected,
            'armed': self.is_armed(st),
            'mode': NAV_STATE_NAMES.get(st.nav_state, str(st.nav_state)) if st else None,
            'failsafe': bool(st.failsafe) if st else False,
            'preflight_ok': bool(st.pre_flight_checks_pass) if st else False,
            'landed': landed,
            'holding': hold is not None,
            'cameras': {k: (now - v.last_stamp < 2.0) for k, v in self.cameras.items()},
            'events': events,
            'limits': {'xy': self.max_xy, 'z': self.max_z, 'yaw_deg': math.degrees(self.max_yaw_rate)},
        }
        if lp is not None and lp.xy_valid and lp.z_valid:
            out['position'] = {'north': lp.x, 'east': lp.y, 'down': lp.z}
            out['altitude'] = ground_z - lp.z
            out['heading_deg'] = (math.degrees(lp.heading) + 360.0) % 360.0 if math.isfinite(lp.heading) else None
            out['ground_speed'] = math.hypot(lp.vx, lp.vy)
            out['climb_rate'] = -lp.vz
        return out


def make_handler(node):
    web_root = node.web_root

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _send(self, code, body, ctype='application/json'):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/api/state':
                return self._send(200, node.state_json())
            if path.startswith('/stream/') and path.endswith('.mjpg'):
                cam = node.cameras.get(path[len('/stream/'):-len('.mjpg')])
                if cam is None:
                    return self._send(404, {'error': 'unknown camera'})
                return self._stream(cam)
            rel = os.path.normpath('index.html' if path in ('', '/') else path.lstrip('/'))
            # Reject path traversal. (No realpath: with colcon --symlink-install
            # the installed files are symlinks into the source tree.)
            full = os.path.join(web_root, rel)
            if rel.startswith('..') or os.path.isabs(rel) or not os.path.isfile(full):
                return self._send(404, {'error': 'not found'})
            with open(full, 'rb') as f:
                data = f.read()
            ctype = mimetypes.guess_type(full)[0] or 'application/octet-stream'
            self._send(200, data, ctype)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(length) or b'{}')
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {'error': 'invalid JSON'})
            if path == '/api/velocity':
                node.set_velocity(body.get('forward', 0), body.get('right', 0), body.get('up', 0), body.get('yaw', 0))
                return self._send(200, {'ok': True})
            if path == '/api/command':
                ok, message = node.handle_action(str(body.get('action', '')))
                if ok:
                    node.log_event('info', message)
                return self._send(200 if ok else 409, {'ok': ok, 'message': message})
            self._send(404, {'error': 'not found'})

        def _stream(self, cam):
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            seq = 0
            try:
                while rclpy.ok():
                    seq, jpeg = cam.wait_jpeg(seq)
                    if jpeg is None:
                        continue
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

    return Handler


def main(args=None):
    rclpy.init(args=args)
    node = WebTeleop()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    host = node.get_parameter('http_host').value
    port = int(node.get_parameter('http_port').value)
    server = ThreadingHTTPServer((host, port), make_handler(node))
    server.daemon_threads = True
    node.get_logger().info(f'Web UI on http://{host}:{port}/  (open http://localhost:{port}/ on the host)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
