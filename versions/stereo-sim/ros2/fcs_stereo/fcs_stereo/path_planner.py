"""Path-planning node: frontier exploration and return-to-home on the SLAM map.

Inputs
------
/slam/map       nav_msgs/OccupancyGrid from the slam node
/slam/pose      geometry_msgs/PoseStamped, vehicle pose in the map
/nav/command    std_msgs/String: "explore" | "home" | "stop"
/nav/blocked    std_msgs/String from obstacle_avoidance: the path ahead is
                blocked (reason as text); triggers an immediate re-plan

Outputs
-------
/nav/path       nav_msgs/Path in the map frame (latched). Waypoints to fly
                through; the orientation of the last pose is the heading to
                face on arrival. A single pose means "turn on the spot".
                An empty path means "hold position".
/nav/status     std_msgs/String, JSON: mode, state, goal, frontiers, ...

Planning grid
-------------
The 0.1 m SLAM map is reduced to 0.2 m cells. Every cell gets a traversal
cost from its distance d to the nearest occupied cell:

  d < robot_radius                       lethal (the vehicle would touch it)
  robot_radius <= d < inflation_radius   expensive (strongly avoided)
  inflation_radius <= d < clearance      slightly more expensive
  further                                1 per metre

Unknown cells are impassable while exploring (only fly where the map has
seen free space) and cost ``unknown_cost`` per metre when going home.

Explore: frontier-based exploration. A frontier is a free cell next to an
unknown one. Frontier cells are grouped into clusters; a Dijkstra search from
the vehicle gives the travel cost to each, and the target is the cheapest
cluster (bigger clusters get a bonus). On arrival the vehicle turns to face
the unknown side, which maps it; the target is then dropped. When no
reachable frontier is left, exploration is complete (re-checked every few
seconds, in case the map still changes). It starts with a full
turn on the spot, because the camera only sees 80 degrees.

Home: A* from the vehicle to the start point (map origin), re-planned every
``replan_period`` seconds on the latest map. On arrival the state becomes
"arrived" and the flight interface lands.

Paths are shortened by removing waypoints wherever a straight line keeps at
least the same clearance from obstacles.
"""

import heapq
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from scipy.ndimage import distance_transform_edt, label
from std_msgs.msg import String

from .nav_common import FREE_MAX, LATCHED_QOS, OCCUPIED_MIN, grid_from_msg, quat_to_yaw, to_json, wrap, yaw_to_quat

SQ2 = math.sqrt(2.0)


class PlanGrid:
    """Planning grid (coarse) built from one SLAM map message."""

    def __init__(self, msg, factor, robot_radius, inflation, clearance, infl_cost, clear_cost):
        data, res, ox, oy = grid_from_msg(msg)
        occ = data >= OCCUPIED_MIN
        free = (data >= 0) & (data <= FREE_MAX)
        dist = distance_transform_edt(~occ) * res if occ.any() else np.full(data.shape, 1e3)
        h, w = data.shape[0] // factor, data.shape[1] // factor
        blk = lambda a: a[:h * factor, :w * factor].reshape(h, factor, w, factor)  # noqa: E731
        self.res = res * factor
        self.ox, self.oy = ox, oy
        self.h, self.w = h, w
        self.occ = blk(occ).any(axis=(1, 3))
        self.dist = blk(dist).min(axis=(1, 3))
        self.free = (blk(free).sum(axis=(1, 3)) >= (factor * factor + 1) // 2) & ~self.occ
        self.unknown = ~self.occ & ~self.free
        self.lethal = self.dist < robot_radius
        d = self.dist
        self.cost = (1.0 + infl_cost * np.clip((inflation - d) / (inflation - robot_radius), 0, 1)
                     + clear_cost * np.clip((clearance - d) / (clearance - inflation), 0, 1))
        self.cost[self.lethal] = np.inf
        border = np.zeros_like(self.lethal)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        self.cost[border] = np.inf
        self.lethal |= border

    def cell(self, x, y):
        cx = int(math.floor((x - self.ox) / self.res))
        cy = int(math.floor((y - self.oy) / self.res))
        return min(max(cx, 0), self.w - 1), min(max(cy, 0), self.h - 1)

    def xy(self, cx, cy):
        return self.ox + (cx + 0.5) * self.res, self.oy + (cy + 0.5) * self.res


def search(cost, w, start, goal=None):
    """Dijkstra (goal None: whole grid) or A* (to goal) on a flat cost list.

    cost[i] is the cost per cell length of entering cell i (inf = blocked).
    Returns (g, parent): path cost from start [cells] and back-pointers.
    """
    inf = math.inf
    n = len(cost)
    g = [inf] * n
    parent = [-1] * n
    g[start] = 0.0
    offs = ((1, 1.0), (-1, 1.0), (w, 1.0), (-w, 1.0), (w + 1, SQ2), (w - 1, SQ2), (-w + 1, SQ2), (-w - 1, SQ2))
    if goal is not None:
        gx, gy = goal % w, goal // w
        hfun = lambda j: math.hypot(j % w - gx, j // w - gy)  # noqa: E731
    else:
        hfun = lambda j: 0.0  # noqa: E731
    heap = [(hfun(start), 0.0, start)]
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        _, gi, i = pop(heap)
        if gi > g[i]:
            continue
        if i == goal:
            break
        for o, sc in offs:
            j = i + o
            c = cost[j]
            if c == inf:
                continue
            ng = gi + sc * c
            if ng < g[j]:
                g[j] = ng
                parent[j] = i
                push(heap, (ng + hfun(j), ng, j))
    return g, parent


class PathPlanner(Node):
    def __init__(self):
        super().__init__('path_planner')
        dp = self.declare_parameter
        dp('plan_factor', 2)                # planning cell = this many map cells
        dp('robot_radius', 0.45)            # m, vehicle radius incl. propellers + margin
        dp('inflation_radius', 0.8)         # m
        dp('clearance_radius', 1.5)         # m
        dp('inflation_cost', 8.0)
        dp('clearance_cost', 1.0)
        dp('unknown_cost', 3.0)             # going home: cost factor through unknown space
        dp('goal_tolerance', 0.3)           # m
        dp('replan_period', 1.0)            # s
        dp('frontier_min_cells', 3)         # ignore smaller frontier clusters
        dp('blacklist_radius', 1.0)         # m around visited / failed explore targets
        dp('goal_timeout', 45.0)            # s to reach an explore target
        dp('home', [0.0, 0.0])              # m, map frame
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.factor = int(p('plan_factor'))
        self.rr, self.infl, self.clear = float(p('robot_radius')), float(p('inflation_radius')), float(p('clearance_radius'))
        self.infl_cost, self.clear_cost = float(p('inflation_cost')), float(p('clearance_cost'))
        self.unknown_cost = float(p('unknown_cost'))
        self.tol = float(p('goal_tolerance'))
        self.period = float(p('replan_period'))
        self.min_frontier = int(p('frontier_min_cells'))
        self.bl_radius = float(p('blacklist_radius'))
        self.goal_timeout = float(p('goal_timeout'))
        self.home = tuple(float(v) for v in p('home'))

        self.map_msg = None
        self.grid = None
        self.grid_stamp = None
        self.pose = None                    # (x, y, yaw)
        self.mode = 'idle'                  # idle | explore | home
        self.state = 'idle'
        self.message = 'Idle'
        self.goal = None                    # (x, y, final heading)
        self.goal_since = 0.0
        self.goal_blocks = 0
        self.blacklist = []
        self.frontiers = []
        self.spin = []                      # remaining headings of the initial turn
        self.path_xy = []
        self.force = False
        self.last_plan = 0.0
        self.plan_ms = 0.0
        self.arrived_at = None

        self.create_subscription(OccupancyGrid, '/slam/map', self.on_map, LATCHED_QOS)
        self.create_subscription(PoseStamped, '/slam/pose', self.on_pose, 10)
        self.create_subscription(String, '/nav/command', self.on_command, 10)
        self.create_subscription(String, '/nav/blocked', self.on_blocked, 10)
        self.path_pub = self.create_publisher(Path, '/nav/path', LATCHED_QOS)
        self.status_pub = self.create_publisher(String, '/nav/status', 10)
        self.create_timer(0.2, self.tick)
        self.create_timer(0.5, self.publish_status)
        self.publish_path([])

    # ------------------------------------------------------------------ inputs
    def on_map(self, msg):
        self.map_msg = msg

    def on_pose(self, msg):
        self.pose = (msg.pose.position.x, msg.pose.position.y, quat_to_yaw(msg.pose.orientation))

    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd == 'explore':
            self.mode, self.state = 'explore', 'scan'
            self.message = 'Exploring: looking around'
            self.goal, self.blacklist, self.spin = None, [], []
            if self.pose:
                self.spin = [wrap(self.pose[2] + math.radians(a)) for a in (120, 240, 359)]
        elif cmd == 'home':
            self.mode, self.state = 'home', 'planning'
            self.message = 'Going home'
            self.goal = (self.home[0], self.home[1], None)
            self.arrived_at = None
        elif cmd == 'stop':
            self.mode, self.state, self.message, self.goal = 'idle', 'idle', 'Idle', None
            self.publish_path([])
        else:
            self.get_logger().warning(f'unknown command {cmd!r}')
            return
        self.get_logger().info(f'command: {cmd}')
        self.force = True
        self.publish_status()

    def on_blocked(self, msg):
        if self.mode != 'idle':
            self.get_logger().info(f'path blocked ({msg.data}), re-planning')
            self.goal_blocks += 1
            self.force = True

    # ------------------------------------------------------------------ state machine
    def tick(self):
        if self.mode == 'idle' or self.pose is None:
            return
        x, y, yaw = self.pose
        now = time.monotonic()
        if self.mode == 'explore' and self.state == 'scan':
            if not self.spin:
                self.spin = [wrap(yaw + math.radians(a)) for a in (120, 240, 359)]
            if abs(wrap(yaw - self.spin[0])) < math.radians(12):
                self.spin.pop(0)
                if not self.spin:
                    self.state, self.force = 'search', True
                    return
            self.publish_path([(x, y, self.spin[0])])
            return

        if self.mode == 'home':
            if math.hypot(x - self.home[0], y - self.home[1]) < self.tol:
                if self.state != 'arrived':
                    self.state, self.message = 'arrived', 'Arrived home: landing'
                    self.publish_path([])
                    self.publish_status()
                return
            if self.state == 'arrived':  # drifted off before landing: re-plan
                self.state = 'planning'
        elif self.mode == 'explore' and self.state == 'complete':
            # Keep checking: the map can still change (e.g. a doorway that
            # looked blocked from far away turns out to be open).
            if now - self.last_plan < 3.0:
                return
            self.force = True
        elif self.mode == 'explore' and self.goal is not None:
            gx, gy, gyaw = self.goal
            at_goal = math.hypot(x - gx, y - gy) < 2 * self.tol
            faced = gyaw is None or abs(wrap(yaw - gyaw)) < math.radians(20)
            if at_goal and faced:
                self.arrived_at = self.arrived_at or now
                if now - self.arrived_at > 2.5:  # let the map catch up with the new view
                    self.drop_goal('reached')
            elif now - self.goal_since > self.goal_timeout or self.goal_blocks >= 4:
                self.drop_goal('timed out' if self.goal_blocks < 4 else 'blocked')

        if self.force or now - self.last_plan >= self.period:
            self.force = False
            self.last_plan = now
            t0 = time.perf_counter()
            try:
                self.plan()
            except Exception as e:
                self.get_logger().error(f'planning failed: {e}')
            self.plan_ms = (time.perf_counter() - t0) * 1000

    def drop_goal(self, why):
        gx, gy, _ = self.goal
        self.blacklist.append((gx, gy))
        self.get_logger().info(f'explore target ({gx:.1f}, {gy:.1f}) {why}')
        self.goal, self.arrived_at = None, None
        self.force = True

    def build_grid(self):
        if self.map_msg is None:
            return None
        if self.grid is None or self.grid_stamp != self.map_msg.header.stamp:
            self.grid = PlanGrid(self.map_msg, self.factor, self.rr, self.infl, self.clear,
                                 self.infl_cost, self.clear_cost)
            self.grid_stamp = self.map_msg.header.stamp
        return self.grid

    def plan(self):
        grid = self.build_grid()
        if grid is None:
            self.message = 'Waiting for the SLAM map'
            return
        x, y, yaw = self.pose
        start = self.start_cell(grid, x, y)
        if start is None:
            self.message = 'Too close to an obstacle to plan'
            self.publish_path([])
            return
        if self.mode == 'explore':
            self.plan_explore(grid, start)
        else:
            self.plan_home(grid, start)

    def start_cell(self, grid, x, y):
        """Vehicle cell, or the nearest non-lethal cell within 1 m of it."""
        cx, cy = grid.cell(x, y)
        if not grid.lethal[cy, cx]:
            return cx, cy
        r = int(math.ceil(1.0 / grid.res))
        best = None
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < grid.w and 0 <= ny < grid.h and not grid.lethal[ny, nx]:
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, nx, ny)
        return None if best is None else (best[1], best[2])

    def plan_home(self, grid, start):
        cost = grid.cost.copy()
        cost[grid.unknown] *= self.unknown_cost
        goal = self.start_cell(grid, *self.home)
        if goal is None:
            self.message = 'Home is blocked'
            return
        flat = cost.ravel().tolist()
        s, g = start[1] * grid.w + start[0], goal[1] * grid.w + goal[0]
        gcost, parent = search(flat, grid.w, s, g)
        if math.isinf(gcost[g]):
            self.state, self.message = 'no_path', 'No path home found: holding'
            self.publish_path([])
            return
        cells = self.trace(parent, s, g, grid.w)
        pts = self.smooth(grid, cells, allow_unknown=True)
        self.state, self.message = 'flying', 'Going home'
        self.publish_path(self.to_path(grid, pts, None, exact_end=self.home))

    def plan_explore(self, grid, start):
        x, y, _ = self.pose
        cost = grid.cost.copy()
        # Only fly through space seen to be free, except right around the
        # vehicle (its own footprint is never in the camera's view).
        yy, xx = np.mgrid[0:grid.h, 0:grid.w]
        near = (xx - start[0]) ** 2 + (yy - start[1]) ** 2 <= (1.0 / grid.res) ** 2
        cost[grid.unknown & ~near] = np.inf
        s = start[1] * grid.w + start[0]
        g, parent = search(cost.ravel().tolist(), grid.w, s)
        g = np.array(g).reshape(grid.h, grid.w)

        # Frontier cells: reachable free cells with an unknown 4-neighbour.
        unk = grid.unknown
        nb = np.zeros_like(unk)
        nb[1:, :] |= unk[:-1, :]
        nb[:-1, :] |= unk[1:, :]
        nb[:, 1:] |= unk[:, :-1]
        nb[:, :-1] |= unk[:, 1:]
        frontier = grid.free & ~grid.lethal & nb & np.isfinite(g)
        for bx, by in self.blacklist:
            frontier &= (grid.ox + (xx + 0.5) * grid.res - bx) ** 2 + \
                        (grid.oy + (yy + 0.5) * grid.res - by) ** 2 > self.bl_radius ** 2
        labels, n = label(frontier, structure=np.ones((3, 3)))
        candidates = []
        for k in range(1, n + 1):
            cy, cx = np.nonzero(labels == k)
            if len(cx) < self.min_frontier:
                continue
            i = int(np.argmin(g[cy, cx]))
            dist_m = g[cy[i], cx[i]] * grid.res
            score = dist_m - 0.1 * min(len(cx), 30)
            candidates.append((score, int(cx[i]), int(cy[i]), len(cx)))
        candidates.sort()
        self.frontiers = [[round(v, 2) for v in grid.xy(cx, cy)] + [size] for _, cx, cy, size in candidates[:40]]
        if not candidates:
            if self.state != 'complete':
                self.state, self.message = 'complete', 'Exploration complete: press Go Home to return'
                self.goal = None
                self.publish_path([])
                self.get_logger().info('exploration complete')
            return

        best = candidates[0]
        # Keep the current target while it is still a frontier and not much
        # worse than the best one, so the vehicle does not dither.
        if self.goal is not None:
            gcx, gcy = grid.cell(self.goal[0], self.goal[1])
            for c in candidates:
                if abs(c[1] - gcx) <= 3 and abs(c[2] - gcy) <= 3 and c[0] < best[0] + 2.0:
                    best = c
                    break
        _, cx, cy, _ = best
        gx, gy = grid.xy(cx, cy)
        # Face the unknown side on arrival.
        r = int(1.5 / grid.res)
        win = unk[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1]
        uy, ux = np.nonzero(win)
        if len(ux):
            heading = math.atan2(uy.mean() + max(cy - r, 0) - cy, ux.mean() + max(cx - r, 0) - cx)
        else:
            heading = math.atan2(gy - y, gx - x)
        if self.goal is None or math.hypot(self.goal[0] - gx, self.goal[1] - gy) > 0.5:
            self.goal_since = time.monotonic()
            self.goal_blocks = 0
            self.arrived_at = None
            self.get_logger().info(f'explore target ({gx:.1f}, {gy:.1f}), {len(candidates)} frontier clusters')
        self.goal = (gx, gy, heading)
        cells = self.trace(parent, s, cy * grid.w + cx, grid.w)
        pts = self.smooth(grid, cells, allow_unknown=False)
        self.state = 'flying'
        self.message = f'Exploring: {len(candidates)} frontier{"s" if len(candidates) != 1 else ""} left'
        self.publish_path(self.to_path(grid, pts, heading))

    # ------------------------------------------------------------------ path helpers
    @staticmethod
    def trace(parent, s, g, w):
        cells = [g]
        while cells[-1] != s:
            cells.append(parent[cells[-1]])
            if cells[-1] < 0:
                return []
        return [(c % w, c // w) for c in reversed(cells)]

    def smooth(self, grid, cells, allow_unknown):
        """Drop waypoints where a straight line keeps the clearance of the grid path."""
        if len(cells) <= 2:
            return cells
        out = [cells[0]]
        i = 0
        while i < len(cells) - 1:
            best = i + 1
            min_clear = grid.dist[cells[i + 1][1], cells[i + 1][0]]
            for j in range(i + 2, min(len(cells), i + 60)):
                min_clear = min(min_clear, grid.dist[cells[j][1], cells[j][0]])
                if self.line_ok(grid, cells[i], cells[j], min(min_clear, self.infl), allow_unknown):
                    best = j
                else:
                    break
            out.append(cells[best])
            i = best
        return out

    @staticmethod
    def line_ok(grid, a, b, min_clear, allow_unknown):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
        for k in range(n + 1):
            t = k / n
            cx = int(round(a[0] + (b[0] - a[0]) * t))
            cy = int(round(a[1] + (b[1] - a[1]) * t))
            if grid.lethal[cy, cx] or grid.dist[cy, cx] < min_clear - 1e-6:
                return False
            if not allow_unknown and grid.unknown[cy, cx]:
                return False
        return True

    def to_path(self, grid, cells, final_heading, exact_end=None):
        x, y, _ = self.pose
        pts = [(x, y)] + [grid.xy(cx, cy) for cx, cy in cells[1:]]
        if exact_end is not None:
            pts[-1] = exact_end
        out = []
        for k, (px, py) in enumerate(pts):
            if k + 1 < len(pts):
                yaw = math.atan2(pts[k + 1][1] - py, pts[k + 1][0] - px)
            elif final_heading is not None:
                yaw = final_heading
            else:
                yaw = out[-1][2] if out else self.pose[2]
            out.append((px, py, yaw))
        return out

    # ------------------------------------------------------------------ outputs
    def publish_path(self, pts):
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        for px, py, yaw in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(px), float(py)
            q = yaw_to_quat(yaw)
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
            msg.poses.append(ps)
        self.path_xy = [[round(float(px), 2), round(float(py), 2)] for px, py, _ in pts]
        self.path_pub.publish(msg)

    def publish_status(self):
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.path_xy, self.path_xy[1:]))
        st = {
            'mode': self.mode, 'state': self.state, 'message': self.message,
            'goal': [round(self.goal[0], 2), round(self.goal[1], 2)] if self.goal else None,
            'path_length': round(length, 1),
            'frontiers': self.frontiers if self.mode == 'explore' else [],
            'plan_ms': round(self.plan_ms, 1),
            'home': list(self.home),
        }
        self.status_pub.publish(String(data=to_json(st)))


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanner()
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
