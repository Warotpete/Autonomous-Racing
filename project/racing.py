import rclpy
import math
import os
import numpy as np
from rclpy.node import Node

from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


# =========================
# Tunable constants
# =========================

SIMULATOR = True

# Choose controller, True is MPC, False is Pure Pursuit
USE_MPC = False

# File paths
DATA_DIR      = os.path.expanduser('~/sim_ws_project/src/Project_A1/data')
RACELINE_PATH = os.path.join(DATA_DIR, 'raceline.npy')

# Both controllers use the same raceline (x, y, speed)
MPC_REFERENCE_PATH = RACELINE_PATH

# Pure Pursuit settings
LOOKAHEAD_DIST = 1.5    # how far ahead to track (m)
WHEELBASE      = 0.33   # car length (m)

# Steering limits
MAX_STEERING_ANGLE = 0.4  # radians

# MPC settings
MPC_HORIZON = 10
MPC_DT      = 1.0 / 20.0  # timestep (s)

# MPC limits (actual limits on the hardware)
MPC_MAX_ACCEL =  3.0
MPC_MAX_DECEL = -3.0
MPC_MAX_SPEED =  2.5
MPC_MIN_SPEED =  0.5

# Used if raceline speeds are flat
# Constants for curvature-based speeds
MPC_CURVATURE_GAIN = 1.8
MPC_CURVATURE_EPS = 0.05
MPC_SPEED_SMOOTH_WIN = 7

# MPC cost weights (higher = penalize more)
W_CTE    = 6.0   # cross-track error (how far we are from the path)
W_EPSI   = 3.5   # heading error (difference between car heading and path direction)
W_SPEED  = 1.2   # speed tracking error (difference from desired speed)
W_DELTA  = 0.4   # steering effort (penalize large steering angles)
W_ACCEL  = 0.08  # acceleration effort (penalize aggressive throttle/brake)
W_DDELTA = 1.5   # steering smoothness (penalize sudden steering changes)
W_DACCEL = 0.05  # acceleration smoothness (penalize jerky speed changes)

# Visualization
MARKER_PUBLISH_INTERVAL = 10

# Control loop rate
CONTROL_FREQUENCY = 20.0


class RacingNode(Node):
    """
    Racing Controller

    Subscribes to:
        /odom or /ego_racecar/odom

    Publishes to:
        /drive_req
        /pursuit_markers

    Runs either MPC or Pure Pursuit on a precomputed raceline.
    """

    def __init__(self):
        super().__init__('racing_node')

        self.simulator = SIMULATOR

        # Current vehicle state (updated from odom)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.speed = 0.0
        self.pose_initialised = False

        # Raceline data (x, y, speed)
        self.raceline = None
        self.num_waypoints = 0

        # Track nearest waypoint index
        self.nearest_idx = 0
        self.mpc_nearest_idx = 0

        # MPC memory (for warm start + smooth control)
        self.mpc_ref = None
        self.mpc_ref_headings = None
        self.mpc_ref_speeds = None
        self.mpc_prev_u = None
        self.mpc_prev_delta = 0.0
        self.mpc_prev_accel = 0.0

        # Bookkeeping
        self.step_count = 0
        self._index_initialised = False  # run full search once

        # Load raceline
        if not self._load_reference():
            self.get_logger().error('Reference failed to load -- aborting.')
            return

        # Subscribe to odometry
        odom_topic = '/ego_racecar/odom' if self.simulator else '/odom'
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odom_callback, 10
        )

        # Publishers
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, '/drive_req', 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, '/pursuit_markers', 10
        )

        # Main control loop
        self.control_timer = self.create_timer(
            1.0 / CONTROL_FREQUENCY, self.control_callback
        )

        controller = 'MPC (kinematic bicycle)' if USE_MPC else 'Pure Pursuit'
        self.get_logger().info(
            f'RacingNode ready | controller: {controller} | '
            f'odom: {odom_topic} | waypoints: {self.num_waypoints}'
        )

    # ------------------------------------------------------------------
    # Load raceline
    # ------------------------------------------------------------------

    def _load_reference(self) -> bool:
        """
        Load raceline.npy (x, y, speed).

        If speeds are all the same, generate a better profile based on curvature.
        """
        path = RACELINE_PATH

        # Make sure file exists
        if not os.path.exists(path):
            self.get_logger().error(
                f'raceline.npy not found: {path}\n'
                'Run optimizer_node first.'
            )
            return False

        raw = np.load(path)

        # Basic shape check
        if raw.ndim != 2 or raw.shape[1] < 3 or raw.shape[0] < 4:
            self.get_logger().error(
                f'Unexpected raceline shape: {raw.shape} (expected N x 3)'
            )
            return False

        xy = raw[:, :2]
        speeds = raw[:, 2].copy()

        # If speeds are flat, compute curvature-based speeds
        if np.ptp(speeds) < 0.01:
            self.get_logger().info(
                'Speed column is flat -- deriving curvature-based speed profile.'
            )
            speeds = self._curvature_speed_profile(xy)

        # Store raceline
        self.raceline      = np.column_stack([xy, speeds])
        self.num_waypoints = len(self.raceline)

        # MPC uses same reference
        self.mpc_ref = self.raceline
        self.mpc_ref_headings = self._compute_path_headings(xy)
        self.mpc_ref_speeds = speeds

        self.get_logger().info(
            f'Loaded raceline: {self.num_waypoints} pts | '
            f'speed range: {speeds.min():.1f} - {speeds.max():.1f} m/s'
        )
        return True

    # ------------------------------------------------------------------
    # Initial nearest index
    # ------------------------------------------------------------------

    def _initialise_index(self) -> None:
        """
        Run once after first odom:

        - Find closest waypoint to current position
        - Check if raceline direction matches car heading
        - Flip raceline if it's backwards
        """
        pos = np.array([self.x, self.y])
        dists = np.linalg.norm(self.raceline[:, :2] - pos, axis=1)
        best = int(np.argmin(dists))

        # Compare path direction to car heading
        nxt = (best + 1) % self.num_waypoints
        dx = self.raceline[nxt, 0] - self.raceline[best, 0]
        dy = self.raceline[nxt, 1] - self.raceline[best, 1]
        winding_yaw = math.atan2(dy, dx)

        diff = abs(self._wrap_angle(winding_yaw - self.yaw))

        # If pointing opposite direction, flip raceline
        if diff > math.pi / 2.0:
            self.get_logger().warn(
                f'Raceline winding is reversed relative to car heading '
                f'(diff={math.degrees(diff):.1f} deg) -- flipping raceline.'
            )
            self.raceline = self.raceline[::-1].copy()
            self.mpc_ref = self.raceline
            self.mpc_ref_headings = self.mpc_ref_headings[::-1].copy()
            self.mpc_ref_speeds = self.mpc_ref_speeds[::-1].copy()

            # Recompute nearest index
            dists = np.linalg.norm(self.raceline[:, :2] - pos, axis=1)
            best  = int(np.argmin(dists))

        self.nearest_idx     = best
        self.mpc_nearest_idx = best
        self._index_initialised = True

        self.get_logger().info(
            f'Index initialised: nearest waypoint = {best} '
            f'(dist = {dists[best]:.2f} m) | '
            f'winding {"OK" if diff <= math.pi / 2.0 else "FLIPPED"}'
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_path_headings(self, xy: np.ndarray) -> np.ndarray:
        """
        Estimate heading at each waypoint using neighbors.
        """
        n        = len(xy)
        headings = np.zeros(n)
        for i in range(n):
            prev        = xy[(i - 1) % n]
            nxt         = xy[(i + 1) % n]
            headings[i] = math.atan2(nxt[1] - prev[1], nxt[0] - prev[0])
        return headings

    def _curvature_speed_profile(self, xy: np.ndarray) -> np.ndarray:
        """
        Generate speeds based on curvature:
        - slower in tight turns
        - faster on straights
        """
        n = len(xy)
        kappas = np.zeros(n)

        for i in range(n):
            # Get previous, current, and next points (wrap around track)
            p0 = xy[(i - 1) % n]
            p1 = xy[i]
            p2 = xy[(i + 1) % n]

            # Side lengths of triangle formed by 3 points
            a = np.linalg.norm(p1 - p0)
            b = np.linalg.norm(p2 - p1)
            c = np.linalg.norm(p2 - p0)

            # Triangle area via cross product (estimates the curvature)
            cross = abs((p1[0]-p0[0])*(p2[1]-p0[1]) -
                        (p1[1]-p0[1])*(p2[0]-p0[0]))

            # Curvature formula (no divide-by-zero error)
            denom = a * b * c
            kappas[i] = (2.0 * cross / denom) if denom > 1e-9 else 0.0

        # Convert curvature to speed
        speeds = np.clip(
            MPC_CURVATURE_GAIN / (kappas + MPC_CURVATURE_EPS),
            MPC_MIN_SPEED, MPC_MAX_SPEED
        )

        # Smooth speeds a bit
        w = MPC_SPEED_SMOOTH_WIN
        kernel = np.ones(w) / float(w)
        padded = np.concatenate([speeds[-w:], speeds, speeds[:w]])
        smoothed = np.convolve(padded, kernel, mode='same')[w:-w]

        return np.clip(smoothed, MPC_MIN_SPEED, MPC_MAX_SPEED)

    # ------------------------------------------------------------------
    # Odometry
    # ------------------------------------------------------------------

    def odom_callback(self, msg: Odometry) -> None:
        """
        Update position, heading, and speed from odometry.
        """
        self.x     = msg.pose.pose.position.x
        self.y     = msg.pose.pose.position.y
        self.speed = msg.twist.twist.linear.x

        # Quaternion -> yaw
        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        self.yaw = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz)
        )

        self.pose_initialised = True

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def control_callback(self) -> None:
        """
        Runs every step:

        - Select controller
        - Compute steering + speed
        - Publish command
        """
        if not self.pose_initialised:
            return

        # Run full nearest-point search + winding check exactly once
        if not self._index_initialised:
            self._initialise_index()

        if USE_MPC:
            steering, target_speed = self.run_mpc()
        else:
            steering, target_speed = self.run_pure_pursuit()

        # Clamp steering
        steering = float(np.clip(steering, -MAX_STEERING_ANGLE, MAX_STEERING_ANGLE))

        # Publish drive command
        msg = AckermannDriveStamped()
        msg.drive.speed          = float(target_speed)
        msg.drive.steering_angle = steering
        self.drive_pub.publish(msg)

        # Occasionally publish markers
        self.step_count += 1
        if self.step_count % MARKER_PUBLISH_INTERVAL == 0:
            self.publish_markers()

    # ------------------------------------------------------------------
    # Pure Pursuit
    # ------------------------------------------------------------------

    def run_pure_pursuit(self):
        """
        Simple geometric controller:

        - Find nearest waypoint
        - Pick a lookahead point ahead of the car
        - Turn toward it
        """
        pos = np.array([self.x, self.y])

        # Search small window for nearest point
        best_dist = float('inf')
        best_idx  = self.nearest_idx

        for offset in range(60):
            idx  = (self.nearest_idx + offset) % self.num_waypoints
            dist = np.linalg.norm(self.raceline[idx, :2] - pos)
            if dist < best_dist:
                best_dist = dist
                best_idx  = idx

        self.nearest_idx = best_idx

        # Find lookahead point in front
        goal_idx = (self.nearest_idx + 1) % self.num_waypoints

        for offset in range(self.num_waypoints):
            idx  = (self.nearest_idx + offset) % self.num_waypoints
            dist = np.linalg.norm(self.raceline[idx, :2] - pos)

            if dist >= LOOKAHEAD_DIST:
                dx = self.raceline[idx, 0] - self.x
                dy = self.raceline[idx, 1] - self.y

                forward = math.cos(self.yaw) * dx + math.sin(self.yaw) * dy
                if forward > 0.0:
                    goal_idx = idx
                    break

        goal_world   = self.raceline[goal_idx, :2]
        target_speed = float(self.raceline[goal_idx, 2])

        # Convert goal to vehicle frame
        dx = goal_world[0] - self.x
        dy = goal_world[1] - self.y
        cos_yaw = math.cos(-self.yaw)
        sin_yaw = math.sin(-self.yaw)
        goal_x_veh =  cos_yaw * dx - sin_yaw * dy
        goal_y_veh =  sin_yaw * dx + cos_yaw * dy

        # Compute steering angle
        lookahead = math.sqrt(goal_x_veh**2 + goal_y_veh**2)
        if lookahead < 1e-6:
            return 0.0, target_speed

        alpha    = math.atan2(goal_y_veh, goal_x_veh)
        steering = math.atan2(2.0 * WHEELBASE * math.sin(alpha), lookahead)

        self.get_logger().debug(
            f'PP | nearest: {self.nearest_idx} | goal: {goal_idx} | '
            f'alpha: {math.degrees(alpha):.1f} deg | '
            f'steer: {math.degrees(steering):.1f} deg | '
            f'speed: {target_speed:.1f} m/s'
        )
        return steering, target_speed

    # ------------------------------------------------------------------
    # MPC
    # ------------------------------------------------------------------

    def run_mpc(self):
        """
        Model Predictive Control:

        - Predict future states over a horizon
        - Optimize steering + acceleration
        - Minimize tracking + smoothness cost
        """
        from scipy.optimize import minimize

        pos = np.array([self.x, self.y])
        n   = len(self.mpc_ref)

        # Incremental nearest search (only checks small forward window)
        # (faster than checking entire raceline everytime)
        best_dist = float('inf')
        best_idx  = self.mpc_nearest_idx

        for offset in range(60):
            idx  = (self.mpc_nearest_idx + offset) % n
            dist = np.linalg.norm(self.mpc_ref[idx, :2] - pos)
            if dist < best_dist:
                best_dist = dist
                best_idx  = idx

        self.mpc_nearest_idx = best_idx

        # Build reference trajectory
        ref = self._extract_mpc_ref_traj(
            self.mpc_nearest_idx, MPC_HORIZON
        )

        # Current state
        v0 = max(self.speed, MPC_MIN_SPEED)
        state0 = np.array([self.x, self.y, self.yaw, v0])

        # Warm start (reuse previous solution)
        if self.mpc_prev_u is not None:
            u0 = np.roll(self.mpc_prev_u, -2)
            u0[-2] = self.mpc_prev_u[-2]
            u0[-1] = self.mpc_prev_u[-1]
        else:
            u0 = np.zeros(2 * MPC_HORIZON)

        # Control bounds
        bounds = []
        for _ in range(MPC_HORIZON):
            bounds.append((-MAX_STEERING_ANGLE, MAX_STEERING_ANGLE))
            bounds.append((MPC_MAX_DECEL, MPC_MAX_ACCEL))

        # Solve optimization
        result = minimize(
            self._mpc_cost, u0,
            args=(state0, ref),
            method='SLSQP',
            bounds=bounds,
            options={'maxiter': 80, 'ftol': 1e-5}
        )

        # Extract optimized control sequence from solver output
        u_opt = result.x
        self.mpc_prev_u = u_opt

        # First control action in the sequence (applied now)
        delta_opt = float(u_opt[0]) # steering command
        accel_opt = float(u_opt[1]) # acceleration command

        # Record new actions
        self.mpc_prev_delta = delta_opt
        self.mpc_prev_accel = accel_opt

        # Convert accel to target speed
        target_speed = float(np.clip(
            state0[3] + accel_opt * MPC_DT,
            MPC_MIN_SPEED, MPC_MAX_SPEED
        ))

        self.get_logger().debug(
            f'MPC | nearest: {self.mpc_nearest_idx} | '
            f'delta: {math.degrees(delta_opt):.1f} deg | '
            f'a: {accel_opt:.2f} m/s^2 | '
            f'v_cmd: {target_speed:.2f} m/s | '
            f'cost: {result.fun:.3f} | ok: {result.success}'
        )
        return delta_opt, target_speed

    # ------------------------------------------------------------------
    # MPC internals
    # ------------------------------------------------------------------

    def _extract_mpc_ref_traj(self, start_idx: int, n_steps: int) -> np.ndarray:
        """
        Build a short reference trajectory starting from current index.
        """
        n = len(self.mpc_ref)
        ref = np.zeros((n_steps, 4))

        for k in range(n_steps):
            idx = (start_idx + k) % n
            ref[k, 0] = self.mpc_ref[idx, 0]
            ref[k, 1] = self.mpc_ref[idx, 1]
            ref[k, 2] = self.mpc_ref_headings[idx]
            ref[k, 3] = self.mpc_ref_speeds[idx]

        return ref

    def _mpc_cost(self, u, state0, ref):
        """
        Cost function:

        penalizes:
        - position error
        - heading error
        - speed error
        - large/sudden controls
        """
        cost       = 0.0
        state      = state0.copy()
        prev_delta = self.mpc_prev_delta
        prev_accel = self.mpc_prev_accel

        for k in range(MPC_HORIZON):
            delta_k = u[2 * k]
            accel_k = u[2 * k + 1]

            # Reference states
            x_ref, y_ref, psi_ref, v_ref = ref[k]

            # Position error relative to reference point
            dx = state[0] - x_ref
            dy = state[1] - y_ref

            # Errors (cross track, heading, speed)
            cte = -math.sin(psi_ref) * dx + math.cos(psi_ref) * dy
            epsi = self._wrap_angle(state[2] - psi_ref)
            ev = state[3] - v_ref

            # Apply penalties to errors
            cost += W_CTE * cte ** 2
            cost += W_EPSI * epsi ** 2
            cost += W_SPEED * ev ** 2
            cost += W_DELTA * delta_k ** 2
            cost += W_ACCEL * accel_k ** 2
            cost += W_DDELTA * (delta_k - prev_delta) ** 2
            cost += W_DACCEL * (accel_k - prev_accel) ** 2

            prev_delta = delta_k
            prev_accel = accel_k

            # Predict next state
            state = self._bicycle_step(state, delta_k, accel_k)

        return cost

    @staticmethod
    def _bicycle_step(state, delta, accel):
        """
        Simple kinematic bicycle model step.
        """
        x, y, psi, v = state

        v_next = float(np.clip(v + accel * MPC_DT, 0.0, MPC_MAX_SPEED))
        v_mid = 0.5 * (v + v_next)

        x_next = x + v_mid * math.cos(psi) * MPC_DT
        y_next = y + v_mid * math.sin(psi) * MPC_DT
        psi_next = psi + (v_mid / WHEELBASE) * math.tan(delta) * MPC_DT

        return np.array([x_next, y_next, psi_next, v_next])

    @staticmethod
    def _wrap_angle(angle):
        """
        Wrap angle to [-pi, pi].
        """
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    # ------------------------------------------------------------------
    # Visualization (RViz)
    # ------------------------------------------------------------------

    def publish_markers(self) -> None:
        """
        Publish raceline + controller markers for visualization.
        """
        if self.raceline is None:
            return

        marker_array = MarkerArray()
        pos = np.array([self.x, self.y])

        # Full raceline (cyan)
        marker_array.markers.append(
            self._make_line_marker(self.raceline[:, :2], 0,
                                   0.0, 1.0, 1.0, 'raceline', scale=0.08)
        )

        if USE_MPC:
            # Nearest waypoint - white sphere
            marker_array.markers.append(
                self._make_sphere_marker(
                    self.raceline[self.mpc_nearest_idx, :2],
                    1, 1.0, 1.0, 1.0, 'nearest_waypoint')
            )
            # MPC horizon - orange line
            n = self.num_waypoints
            horizon_pts = np.array([
                self.raceline[(self.mpc_nearest_idx + k) % n, :2]
                for k in range(MPC_HORIZON)
            ])

            marker_array.markers.append(
                self._make_line_marker(horizon_pts, 2,
                                       1.0, 0.5, 0.0, 'mpc_horizon', scale=0.06)
            )

        else:
            # Nearest waypoint - white sphere
            marker_array.markers.append(
                self._make_sphere_marker(
                    self.raceline[self.nearest_idx, :2],
                    1, 1.0, 1.0, 1.0, 'nearest_waypoint')
            )
            # Lookahead goal - yellow sphere
            goal_idx = (self.nearest_idx + 1) % self.num_waypoints

            for offset in range(self.num_waypoints):
                idx = (self.nearest_idx + offset) % self.num_waypoints
                dist = np.linalg.norm(self.raceline[idx, :2] - pos)

                if dist >= LOOKAHEAD_DIST:
                    dx = self.raceline[idx, 0] - self.x
                    dy = self.raceline[idx, 1] - self.y
                    forward = math.cos(self.yaw) * dx + math.sin(self.yaw) * dy
                    if forward > 0.0:
                        goal_idx = idx
                        break

            marker_array.markers.append(
                self._make_sphere_marker(
                    self.raceline[goal_idx, :2],
                    2, 1.0, 1.0, 0.0, 'lookahead_goal')
            )

        self.marker_pub.publish(marker_array)

    def _make_line_marker(self, points, marker_id, r, g, b, ns, scale=0.05):
        """
        Create a line strip marker.
        """
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp    = self.get_clock().now().to_msg()
        m.ns = ns; m.id = marker_id
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = scale
        m.color.r = r; m.color.g = g; m.color.b = b; m.color.a = 1.0
        for pt in points:
            p = Point(); p.x = float(pt[0]); p.y = float(pt[1]); p.z = 0.0
            m.points.append(p)

        # Close the loop
        p = Point()
        p.x = float(points[0][0]); p.y = float(points[0][1]); p.z = 0.0
        m.points.append(p)

        return m

    def _make_sphere_marker(self, point, marker_id, r, g, b, ns, scale=0.3):
        """
        Create a sphere marker.
        """
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp    = self.get_clock().now().to_msg()
        m.ns = ns; m.id = marker_id
        m.type = Marker.SPHERE; m.action = Marker.ADD
        m.pose.position.x = float(point[0])
        m.pose.position.y = float(point[1])
        m.pose.position.z = 0.0
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = scale
        m.color.r = r; m.color.g = g; m.color.b = b; m.color.a = 1.0
        return m


def main(args=None):
    rclpy.init(args=args)
    node = RacingNode()

    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

