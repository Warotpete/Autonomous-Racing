import os
import numpy as np
import rclpy
from rclpy.node import Node
import scipy.sparse as sp
from scipy.optimize import minimize, LinearConstraint

from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


# =========================
# Tunable constants
# =========================

# Set True if running in simulator, False otherwise
SIMULATOR = True

# File paths
DATA_DIR = os.path.expanduser('~/sim_ws_project/src/Project_A1/data')
TRACK_PATH = os.path.join(DATA_DIR, 'track.npy')
RACELINE_PATH = os.path.join(DATA_DIR, 'raceline.npy')

# Number of waypoints after resampling
NUM_WAYPOINTS = 300

# Max allowed jump between consecutive points (filters bad data)
MAX_JUMP = 2.0  # metres

# Keep raceline this far away from each wall
BOUNDARY_MARGIN = 0.15  # metres

# Speed settings
USE_CURVATURE_SPEED = True  # slower in turns, faster on straights
RACELINE_SPEED = 2.0        # constant speed if curvature mode disabbled (m/s)
MIN_SPEED = 1.5             # minimum allowed speed (m/s)
MAX_SPEED = 4.0             # maximum allowed speed (m/s)
MAX_LAT_ACCEL = 6.0         # max lateral acceleration used for speed limit (m/s^2)

# Width sanity checks (filters bad LiDAR measurements)
MIN_WIDTH = 0.1
MAX_WIDTH = 3.0

# Lap detection (trim dataset to a single lap)
LAP_RETURN_RADIUS = 1.0
LAP_MIN_FRACTION = 0.5

# Spline smoothing (higher = smoother, less noisy)
SPLINE_SMOOTHING = 1.0

# QP weights
W_CENTER = 1e-3  # keep close to centerline
W_SEED = 0.08    # bias toward raceline-like seed

# Raceline shaping parameters (for min curvature and apexing)
LOOKAHEAD_POINTS = 50       # forward horizon
SEED_SETUP_GAIN = 0.3      # outside line bias before turn entry
SEED_APEX_GAIN = 0.75       # inside pull near corner apex
STRAIGHT_BIAS_GAIN = 0.08   # outside bias on straights
SEED_SMOOTH_PASSES = 100     # smoothing iterations

# Solver settings (max iteration, if solution not found, no
# more iterations allowed)
SOLVER_MAX_ITER = 500

# RViz marker update rate
MARKER_PERIOD = 1.0


class OptimizerNode(Node):
    """
    Computes a smooth raceline from a recorded track.

    Input:
        track.npy = [x_center, y_center, width_right, width_left]

    Pipeline:
        1) Load track
        2) Trim to one lap
        3) Remove bad width measurements
        4) Remove large jumps (bad points)
        5) Resample to fixed number of waypoints
        6) Reconstruct track boundaries
        7) Build a "raceline-like" seed
        8) Solve optimization (minimum curvature + constraints)
        9) Generate speed profile
        10) Save raceline.npy
    """

    def __init__(self):
        super().__init__('optimizer_node')

        self.simulator = SIMULATOR

        # Publisher for RViz visualization
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/raceline_markers',
            10
        )

        self.get_logger().info('OptimizerNode started — loading track data...')

        # --- Load track ---
        track = self.load_track()
        if track is None:
            return

        # --- Trim to one lap ---
        self.get_logger().info('Trimming to one lap...')
        track = self.trim_to_one_lap(track)
        self.get_logger().info(f'After lap trim: {len(track)} points')

        if len(track) < 4:
            self.get_logger().error('Too few points after lap trim.')
            return

        # --- Filter bad width measurements ---
        self.get_logger().info('Filtering outlier widths...')
        track = self.filter_outlier_widths(track)

        if len(track) < 4:
            self.get_logger().error('Too few points after width filtering.')
            return

        # --- Remove large jumps while keeping driving order ---
        self.get_logger().info('Filtering large jumps...')
        track_sorted = self.sort_track_rows(track, max_jump=MAX_JUMP)
        self.get_logger().info(f'Track rows retained: {len(track_sorted)} pts')

        if len(track_sorted) < 4:
            self.get_logger().error('Too few sorted track rows to optimize.')
            return

        # --- Resample track ---
        self.get_logger().info(f'Resampling to {NUM_WAYPOINTS} points...')
        centerline, width_right, width_left = self.resample_track(track_sorted, NUM_WAYPOINTS)

        # --- Build left/right walls ---
        self.get_logger().info('Reconstructing boundaries...')
        left_wall, right_wall = self.reconstruct_boundaries(
            centerline=centerline,
            width_right=width_right,
            width_left=width_left
        )

        # --- Optimize raceline ---
        self.get_logger().info('Running optimization...')
        raceline_xy = self.optimize_raceline(
            centerline=centerline,
            width_right=width_right,
            width_left=width_left,
            left_wall=left_wall,
            right_wall=right_wall,
            margin=BOUNDARY_MARGIN
        )

        # --- Build speed profile ---
        speeds = self.build_speed_profile(raceline_xy).reshape(-1, 1)
        raceline = np.hstack([raceline_xy, speeds])  # (N, 3)

        # --- Save result ---
        self.save_raceline(raceline)

        # Store for visualization
        self.raceline = raceline
        self.centerline = centerline
        self.left_wall = left_wall
        self.right_wall = right_wall

        # Publish markers
        self.publish_markers()

        if self.simulator:
            self.marker_timer = self.create_timer(MARKER_PERIOD, self.publish_markers)
            self.get_logger().info(
                'SIMULATOR mode - publishing markers. Press Ctrl+C to exit.'
            )
        else:
            self.get_logger().info('Hardware mode - raceline saved. Shutting down.')
            raise SystemExit

    # ------------------------------------------------------------------
    # Load track
    # ------------------------------------------------------------------

    def load_track(self):
        """
        Load track.npy and check format.
        """
        if not os.path.exists(TRACK_PATH):
            self.get_logger().error(f'Track file not found: {TRACK_PATH}')
            return None

        track = np.load(TRACK_PATH)

        if track.ndim != 2 or track.shape[1] < 4:
            self.get_logger().error(
                f'track.npy has wrong shape {track.shape}; expected (N, 4) '
                'with columns [x_center, y_center, width_right, width_left]'
            )
            return None

        self.get_logger().info(f'Loaded track: {track.shape}')
        return track[:, :4]

    # ------------------------------------------------------------------
    # Trim to one lap
    # ------------------------------------------------------------------

    def trim_to_one_lap(self, track: np.ndarray) -> np.ndarray:
        """
        Keep only the first lap by detecting when we return near the start.
        """
        n = len(track)
        start = track[0, :2]

        min_idx = max(1, int(LAP_MIN_FRACTION * n))

        dists = np.linalg.norm(track[min_idx:, :2] - start, axis=1)
        close = np.where(dists < LAP_RETURN_RADIUS)[0]

        if len(close) > 0:
            end_idx = min_idx + close[0] + 1
            self.get_logger().info(
                f'Lap return detected at index {end_idx}/{n} '
                f'(dist={dists[close[0]]:.3f} m from start)'
            )
            return track[:end_idx]

        self.get_logger().info(
            'No lap return detected — keeping all points. '
            '(Check LAP_RETURN_RADIUS if car completed more than one lap.)'
        )
        return track

    # ------------------------------------------------------------------
    # Width filtering
    # ------------------------------------------------------------------

    def filter_outlier_widths(self, track: np.ndarray) -> np.ndarray:
        """
        Remove points with unrealistic track widths.
        """
        wr = track[:, 2]
        wl = track[:, 3]

        good = (
            (wr > MIN_WIDTH) & (wr < MAX_WIDTH) &
            (wl > MIN_WIDTH) & (wl < MAX_WIDTH)
        )

        n_before = len(track)
        track_filtered = track[good]
        n_after = len(track_filtered)

        if n_after < n_before:
            self.get_logger().info(
                f'Width filter: kept {n_after}/{n_before} points '
                f'(removed {n_before - n_after} outliers)'
            )

        return track_filtered

    # ------------------------------------------------------------------
    # Remove large jumps
    # ------------------------------------------------------------------

    def sort_track_rows(self, track: np.ndarray, max_jump: float) -> np.ndarray:
        """
        Remove points that are too far from the previous one.
        Keeps original driving order.
        """
        if len(track) < 2:
            return track

        keep = [0]
        for i in range(1, len(track)):
            dist = np.linalg.norm(track[i, :2] - track[keep[-1], :2])
            if dist <= max_jump:
                keep.append(i)

        n_removed = len(track) - len(keep)
        if n_removed > 0:
            self.get_logger().info(
                f'Jump filter: kept {len(keep)}/{len(track)} points '
                f'(removed {n_removed} large-jump outliers, threshold={max_jump} m)'
            )

        return track[keep]

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def circular_convolve(x, kernel):
        """
        Apply circular convolution of x with kernel.
        """
        radius = len(kernel) // 2
        y = np.zeros_like(x, dtype=np.float64)
        for j, w in enumerate(kernel):
            shift = j - radius
            y += w * np.roll(x, -shift)
        return y

    @staticmethod
    def gaussian_kernel(radius, sigma):
        """
        Simple 1d Gaussian blur kernel.
        """
        xs = np.arange(-radius, radius + 1, dtype=np.float64)
        w = np.exp(-0.5 * (xs / sigma) ** 2)
        w /= np.sum(w)
        return w

    @staticmethod
    def compute_unit_tangents_and_normals(path_xy):
        """
        Compute tangent and normal vectors along a path.
        """
        prev_seg = path_xy - np.roll(path_xy, 1, axis=0)
        next_seg = np.roll(path_xy, -1, axis=0) - path_xy

        tangents = prev_seg + next_seg
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)

        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
        return tangents, normals

    @staticmethod
    def compute_signed_curvature(path_xy):
        """
        Estimate how sharply the path bends at each point (with direction).
        """
        p_prev = np.roll(path_xy, 1, axis=0)
        p_curr = path_xy
        p_next = np.roll(path_xy, -1, axis=0)

        a = p_curr - p_prev
        b = p_next - p_curr
        c = p_next - p_prev

        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        lc = np.linalg.norm(c, axis=1)

        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        denom = np.maximum(la * lb * lc, 1e-9)

        return 2.0 * cross / denom

    @staticmethod
    def normalize_strength(x, percentile=88.0):
        """
        Turn raw values into a 0-1 "strength" scale.
        """
        scale = np.percentile(np.abs(x), percentile)
        if scale < 1e-9:
            return np.zeros_like(x)
        y = np.abs(x) / scale
        return np.clip(y, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Resample track to fixed number of waypoints
    # ------------------------------------------------------------------

    def resample_track(self, track: np.ndarray, n: int):
        """
        Smooth and resample centerline to fixed number of points.
        Also interpolates widths along the track.
        """
        from scipy.interpolate import splprep, splev

        points = track[:, :2]
        width_right = track[:, 2]
        width_left = track[:, 3]

        # Remove duplicate consecutive centerline points
        diffs = np.diff(points, axis=0)
        mask = np.any(np.abs(diffs) > 1e-9, axis=1)

        points_u = np.vstack([points[:-1][mask], points[-1]])
        wr_u = np.hstack([width_right[:-1][mask], width_right[-1]])
        wl_u = np.hstack([width_left[:-1][mask], width_left[-1]])

        if len(points_u) < 4:
            self.get_logger().error('Too few unique points for spline fitting.')
            return points, width_right, width_left

        # Closed smoothing spline for centerline
        try:
            tck, _ = splprep(
                [points_u[:, 0], points_u[:, 1]],
                s=SPLINE_SMOOTHING,
                per=True,
                k=3
            )
            u_new = np.linspace(0, 1, n, endpoint=False)
            x_new, y_new = splev(u_new, tck)
            centerline = np.column_stack([x_new, y_new])
        except Exception as e:
            self.get_logger().error(f'Spline fitting failed: {e}')
            return points_u, wr_u, wl_u

        # Arc-length parameter for periodic interpolation of widths
        seg = np.linalg.norm(np.diff(points_u, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total_len = s[-1]

        if total_len < 1e-6:
            self.get_logger().error('Track length too small for interpolation.')
            return points_u, wr_u, wl_u

        # Periodic extension
        s_ext = np.concatenate([s, [total_len + np.linalg.norm(points_u[0] - points_u[-1])]])
        wr_ext = np.concatenate([wr_u, [wr_u[0]]])
        wl_ext = np.concatenate([wl_u, [wl_u[0]]])

        s_new = np.linspace(0.0, s_ext[-1], n, endpoint=False)

        wr_new = np.interp(s_new, s_ext, wr_ext)
        wl_new = np.interp(s_new, s_ext, wl_ext)

        return centerline, wr_new, wl_new

    # ------------------------------------------------------------------
    # Reconstruct boundaries from centerline + widths
    # ------------------------------------------------------------------

    def reconstruct_boundaries(
        self,
        centerline: np.ndarray,
        width_right: np.ndarray,
        width_left: np.ndarray
    ):
        """
        Build left/right walls from centerline and normals.
        """
        _, normals = self.compute_unit_tangents_and_normals(centerline)
        left_wall = centerline + normals * width_left[:, np.newaxis]
        right_wall = centerline - normals * width_right[:, np.newaxis]
        return left_wall, right_wall

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------

    def build_seed_path(self, centerline, width_right, width_left, margin):
        """
        Build a soft target path that behaves more like a raceline:
        outside before corner, inside near apex, open on exit.
        """
        _, normals = self.compute_unit_tangents_and_normals(centerline)

        kappa_raw = self.compute_signed_curvature(centerline)
        kappa_smooth = self.circular_convolve(
            kappa_raw,
            self.gaussian_kernel(radius=6, sigma=2.5)
        )

        kappa_future = self.circular_convolve(
            np.roll(kappa_smooth, -LOOKAHEAD_POINTS),
            self.gaussian_kernel(radius=8, sigma=3.5)
        )

        strength_now = self.normalize_strength(kappa_smooth)
        strength_future = self.normalize_strength(kappa_future)

        left_room = np.maximum(width_left - margin, 0.0)
        right_room = np.maximum(width_right - margin, 0.0)

        # Upcoming left turn -> set up on right
        # Upcoming right turn -> set up on left
        outside_setup = -np.sign(kappa_future) * np.where(
            kappa_future >= 0.0,
            right_room,
            left_room
        ) * (SEED_SETUP_GAIN * strength_future)

        # Move toward inside near apex
        inside_apex = np.sign(kappa_smooth) * np.where(
            kappa_smooth >= 0.0,
            left_room,
            right_room
        ) * (SEED_APEX_GAIN * strength_now)

        # Extra outside bias on straights leading into a turn
        straight_factor = np.clip(1.0 - strength_now, 0.0, 1.0)
        straight_bias = -np.sign(kappa_future) * np.where(
            kappa_future >= 0.0,
            right_room,
            left_room
        ) * (STRAIGHT_BIAS_GAIN * strength_future * straight_factor)

        alpha_seed = outside_setup + inside_apex + straight_bias
        alpha_seed = np.clip(alpha_seed, -right_room, left_room)

        for _ in range(SEED_SMOOTH_PASSES):
            alpha_seed = (
                0.50 * alpha_seed
                + 0.25 * np.roll(alpha_seed, 1)
                + 0.25 * np.roll(alpha_seed, -1)
            )
            alpha_seed = np.clip(alpha_seed, -right_room, left_room)

        seed_path = centerline + alpha_seed[:, np.newaxis] * normals
        return seed_path, alpha_seed, normals

    # ------------------------------------------------------------------
    # Minimum-curvature QP via scipy trust-constr
    # ------------------------------------------------------------------

    def optimize_raceline(
        self,
        centerline: np.ndarray,
        width_right: np.ndarray,
        width_left: np.ndarray,
        left_wall: np.ndarray,
        right_wall: np.ndarray,
        margin: float
    ) -> np.ndarray:
        """
        Minimum-curvature QP with corridor constraints, plus a soft bias toward
        a raceline-like outside-inside-outside seed path.
        """
        n = len(centerline)

        # --------------------------------------------------------------
        # Build seed target path
        # --------------------------------------------------------------
        seed_path, alpha_seed, _ = self.build_seed_path(
            centerline=centerline,
            width_right=width_right,
            width_left=width_left,
            margin=margin
        )

        self.get_logger().info(
            'Seed offset stats: min=%.3f m, max=%.3f m, mean|alpha|=%.3f m'
            % (
                float(np.min(alpha_seed)),
                float(np.max(alpha_seed)),
                float(np.mean(np.abs(alpha_seed)))
            )
        )

        # --------------------------------------------------------------
        # Build second-difference matrix D (periodic)
        # --------------------------------------------------------------
        rows_d, cols_d, vals_d = [], [], []
        for i in range(n):
            im1 = (i - 1) % n
            ip1 = (i + 1) % n
            rows_d += [i, i, i]
            cols_d += [im1, i, ip1]
            vals_d += [1.0, -2.0, 1.0]
        D = sp.csc_matrix((vals_d, (rows_d, cols_d)), shape=(n, n))

        DtD = D.T @ D

        # --------------------------------------------------------------
        # Objective:
        #   - smooth / minimum-curvature-style
        #   - small pull to centerline
        #   - soft pull to seed path
        # --------------------------------------------------------------
        P_block = sp.block_diag([DtD, DtD], format='csc')

        P_full = (
            2.0 * P_block
            + 2.0 * W_CENTER * sp.eye(2 * n, format='csc')
            + 2.0 * W_SEED   * sp.eye(2 * n, format='csc')
        ).toarray()

        target = np.concatenate([
            W_CENTER * centerline[:, 0] + W_SEED * seed_path[:, 0],
            W_CENTER * centerline[:, 1] + W_SEED * seed_path[:, 1],
        ])

        q = -2.0 * target

        # --------------------------------------------------------------
        # Corridor constraints
        # --------------------------------------------------------------
        A_rows, A_cols, A_vals = [], [], []
        lb = np.zeros(n)
        ub = np.zeros(n)

        for i in range(n):
            v = left_wall[i] - right_wall[i]
            v_norm = np.linalg.norm(v)
            if v_norm < 1e-9:
                nvec = np.array([0.0, 0.0])
            else:
                nvec = v / v_norm

            A_rows += [i, i]
            A_cols += [i, n + i]
            A_vals += [float(nvec[0]), float(nvec[1])]

            lb[i] = (
                nvec[0] * right_wall[i, 0]
                + nvec[1] * right_wall[i, 1]
                + margin
            )
            ub[i] = (
                nvec[0] * left_wall[i, 0]
                + nvec[1] * left_wall[i, 1]
                - margin
            )

            if lb[i] > ub[i]:
                mid = 0.5 * (lb[i] + ub[i])
                lb[i] = mid
                ub[i] = mid

        A = sp.csc_matrix((A_vals, (A_rows, A_cols)), shape=(n, 2 * n)).toarray()
        constraint = LinearConstraint(A, lb, ub)

        # Initial guess: seed path
        z0 = np.concatenate([seed_path[:, 0], seed_path[:, 1]])

        def objective(z):
            return 0.5 * z @ P_full @ z + q @ z

        def gradient(z):
            return P_full @ z + q

        def hessian(z):
            return P_full

        self.get_logger().info(
            f'Running trust-constr: {2 * n} variables, {n} corridor constraints...'
        )

        result = minimize(
            objective,
            z0,
            method='trust-constr',
            jac=gradient,
            hess=hessian,
            constraints=[constraint],
            options={
                'maxiter': SOLVER_MAX_ITER,
                'verbose': 0,
                'gtol': 1e-6,
            }
        )

        if result.success or result.status in (1, 2):
            self.get_logger().info(
                f'Optimizer converged: {result.message} ({result.nit} iterations)'
            )
        else:
            self.get_logger().warn(
                f'Optimizer did not fully converge: {result.message}. Using best iterate.'
            )

        x_opt = result.x[:n]
        y_opt = result.x[n:]

        return np.column_stack([x_opt, y_opt])

    # ------------------------------------------------------------------
    # Speed profile
    # ------------------------------------------------------------------

    def build_speed_profile(self, raceline_xy: np.ndarray) -> np.ndarray:
        """
        Compute speed based on curvature (slow in turns).
        """
        if not USE_CURVATURE_SPEED:
            return np.full((len(raceline_xy),), RACELINE_SPEED, dtype=np.float64)

        kappa = np.abs(self.compute_signed_curvature(raceline_xy))
        speeds = np.sqrt(MAX_LAT_ACCEL / np.maximum(kappa, 1e-4))
        speeds = np.clip(speeds, MIN_SPEED, MAX_SPEED)

        for _ in range(25):
            speeds = 0.6 * speeds + 0.2 * np.roll(speeds, 1) + 0.2 * np.roll(speeds, -1)
            speeds = np.clip(speeds, MIN_SPEED, MAX_SPEED)

        return speeds

    # ------------------------------------------------------------------
    # Save raceline
    # ------------------------------------------------------------------

    def save_raceline(self, raceline: np.ndarray) -> None:
        """
        Save raceline to file.
        """
        np.save(RACELINE_PATH, raceline)
        self.get_logger().info(
            f'Saved raceline.npy ({raceline.shape[0]} waypoints) --> {RACELINE_PATH}'
        )

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def publish_markers(self) -> None:
        """
        Publish raceline, centerline, and walls to RViz.
        """
        marker_array = MarkerArray()

        # Raceline — blue line strip
        if hasattr(self, 'raceline'):
            marker_array.markers.append(
                self._make_line_marker(
                    points=self.raceline[:, :2],
                    marker_id=0,
                    r=0.0, g=0.5, b=1.0,
                    ns='raceline',
                    scale=0.15
                )
            )

        # Centerline — yellow line strip
        if hasattr(self, 'centerline'):
            marker_array.markers.append(
                self._make_line_marker(
                    points=self.centerline,
                    marker_id=1,
                    r=1.0, g=1.0, b=0.0,
                    ns='centerline',
                    scale=0.08
                )
            )

        # Left wall — green points
        if hasattr(self, 'left_wall'):
            marker_array.markers.append(
                self._make_point_marker(
                    points=self.left_wall,
                    marker_id=2,
                    r=0.0, g=1.0, b=0.0,
                    ns='left_wall'
                )
            )

        # Right wall — red points
        if hasattr(self, 'right_wall'):
            marker_array.markers.append(
                self._make_point_marker(
                    points=self.right_wall,
                    marker_id=3,
                    r=1.0, g=0.0, b=0.0,
                    ns='right_wall'
                )
            )

        self.marker_pub.publish(marker_array)

    def _make_line_marker(
        self,
        points: np.ndarray,
        marker_id: int,
        r: float, g: float, b: float,
        ns: str,
        scale: float = 0.05
    ) -> Marker:
        """
        Publish RViz line markers.
        """
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = scale
        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = 1.0

        for pt in points:
            p = Point()
            p.x = float(pt[0])
            p.y = float(pt[1])
            p.z = 0.0
            marker.points.append(p)

        # Close the loop
        p = Point()
        p.x = float(points[0][0])
        p.y = float(points[0][1])
        p.z = 0.0
        marker.points.append(p)

        return marker

    def _make_point_marker(
        self,
        points: np.ndarray,
        marker_id: int,
        r: float, g: float, b: float,
        ns: str
    ) -> Marker:
        """
        Helper to create a RViz POINTS marker from a list of (x, y) points.
        """
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = 1.0

        for pt in points:
            p = Point()
            p.x = float(pt[0])
            p.y = float(pt[1])
            p.z = 0.0
            marker.points.append(p)

        return marker


def main(args=None):
    rclpy.init(args=args)
    node = OptimizerNode()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
