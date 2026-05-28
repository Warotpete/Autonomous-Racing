import rclpy
import math
import os
import numpy as np
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


# =========================
# Tunable constants
# =========================

# Set True if running in simulator, False otherwise
SIMULATOR = True

# LiDAR filtering limits (ignore anything too close or too far)
MIN_RANGE = 0.15
MAX_RANGE = 10.0

# Get points roughly perpendicular to the car (left and right walls).
# Search within a small window in case the ideal beam is noisy or invalid.
LEFT_TARGET_ANGLE = math.pi / 2.0
RIGHT_TARGET_ANGLE = -math.pi / 2.0
ANGLE_SEARCH_HALF_WINDOW = math.radians(20.0)

# Downsampling for centerline points (prevents overly dense
# maps that offer little to no performance benefit)
MIN_CENTERLINE_POINT_SPACING = 0.01     # in metres
MAX_TRACK_POINTS = 20000                # hard cap to avoid memory issues

# How often to publish RViz markers
MARKER_PUBLISH_INTERVAL = 5

# Output file locations
DATA_DIR = os.path.expanduser('~/sim_ws_project/src/Project_A1/data')
TRACK_PATH = os.path.join(DATA_DIR, 'track.npy')

# Optional debug outputs for boundaries
LEFT_BOUNDARY_PATH = os.path.join(DATA_DIR, 'left_boundary.npy')
RIGHT_BOUNDARY_PATH = os.path.join(DATA_DIR, 'right_boundary.npy')


class MappingNode(Node):
    """
    Builds a track map using a simple representation:
        - centerline points
        - distance to left wall
        - distance to right wall

    For each LiDAR scan:
        1) find a valid point on the left wall
        2) find a valid point on the right wall
        3) convert both points into world coordinates
        4) take their midpoint as the centerline
        5) compute distances to each wall (track width)
        6) store everything

    Final saved format (track.npy):
        [x_center, y_center, width_right, width_left]
    """

    def __init__(self):
        super().__init__('mapping_node')

        self.simulator = SIMULATOR

        # Current vehicle pose (updated from odometry)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.pose_initialised = False

        # Main track storage:
        # each entry = [x_center, y_center, width_right, width_left]
        self.track_points = []

        # Store raw boundary points for debugging/visualization
        self.left_boundary_points = []
        self.right_boundary_points = []

        # Grid used to avoid adding duplicate centerline points
        self.centerline_grid = {}

        self.scan_count = 0
        self.cap_warned = False

        # Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )

        odom_topic = '/ego_racecar/odom' if self.simulator else '/odom'
        self.odom_sub = self.create_subscription(
            Odometry,
            odom_topic,
            self.odom_callback,
            10
        )

        self.get_logger().info(
            'Press Ctrl+C to save and exit.'
        )

        # Publisher for RViz markers
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/wall_markers',
            10
        )

        # Ensure output directory exists
        os.makedirs(DATA_DIR, exist_ok=True)

        self.get_logger().info(
            f'MappingNode initialised | odom: {odom_topic} | saving to: {DATA_DIR}'
        )
        self.get_logger().info(
            'Track format: [x_center, y_center, width_right, width_left]'
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_new_centerline_point(self, x: float, y: float) -> bool:
        """
        Check if this centerline point is far enough from existing ones.

        Uses a simple grid to prevent adding points that are too close together.
        """
        col = int(math.floor(x / MIN_CENTERLINE_POINT_SPACING))
        row = int(math.floor(y / MIN_CENTERLINE_POINT_SPACING))

        # Check neighboring cells to avoid near-duplicates
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if (row + dr, col + dc) in self.centerline_grid:
                    return False

        # Mark this grid cell as occupied
        self.centerline_grid[(row, col)] = True
        return True

    def _transform_local_to_world(self, x_local: float, y_local: float):
        """
        Convert a point from the car (local) frame to the world frame.
        """
        cos_yaw = math.cos(self.yaw)
        sin_yaw = math.sin(self.yaw)

        x_world = cos_yaw * x_local - sin_yaw * y_local + self.x
        y_world = sin_yaw * x_local + cos_yaw * y_local + self.y
        return x_world, y_world

    def _find_best_point_near_angle(self, msg: LaserScan, target_angle: float):
        """
        Find the best LiDAR hit near a desired angle.

        Instead of relying on one exact beam, we:
        - search within a small angle window
        - pick the measurement closest to the target angle
        - ignore invalid or out-of-range readings

        Returns:
            (x_local, y_local, r, theta) or None if nothing valid found
        """
        best = None
        best_abs_err = float('inf')

        for i, r in enumerate(msg.ranges):
            # Skip invalid values
            if math.isinf(r) or math.isnan(r):
                continue
            if r < MIN_RANGE or r > MAX_RANGE:
                continue

            theta = msg.angle_min + i * msg.angle_increment
            abs_err = abs(theta - target_angle)

            # Ignore points outside our search window
            if abs_err > ANGLE_SEARCH_HALF_WINDOW:
                continue

            # Keep the closest angle match
            if abs_err < best_abs_err:
                x_local = r * math.cos(theta)
                y_local = r * math.sin(theta)
                best = (x_local, y_local, r, theta)
                best_abs_err = abs_err

        return best

    # ------------------------------------------------------------------
    # Odometry callback
    # ------------------------------------------------------------------

    def odom_callback(self, msg: Odometry) -> None:
        """
        Update vehicle position and heading from odometry.
        """
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        # Convert quaternion to yaw (heading angle)
        self.yaw = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz)
        )

        self.pose_initialised = True

    # ------------------------------------------------------------------
    # Scan callback
    # ------------------------------------------------------------------

    def scan_callback(self, msg: LaserScan) -> None:
        """
        Main mapping step:
        - extract left/right wall points
        - compute centerline
        - store track data
        """
        # Wait until we have a valid pose
        if not self.pose_initialised:
            return

        # Stop adding points if we've hit the cap
        if len(self.track_points) >= MAX_TRACK_POINTS:
            if not self.cap_warned:
                self.get_logger().warn(
                    f'Track point cap of {MAX_TRACK_POINTS} reached. '
                    'Dropping new points.'
                )
                self.cap_warned = True
            return

        # Find left wall point
        left_hit = self._find_best_point_near_angle(msg, LEFT_TARGET_ANGLE)

        # Find right wall point
        right_hit = self._find_best_point_near_angle(msg, RIGHT_TARGET_ANGLE)

        # Need both sides to define the track width
        if left_hit is None or right_hit is None:
            return

        left_x_local, left_y_local, _, _ = left_hit
        right_x_local, right_y_local, _, _ = right_hit

        # Convert both points into world frame
        left_x_world, left_y_world = self._transform_local_to_world(
            left_x_local, left_y_local
        )
        right_x_world, right_y_world = self._transform_local_to_world(
            right_x_local, right_y_local
        )

        # Midpoint between walls = centerline
        center_x = 0.5 * (left_x_world + right_x_world)
        center_y = 0.5 * (left_y_world + right_y_world)

        # Distances from centerline to each wall
        width_left = math.hypot(left_x_world - center_x, left_y_world - center_y)
        width_right = math.hypot(right_x_world - center_x, right_y_world - center_y)

        # Basic sanity check (ignore unrealistic values)
        if width_left < 0.05 or width_right < 0.05:
            return

        # Skip if this point is too close to an existing one
        if not self._is_new_centerline_point(center_x, center_y):
            return

        # Store results
        self.track_points.append([center_x, center_y, width_right, width_left])
        self.left_boundary_points.append([left_x_world, left_y_world])
        self.right_boundary_points.append([right_x_world, right_y_world])

        self.scan_count += 1

        # Occasionally publish markers for visualization
        if self.scan_count % MARKER_PUBLISH_INTERVAL == 0:
            self.publish_markers()
            self.get_logger().info(
                f'Mapped track pts: {len(self.track_points)} | '
                f'latest widths -> right: {width_right:.3f} m, left: {width_left:.3f} m'
            )

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------

    def save_track(self) -> None:
        """
        Save collected track and boundary data to disk.
        """
        if not self.track_points:
            self.get_logger().error(
                'No track points accumulated — NOT saving. '
                'Check /scan, odometry, and left/right LiDAR visibility.'
            )
            return

        track_arr = np.array(self.track_points, dtype=np.float64)
        left_arr = np.array(self.left_boundary_points, dtype=np.float64)
        right_arr = np.array(self.right_boundary_points, dtype=np.float64)

        np.save(TRACK_PATH, track_arr)
        np.save(LEFT_BOUNDARY_PATH, left_arr)
        np.save(RIGHT_BOUNDARY_PATH, right_arr)

        self.get_logger().info(
            f'Saved track.npy shape={track_arr.shape} -> {TRACK_PATH}\n'
            f'Saved left_boundary.npy shape={left_arr.shape} -> {LEFT_BOUNDARY_PATH}\n'
            f'Saved right_boundary.npy shape={right_arr.shape} -> {RIGHT_BOUNDARY_PATH}'
        )

    # ------------------------------------------------------------------
    # RViz visualisation
    # ------------------------------------------------------------------

    def publish_markers(self) -> None:
        """
        Publish left wall, right wall, and centerline as RViz markers.
        """
        marker_array = MarkerArray()

        if self.left_boundary_points:
            marker_array.markers.append(
                self._make_point_marker(
                    points=self.left_boundary_points,
                    marker_id=0,
                    r=0.0, g=1.0, b=0.0,
                    ns='left_boundary',
                    scale=0.05
                )
            )

        if self.right_boundary_points:
            marker_array.markers.append(
                self._make_point_marker(
                    points=self.right_boundary_points,
                    marker_id=1,
                    r=1.0, g=0.0, b=0.0,
                    ns='right_boundary',
                    scale=0.05
                )
            )

        if self.track_points:
            centerline_points = [[p[0], p[1]] for p in self.track_points]
            marker_array.markers.append(
                self._make_point_marker(
                    points=centerline_points,
                    marker_id=2,
                    r=0.0, g=0.5, b=1.0,
                    ns='centerline',
                    scale=0.07
                )
            )

        self.marker_pub.publish(marker_array)

    def _make_point_marker(
        self,
        points: list,
        marker_id: int,
        r: float,
        g: float,
        b: float,
        ns: str,
        scale: float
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
        marker.scale.x = scale
        marker.scale.y = scale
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
    node = MappingNode()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        node.get_logger().info('Stopping - saving track data...')
        node.save_track()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
