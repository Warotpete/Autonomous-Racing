import rclpy
import math
from copy import deepcopy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped


# =========================
# Tunable constants
# =========================

# Toggle between simulator and real-world topic naming conventions
SIMULATOR = False

# Half-angle (degrees) of forward cone used for collision checking
# Restricts computation to forward-relevant region only
FRONT_ANGLE_DEG = 70.0

# -------------------------
# Time-To-Collision thresholds (seconds)
# -------------------------
# Defines discrete braking regimes based on predicted collision time.
# Lower TTC → more aggressive braking.
TTC_FULL_BRAKE = 0.7
TTC_HARD_BRAKE = 0.8
TTC_MEDIUM_BRAKE = 0.9
TTC_SOFT_BRAKE = 1.0

# -------------------------
# Speed caps per braking level (m/s)
# -------------------------
# Enforces upper bounds on commanded speed rather than modifying steering.
SPEED_CAP_SOFT = 1.3
SPEED_CAP_MEDIUM = 0.8
SPEED_CAP_HARD = 0.5

# -------------------------
# Distance thresholds (meters)
# -------------------------
# Used for hard stop and hysteresis release logic.
STOP_DISTANCE = 0.2
CLEAR_DISTANCE = 0.35


class SafetyNode(Node):
    """
    LiDAR Safety Controller

    High-level responsibility:
        Enforce collision avoidance constraints on incoming drive commands
        using Time-To-Collision (TTC) and minimum distance metrics.

    Architectural role:
        - Sits between planner (/drive_req) and actuator (/drive)
        - Acts as a strict safety supervisor
        - Has authority to override or suppress unsafe commands

    Subscribes to:
        /scan (sensor_msgs/LaserScan)
        /ego_racecar/odom or /odom (nav_msgs/Odometry)
        /drive_req (ackermann_msgs/AckermannDriveStamped)

    Publishes to:
        /drive (ackermann_msgs/AckermannDriveStamped)
    """
    def __init__(self):
        super().__init__('safety_node')

        self.simulator = SIMULATOR

        # Logging control
        # Limits log frequency to avoid console flooding
        self.last_log_time = 0.0
        self.log_period = 0.1

        # Previous speed used for optional diagnostics
        self.last_speed = None

        # Current forward velocity estimate (m/s)
        self.current_speed = 0.0

        # Discrete braking state:
        # 0 = no restriction
        # 1 = soft cap
        # 2 = medium cap
        # 3 = hard cap
        # 4 = full stop
        self.brake_level = 0

        # Last requested drive command from planner
        self.last_drive_req = None

        # LiDAR input for collision assessment
        self.laser_scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.laser_scan_callback,
            10
        )

        # Odometry input for velocity estimation
        odom_topic = '/ego_racecar/odom' if self.simulator else '/odom'
        self.odometry_sub = self.create_subscription(
            Odometry,
            odom_topic,
            self.odom_callback,
            10
        )

        # Incoming control commands from planner
        self.ackermann_sub = self.create_subscription(
            AckermannDriveStamped,
            '/drive_req',
            self.drive_req_callback,
            10
        )

        # Final, safety-constrained output command
        self.ackermann_pub = self.create_publisher(
            AckermannDriveStamped,
            '/drive',
            10
        )

        self.get_logger().info('Safety node (Lidar) initialized')

    def drive_req_callback(self, msg: AckermannDriveStamped) -> None:
        """
        Handle incoming drive command from planner.

        Behavior:
            - Cache latest request for reuse during asynchronous safety updates
            - Immediately apply safety constraints before publishing

        Design note:
            Safety enforcement is both event-driven (new command) and
            sensor-driven (LiDAR updates), ensuring minimal latency.
        """
        self.last_drive_req = deepcopy(msg)

        safe_msg = self.make_safe_drive_command(msg)
        self.ackermann_pub.publish(safe_msg)

    def make_safe_drive_command(self, msg: AckermannDriveStamped) -> AckermannDriveStamped:
        """
        Apply braking policy to a requested drive command.

        Enforcement strategy:
            - Never increases speed
            - Only clamps or zeroes speed based on brake level
            - Steering is only overridden in full stop condition

        Safety guarantees:
            - Planner cannot bypass safety constraints
            - Reverse or stopped commands are preserved

        Returns:
            Safety-constrained drive command
        """
        safe_msg = deepcopy(msg)

        # Preserve reverse or stationary commands
        if safe_msg.drive.speed <= 0.0:
            return safe_msg

        # Apply braking constraints
        if self.brake_level == 4:
            # Full emergency stop
            safe_msg.drive.speed = 0.0
            safe_msg.drive.steering_angle = 0.0
        elif self.brake_level == 3:
            safe_msg.drive.speed = min(safe_msg.drive.speed, SPEED_CAP_HARD)
        elif self.brake_level == 2:
            safe_msg.drive.speed = min(safe_msg.drive.speed, SPEED_CAP_MEDIUM)
        elif self.brake_level == 1:
            safe_msg.drive.speed = min(safe_msg.drive.speed, SPEED_CAP_SOFT)

        return safe_msg

    def odom_callback(self, msg: Odometry) -> None:
        """
        Update forward velocity estimate.

        Notes:
            - Negative sign compensates for coordinate convention
            - Only forward motion contributes to TTC calculation

        Accuracy of this signal directly affects TTC reliability.
        """
        self.current_speed = -msg.twist.twist.linear.x

        # Optional diagnostic logging (disabled for performance)
        # if self.last_speed is None or abs(self.current_speed - self.last_speed) > 0.05:
        #     self.get_logger().info(
        #         f'Odometry | forward speed: {self.current_speed:.2f} m/s'
        #     )
        #     self.last_speed = self.current_speed

    def laser_scan_callback(self, msg: LaserScan) -> None:
        """
        Core safety evaluation loop.

        Responsibilities:
            - Compute minimum forward distance
            - Compute minimum Time-To-Collision (TTC)
            - Determine appropriate braking level
            - Enforce constraints immediately

        Runs at LiDAR frequency for real-time responsiveness.
        """
        min_ttc = float('inf')
        min_dist = float('inf')

        # Convert cone angle to radians once per callback
        front_angle = math.radians(FRONT_ANGLE_DEG)

        # Only consider forward motion for collision prediction
        forward_speed = max(0.0, self.current_speed)

        # Iterate through all LiDAR beams
        for i, r in enumerate(msg.ranges):
            # Filter invalid measurements
            if math.isinf(r) or math.isnan(r):
                continue
            if r < msg.range_min or r > msg.range_max:
                continue

            # Compute beam angle
            theta = msg.angle_min + i * msg.angle_increment

            # Ignore points outside forward cone
            if abs(theta) > front_angle:
                continue

            # Track closest obstacle distance
            if r < min_dist:
                min_dist = r

            # Compute relative closing velocity along beam direction
            range_rate = forward_speed * math.cos(theta)

            # Ignore non-approaching or near-zero relative velocity
            if range_rate <= 1e-3:
                continue

            # Time-To-Collision calculation
            ttc = r / range_rate

            if ttc < min_ttc:
                min_ttc = ttc

        # Throttled debug logging
        now = self.get_clock().now().nanoseconds / 1e9
        if now - self.last_log_time >= self.log_period:
            # self.get_logger().info(
            #     f'DEBUG -- min_ttc: {min_ttc:.2f}\n'
            # )
            # self.get_logger().info(
            #     f'DEBUG -- min_dist: {min_dist:.2f}\n'
            # )
            self.last_log_time = now

        # Braking decision logic
        # Combines TTC (predictive) and distance (reactive) constraints
        if min_dist < STOP_DISTANCE or min_ttc < TTC_FULL_BRAKE:
            desired_level = 4
        elif min_ttc < TTC_HARD_BRAKE:
            desired_level = 3
        elif min_ttc < TTC_MEDIUM_BRAKE:
            desired_level = 2
        elif min_ttc < TTC_SOFT_BRAKE:
            desired_level = 1
        else:
            desired_level = 0

        # Hysteresis enforcement
        # Prevents oscillation between brake states in close proximity
        if min_dist > CLEAR_DISTANCE:
            new_level = desired_level
        else:
            # Do not relax braking until obstacle is sufficiently far
            new_level = max(self.brake_level, desired_level)

        # Optional transition logging
        if new_level != self.brake_level:
            labels = {
                0: 'CLEAR',
                1: 'SOFT',
                2: 'MEDIUM',
                3: 'HARD',
                4: 'STOP'
            }
            # self.get_logger().warn(
            #     f'AEB [{labels[new_level]}] | dist={min_dist:.2f} m | ttc={min_ttc:.2f} s'
            # )

        self.brake_level = new_level

        # Immediate enforcement for full brake
        if self.brake_level == 4:
            # Highest priority: override everything
            self.publish_brake()
        elif self.brake_level > 0 and self.last_drive_req is not None:
            # Re-apply safety constraints to last known command
            safe_msg = self.make_safe_drive_command(self.last_drive_req)
            self.ackermann_pub.publish(safe_msg)

    def publish_brake(self) -> None:
        """
        Publish full stop command.

        Used for:
            - Emergency braking
            - Imminent collision scenarios

        Overrides both speed and steering to ensure halt.
        """
        msg = AckermannDriveStamped()
        msg.drive.speed = 0.0
        msg.drive.steering_angle = 0.0
        self.ackermann_pub.publish(msg)

    def publish_shutdown(self):
        """
        Graceful shutdown handler.

        Ensures:
            - Vehicle is commanded to stop before node termination
            - Final command is flushed to actuator topic
        """
        self.get_logger().info(f"SHUTDOWN INITIATED \n")
        drive_msg = AckermannDriveStamped()
        drive_msg.drive.steering_angle = 0.0
        drive_msg.drive.speed = 0.0
        self.ackermann_pub.publish(drive_msg)
        self.get_logger().info(f"PUBLISHED ZERO DRIVE COMMAND\n")


def main(args=None):
    rclpy.init(args=args)
    safety_node = SafetyNode()

    try:
        rclpy.spin(safety_node)
    except KeyboardInterrupt:
        safety_node.get_logger().info(f"CTRL + C detected")
        safety_node.publish_shutdown()
        rclpy.spin_once(safety_node, timeout_sec=0.1)
        safety_node.get_logger().info(f"After shutdown function call")
    finally:
        safety_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
