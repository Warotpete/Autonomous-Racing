import math
import rclpy
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool


class WallFollow(Node):
    """
    Wall Following

    Subscribes to:
        /scan (sensor_msgs/LaserScan)
    Publishes to:
        /drive_req (ackermann_msgs/AckermannDriveStamped)
    """
    def __init__(self):
        super().__init__('wall_follow_node')
        lidarscan_topic = '/scan'
        drive_topic = '/drive_req'

        # Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan,
            lidarscan_topic,
            self.scan_callback,
            10
        )
        
        # Publishers
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped,
            drive_topic,
            10
        )

        # PID gains
        self.kp = 1.0
        self.kd = 0.1
        self.ki = 0.0001
        
        # Store history
        self.integral = 0.0
        self.prev_error = 0.0
        self.error = 0.0
        
        # Adjustable parameters
        self.desired_distance = 0.5  # desired distance to wall in meters
        self.lookahead_distance = 0.5  # lookahead distance for projection
        self.velocity = 1.0
        self.wall_side = 'left'  # which wall to follow: 'left' or 'right'
        
        self.get_logger().info(f'Wall follow node initialized - following {self.wall_side} wall')

    
    def get_range(self, range_data: LaserScan, angle: float) -> float:
        """
        Simple helper to return the corresponding range measurement at a given angle.
        
        Args:
            range_data: single range array from the LiDAR
            angle: between angle_min and angle_max of the LiDAR
        
        Returns:
            range: range measurement in meters at the given angle
        """
        # Convert angle to index in the range array
        index = int((angle - range_data.angle_min) / range_data.angle_increment)
        
        # Clamp index to valid data entries
        index = max(0, min(index, len(range_data.ranges) - 1))
        
        # Return the range at this index
        range_val = range_data.ranges[index]
        
        # Handle invalid readings (inf or nan)
        if math.isinf(range_val) or math.isnan(range_val):
            return range_data.range_max
        
        return range_val
    
    def get_error(self, range_data: LaserScan, dist: float) -> float:
        """
        Calculate the error to the wall.
        
        Args:
            range_data: single range array from the LiDAR
            dist: desired distance to the wall
        
        Returns:
            error: calculated error, positive means too far from desired wall,
                   negative means too close
        """

        # Beam a: at an angle theta from beam b
        # Beam b: perpendicular to the car
        theta = math.radians(45)  # angle between the two beams
        
        # Get range measurements based on which wall we're following
        if self.wall_side == 'right':
            # Right side: -90 degrees is perpendicular to the right
            b = self.get_range(range_data, -math.pi / 2)
            a = self.get_range(range_data, -math.pi / 2 + theta)
            
            # Calculate angle alpha
            alpha = math.atan2(a * math.cos(theta) - b, a * math.sin(theta))
            
            # Current distance to wall (perpendicular distance) -- AB
            current_dist = b * math.cos(alpha)
            
            # Project the distance forward using lookahead (AC)
            future_dist = current_dist + self.lookahead_distance * math.sin(alpha)
            
            error = dist - future_dist   
        else:  # left
            # Left side: +90 degrees is perpendicular to the left
            b = self.get_range(range_data, math.pi / 2)
            a = self.get_range(range_data, math.pi / 2 - theta)
            
            # Calculate angle alpha
            alpha = math.atan2(a * math.cos(theta) - b, a * math.sin(theta))
            
            # Current distance to wall (perpendicular distance) -- AB
            current_dist = b * math.cos(alpha)
            
            # Project the distance forward using lookahead (AC)
            future_dist = current_dist + self.lookahead_distance * math.sin(alpha)
            
            # For left wall, negate the error direction for consistency
            error = -(dist - future_dist)
        
        return error
    
    
    def scan_callback(self, scan_msg: LaserScan) -> None:
        """
        Calculate steering angle and publish drive command.
        
        Args:
            scan_msg: incoming LaserScan message
        """
        # Get current error
        self.error = self.get_error(scan_msg, self.desired_distance)
        
        # PID control
        # Update integral
        self.integral += self.error
        
        # Calculate change (derivative)
        derivative = self.error - self.prev_error
        
        # Calculate steering angle using PID
        steering_angle = (
            self.kp * self.error +
            self.ki * self.integral +
            self.kd * derivative
        )
        
        angle_min = 0.2
        angle_max = 0.8
        if steering_angle < 0:
            steering_angle = np.clip(steering_angle, -angle_max, 0)
        else:
            steering_angle = np.clip(steering_angle, 0, angle_max)

        # Update previous error
        self.prev_error = self.error
        
        # Adjust velocity based on steering angle (slower for sharp turns)
        MIN_VELOCITY = 0.3
        velocity = self.velocity - abs(steering_angle) * 0.01
        velocity = max(MIN_VELOCITY, velocity)
        
        # Create and publish drive message
        drive_msg = AckermannDriveStamped()
        drive_msg.drive.steering_angle = steering_angle
        drive_msg.drive.speed = velocity
        
        self.drive_pub.publish(drive_msg)


def main(args=None):
    rclpy.init(args=args)
    wall_follow_node = WallFollow()
    rclpy.spin(wall_follow_node)
    wall_follow_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()