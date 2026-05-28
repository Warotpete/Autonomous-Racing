from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='project', executable='safety_node_lidar',
             name='safety_node', output='screen'),
        Node(package='project', executable='racing',
             name='racing_node', output='screen'),
    ])