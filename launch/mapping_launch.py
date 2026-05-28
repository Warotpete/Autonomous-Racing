from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    safety_node = Node(
        package='project',
        executable='safety_node_lidar',
        name='safety_node',
        output='screen'
    )

    wall_follow_node = Node(
        package='project',
        executable='wall_follow',
        name='wall_follow_node',
        output='screen'
    )

    mapping_node = Node(
        package='project',
        executable='mapping',
        name='mapping_node',
        output='screen'
    )

    return LaunchDescription([
        safety_node,
        wall_follow_node,
        mapping_node,
    ])