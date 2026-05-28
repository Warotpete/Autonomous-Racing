from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    optimizer_node = Node(
        package='project',
        executable='optimizer',
        name='optimizer_node',
        output='screen'
    )

    return LaunchDescription([
        optimizer_node,
    ])