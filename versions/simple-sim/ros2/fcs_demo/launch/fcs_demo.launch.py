"""ROS 2 side of the demo: Gazebo->ROS camera bridge + web teleop node.

Gazebo, PX4 SITL and the Micro XRCE-DDS agent are started by
scripts/run_sim.sh before this launch file.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument('http_port', default_value='8080', description='Port of the web UI'),
        DeclareLaunchArgument('takeoff_altitude', default_value='2.0', description='Take-off height [m]'),
        DeclareLaunchArgument('max_speed_xy', default_value='3.0', description='Max horizontal speed [m/s]'),
        DeclareLaunchArgument('max_speed_z', default_value='1.5', description='Max vertical speed [m/s]'),
        DeclareLaunchArgument('max_yaw_rate', default_value='90.0', description='Max yaw rate [deg/s]'),
    ]

    def num(name, typ=float):
        return ParameterValue(LaunchConfiguration(name), value_type=typ)

    # Gazebo -> ROS 2 image bridge. It publishes through image_transport, so
    # besides the raw /fpv/image it offers /fpv/image/compressed (JPEG).
    camera_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        name='camera_bridge',
        arguments=['/fpv/image', '/overview/image'],
        output='screen',
    )

    teleop = Node(
        package='fcs_demo',
        executable='web_teleop',
        name='web_teleop',
        parameters=[{
            'http_port': num('http_port', int),
            'takeoff_altitude': num('takeoff_altitude'),
            'max_speed_xy': num('max_speed_xy'),
            'max_speed_z': num('max_speed_z'),
            'max_yaw_rate': num('max_yaw_rate'),
        }],
        output='screen',
        emulate_tty=True,
    )

    return LaunchDescription(args + [camera_bridge, teleop])
