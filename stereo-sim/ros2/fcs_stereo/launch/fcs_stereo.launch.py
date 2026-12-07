"""ROS 2 side of the stereo demo.

Nodes: camera bridge, stereo depth, SLAM, path planner, obstacle avoidance
and the web UI / flight interface (web_teleop). Gazebo, PX4 SITL and the
Micro XRCE-DDS agent are started by stereo-sim/scripts/run_sim.sh before
this launch file.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument('http_port', default_value='8080', description='Port of the web UI'),
        DeclareLaunchArgument('takeoff_altitude', default_value='1.4',
                              description='Take-off and cruise altitude [m]; the SLAM map is built at it'),
        DeclareLaunchArgument('max_speed_xy', default_value='3.0', description='Max horizontal speed [m/s]'),
        DeclareLaunchArgument('max_speed_z', default_value='1.5', description='Max vertical speed [m/s]'),
        DeclareLaunchArgument('max_yaw_rate', default_value='90.0', description='Max yaw rate [deg/s]'),
        DeclareLaunchArgument('num_disparities', default_value='128',
                              description='SGBM disparity search range (multiple of 16)'),
        DeclareLaunchArgument('block_size', default_value='5', description='SGBM block size (odd)'),
        DeclareLaunchArgument('colormap_max_depth', default_value='10.0',
                              description='Depth [m] shown as the far end of the colour scale'),
        DeclareLaunchArgument('auto_speed', default_value='0.8',
                              description='Top speed when exploring / going home [m/s]'),
        DeclareLaunchArgument('scan_matching', default_value='true',
                              description='SLAM: refine the pose by matching scans against the map'),
    ]

    def arg(name, typ=float):
        return ParameterValue(LaunchConfiguration(name), value_type=typ)

    # Gazebo -> ROS 2 image bridge. It publishes through image_transport, so
    # besides raw images it offers <topic>/compressed (JPEG, quality 95).
    camera_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        name='camera_bridge',
        arguments=['/stereo/left/image', '/stereo/right/image', '/overview/image'],
        output='screen',
    )

    def node(executable, params):
        return Node(package='fcs_stereo', executable=executable, name=executable,
                    parameters=[params], output='screen', emulate_tty=True)

    stereo_depth = node('stereo_depth', {
        'num_disparities': arg('num_disparities', int),
        'block_size': arg('block_size', int),
        'colormap_max_depth': arg('colormap_max_depth'),
    })
    slam = node('slam', {
        'cruise_altitude': arg('takeoff_altitude'),
        'scan_matching': arg('scan_matching', bool),
    })
    path_planner = node('path_planner', {})
    obstacle_avoidance = node('obstacle_avoidance', {
        'max_speed': arg('auto_speed'),
    })
    teleop = node('web_teleop', {
        'http_port': arg('http_port', int),
        'takeoff_altitude': arg('takeoff_altitude'),
        'max_speed_xy': arg('max_speed_xy'),
        'max_speed_z': arg('max_speed_z'),
        'max_yaw_rate': arg('max_yaw_rate'),
        'colormap_max_depth': arg('colormap_max_depth'),
    })

    return LaunchDescription(args + [camera_bridge, stereo_depth, slam, path_planner, obstacle_avoidance, teleop])
