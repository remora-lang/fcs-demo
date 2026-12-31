from glob import glob

from setuptools import setup

package_name = 'fcs_stereo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/web', glob('web/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='dev',
    maintainer_email='dev@example.com',
    description='Stereo-camera PX4 quadcopter: SGBM depth, SLAM, path planning, obstacle avoidance and a browser UI.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'web_teleop = fcs_stereo.web_teleop:main',
            'stereo_depth = fcs_stereo.stereo_depth:main',
            'slam = fcs_stereo.slam:main',
            'path_planner = fcs_stereo.path_planner:main',
            'obstacle_avoidance = fcs_stereo.obstacle_avoidance:main',
        ],
    },
)
