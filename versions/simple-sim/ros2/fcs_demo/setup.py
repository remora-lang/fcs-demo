from glob import glob

from setuptools import setup

package_name = 'fcs_demo'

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
    description='Browser UI to fly a PX4 SITL quadcopter in Gazebo and watch its onboard camera.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'web_teleop = fcs_demo.web_teleop:main',
        ],
    },
)
