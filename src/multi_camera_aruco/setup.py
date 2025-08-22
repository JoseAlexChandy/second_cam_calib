import os
from setuptools import find_packages, setup

package_name = 'multi_camera_aruco'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/' + package_name + '/launch', ['launch/multi_camera_aruco_launch.py']),
        ('share/' + package_name + '/config', ['config/camera_configs.yaml']),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jose',
    maintainer_email='josealexchandy@gmail.com',
    description='Multi-camera calibration using ArUco markers',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'multi_camera_aruco_node = multi_camera_aruco.some_node:main'
        ],
    },
)
