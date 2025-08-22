import os
from setuptools import find_packages, setup

package_name = 'camera_robot_calibration'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/' + package_name, ['package.xml']),
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jose',
    maintainer_email='josealexchandy@gmail.com',
    description='Camera robot calibration package',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Original nodes
            'camera_robot_calibration = camera_robot_calibration.camera_robot_calibration_node:main',
            'camera_robot_calibration_tf = camera_robot_calibration.camera_robot_calibration_tf:main',
            'checkerboard_aruco_new_camera_robot_calibration = camera_robot_calibration.checkerboard_aruco_new_camera_robot_calibration_node:main',
            'single_aruco_new_camera_robot_calibration = camera_robot_calibration.single_aruco_new_camera_robot_calibration_node:main',
            # New node for Franka robot control
            'franka_robot_control = camera_robot_calibration.franka_robot_control:main',
            # Entry point for Full_script.py
            'full_script = camera_robot_calibration.Full_script:main',
            'new_calib = camera_robot_calibration.new_calib:main',
            'generate_checkerboard = camera_robot_calibration.generate_checkerboard:main',
            'check_aruco_board_generate = camera_robot_calibration.checkAruco_Board_generate:main',
        ],
    },
)

