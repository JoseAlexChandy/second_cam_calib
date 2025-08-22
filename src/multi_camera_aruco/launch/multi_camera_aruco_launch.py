#!/usr/bin/env python3
import os
import yaml
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def load_camera_configs():
    config_file = os.path.join(
        get_package_share_directory('multi_camera_aruco'),
        'config',
        'camera_configs.yaml'
    )
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)

def generate_launch_description():
    camera_configs = load_camera_configs()

    common_params = {
        'rgb_camera.color_profile': '1280,720,30',
        'rgb_camera.color_format': 'BGR8',
        'enable_color': True,
    }

    nodes = []
    for cam_name, conf in camera_configs.items():
        cam_params = common_params.copy()
        cam_params['serial_no'] = conf['serial_no']
        
        if 'pose' in conf and conf['pose'] is not None:
            cam_params.update(conf['pose'])

        node = Node(
            package='realsense2_camera',
            executable='realsense2_camera_node',
            namespace=f'cameras/{cam_name}',
            name=cam_name,
            parameters=[cam_params],
            output='screen'
        )
        nodes.append(node)

    return LaunchDescription(nodes)
