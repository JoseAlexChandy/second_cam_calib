#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy

def matrix_to_tf(matrix):
    """
    Convert a 4x4 homogeneous transformation matrix into a translation vector and quaternion.
    """
    t = matrix[:3, 3]
    R_mat = matrix[:3, :3]
    quat = R_scipy.from_matrix(R_mat).as_quat()  # Returns [x, y, z, w]
    return t, quat

class CameraTfBroadcaster(Node):
    def __init__(self):
        super().__init__('camera_tf_broadcaster')
        self.tf_broadcaster = TransformBroadcaster(self)

        # Final computed transforms for each camera (camera pose in the robot base frame).
        # These matrices must be the final results of your calibration.
        self.calib = {
            'camera_1': np.array([
                [0.78308931,  0.58401623, -0.21376663,  0.25911632],
                [-0.57005944,  0.81146746,  0.12865767,  0.01319081],
                [0.24860283,  0.02110924,  0.96837546, -0.62330501],
                [0.0,         0.0,         0.0,         1.0        ]
            ]),
            'camera_2': np.array([
                [0.99314274, -0.09430441, -0.06909545,  0.14467551],
                [0.10118775,  0.98941364,  0.10402734, -0.01007438],
                [0.05855374, -0.11030561,  0.99217142, -0.73030322],
                [0.0,         0.0,         0.0,         1.0        ]
            ]),
            'camera_3': np.array([
                [0.62657308,  0.74142594, -0.24019523,  0.96915508],
                [-0.77778655,  0.61445865, -0.13224466, -0.12844962],
                [0.04954041,  0.26968156,  0.96167437, -0.69199036],
                [0.0,         0.0,         0.0,         1.0        ]
            ])
        }

        # Set the robot base frame (set this to your robot base frame, e.g., "panda_link0").
        self.base_frame = "panda_link0"

        self.get_logger().info("Camera TF broadcaster started. Publishing transforms based on final calibration.")
        self.timer = self.create_timer(0.1, self.broadcast_transforms)

    def broadcast_transforms(self):
        for cam, T in self.calib.items():
            t, quat = matrix_to_tf(T)
            ts = TransformStamped()
            ts.header.stamp = self.get_clock().now().to_msg()
            ts.header.frame_id = self.base_frame  # Parent frame is the robot base.
            ts.child_frame_id = f"{cam}_frame"     # Child frame for the camera.
            ts.transform.translation.x = float(t[0])
            ts.transform.translation.y = float(t[1])
            ts.transform.translation.z = float(t[2])
            ts.transform.rotation.x = float(quat[0])
            ts.transform.rotation.y = float(quat[1])
            ts.transform.rotation.z = float(quat[2])
            ts.transform.rotation.w = float(quat[3])
            self.tf_broadcaster.sendTransform(ts)
            self.get_logger().info(f"Broadcasting TF for {cam}_frame.")

def main(args=None):
    rclpy.init(args=args)
    node = CameraTfBroadcaster()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt, shutting down.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
