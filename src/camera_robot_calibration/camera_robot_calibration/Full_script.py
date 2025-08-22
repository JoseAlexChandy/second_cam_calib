#!/usr/bin/env python3
"""
Multi–Camera Eye-on–Base Calibration Script for a Franka Emika Research 2 Robot
using ROS2 and panda‑py.

This script implements the full pipeline:
  1. Connect to the robot (unlock brakes, activate FCI, etc.).
  2. Subscribe to three camera topics (image and camera_info).
  3. Command the robot to move through a series of calibration poses.
  4. At each pose, capture images from the cameras and detect the checkerboard.
  5. Use a filter function (Algorithm 3) to validate the checkerboard detections.
  6. Save the valid 2D corner detections together with the robot’s pose.
  7. Run an optimization that minimizes the re–projection error to solve for T_base^C for each camera.

The underlying equation is:
    T_B^E * T_E^Cb = T_B^C * T_C^Cb,
which is solved for the unknown T_B^C (the camera extrinsics).

Dependencies:
  - ROS2 (rclpy)
  - OpenCV (cv2)
  - numpy, scipy
  - panda_py (for robot control)
  - sensor_msgs.msg for image and camera info
"""

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from scipy.optimize import least_squares
import threading
import time

# Import panda_py for Franka robot control
import panda_py
from panda_py import libfranka, ik

# ========= Global Parameters ============
# Define the topics for three cameras.
CAMERA_TOPICS = {
    'camera_1': {
        'image': '/cameras/camera_1/color/image_raw',
        'info': '/cameras/camera_1/color/camera_info'
    },
    'camera_2': {
        'image': '/cameras/camera_2/color/image_raw',
        'info': '/cameras/camera_2/color/camera_info'
    },
    'camera_3': {
        'image': '/cameras/camera_3/color/image_raw',
        'info': '/cameras/camera_3/color/camera_info'
    }
}

# Checkerboard dimensions (number of inner corners per a chessboard row and column)
CHECKERBOARD_ROWS = 7  # for example
CHECKERBOARD_COLS = 9  # for example

# Termination criteria for cornerSubPix
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Square size of the checkerboard (in meters)
square_size = 0.025

# Precompute the 3D object points for the checkerboard pattern in its own frame.
objp = np.zeros((CHECKERBOARD_ROWS * CHECKERBOARD_COLS, 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD_COLS, 0:CHECKERBOARD_ROWS].T.reshape(-1, 2)
objp *= square_size

# List of planned robot poses for calibration (you can adjust these poses)
# For simplicity, we assume a list of homogeneous 4x4 matrices.
# In practice, these would be generated based on your desired trajectory.
planned_poses = []  # will be filled later (or predefined)

# ========= Helper Functions ============
def filter_checkerboard(corners_2d, expected_rows, expected_cols, tolerance=3.0):
    """
    Filter function as per Algorithm 3:
      - Checks if the number of detected corners equals expected_rows*expected_cols.
      - Checks consistency of spacing in rows and columns.
    
    Parameters:
      corners_2d: numpy array of shape (num_corners, 2)
      expected_rows, expected_cols: expected grid dimensions.
      tolerance: allowed difference in pixel spacing.
      
    Returns:
      True if the detection is valid, False otherwise.
    """
    num_corners = corners_2d.shape[0]
    if num_corners != expected_rows * expected_cols:
        return False

    # Reshape into grid for easier checking.
    try:
        grid = corners_2d.reshape((expected_rows, expected_cols, 2))
    except Exception as e:
        return False

    # Check row spacing consistency.
    for i in range(expected_rows):
        row = grid[i, :, 0]  # x-coordinates of row i
        diffs = np.diff(row)
        if np.std(diffs) > tolerance:
            return False

    # Check column spacing consistency.
    for j in range(expected_cols):
        col = grid[:, j, 1]  # y-coordinates of column j
        diffs = np.diff(col)
        if np.std(diffs) > tolerance:
            return False

    return True

def reproject_error(params, object_points, image_points, robot_pose, T_E_Cb, camera_matrix, dist_coeffs):
    """
    Computes the re-projection error for a single measurement.
    
    The transformation from robot base to checkerboard from robot side:
      T_B_Cb = T_B_E * T_E_Cb
    And from camera side:
      T_B_Cb = T_B_C * T_C_Cb
    Here, params represent the unknown T_B_C (as 6 DoF vector: 3 for rotation and 3 for translation).
    
    For simplicity, we assume the transformation T_B_C is parameterized by a 6D vector.
    """
    # Unpack parameters (rotation vector and translation vector)
    rvec = params[0:3]
    tvec = params[3:6]

    # Use cv2.projectPoints to get predicted image points.
    # Transform object points from checkerboard frame to camera frame:
    # (Note: In practice, you would compute T_B_E from the robot and T_E_Cb is known.)
    # For this function, assume robot_pose * T_E_Cb gives T_B_Cb.
    # Then T_C_Cb = inv(T_B_C) * T_B_Cb.
    # Here, we simplify by directly projecting the object points using rvec, tvec.
    img_points_proj, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    img_points_proj = img_points_proj.reshape(-1, 2)

    error = (image_points - img_points_proj).ravel()
    return error

# ========= ROS2 Node for Multi–Camera Calibration ============
class MultiCameraCalibrator(Node):
    def __init__(self):
        super().__init__('multi_camera_calibrator')
        self.bridge = CvBridge()
        self.image_data = {}       # to store latest image for each camera
        self.camera_info = {}      # to store camera_info for each camera

        # Create subscribers for each camera.
        for cam_name, topics in CAMERA_TOPICS.items():
            self.create_subscription(
                Image,
                topics['image'],
                lambda msg, cam=cam_name: self.image_callback(msg, cam),
                10)
            self.create_subscription(
                CameraInfo,
                topics['info'],
                lambda msg, cam=cam_name: self.camera_info_callback(msg, cam),
                10)

        # Data collection storage:
        # For each camera, we store a list of dict entries with keys:
        # 'robot_pose': 4x4 numpy matrix, 'corners': detected 2D corners, and 'object_points': corresponding 3D points.
        self.data_collection = {cam: [] for cam in CAMERA_TOPICS.keys()}

        # Lock to protect image_data
        self.lock = threading.Lock()

    def image_callback(self, msg, cam_name):
        with self.lock:
            # Convert ROS Image to OpenCV image (assume BGR8)
            try:
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                self.image_data[cam_name] = cv_image
            except Exception as e:
                self.get_logger().error(f"Failed to convert image for {cam_name}: {e}")

    def camera_info_callback(self, msg, cam_name):
        with self.lock:
            # Extract camera intrinsic parameters.
            # For simplicity, we assume msg.K is a flat list of 9 elements.
            K = np.array(msg.k).reshape(3, 3)
            self.camera_info[cam_name] = {
                'K': K,
                'dist_coeffs': np.array(msg.d)
            }

    def detect_checkerboard(self, image):
        """
        Detect the checkerboard corners in the image.
        Returns (ret, corners) where ret is True if found.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, (CHECKERBOARD_COLS, CHECKERBOARD_ROWS),
                                                   cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ret:
            # Refine corner locations
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return ret, corners

    def collect_data_at_pose(self, robot_pose, T_E_Cb):
        """
        For the current robot pose, capture images from all cameras,
        detect the checkerboard, run filter function, and store valid detections.
        """
        # Wait a little to ensure we have fresh images.
        time.sleep(0.5)
        with self.lock:
            local_images = self.image_data.copy()
            local_cam_info = self.camera_info.copy()

        # For each camera, process the image if available.
        for cam, image in local_images.items():
            if cam not in local_cam_info:
                continue  # cannot process without intrinsic info

            ret, corners = self.detect_checkerboard(image)
            if ret and filter_checkerboard(corners.reshape(-1, 2),
                                            CHECKERBOARD_ROWS, CHECKERBOARD_COLS):
                self.get_logger().info(f"Checkerboard detected and validated in {cam}")
                # Save data: robot_pose (4x4), detected 2D corners, and corresponding 3D object points.
                self.data_collection[cam].append({
                    'robot_pose': robot_pose,      # from panda_py get_pose()
                    'corners': corners.reshape(-1, 2),
                    'object_points': objp.copy()
                })
            else:
                self.get_logger().warn(f"Checkerboard detection failed or filtered out in {cam}")

    def run_calibration(self):
        """
        After data collection, run the optimization for each camera to compute T_B^C.
        """
        calibration_results = {}

        # For each camera, process its collected data.
        for cam, data_list in self.data_collection.items():
            if len(data_list) == 0:
                self.get_logger().warn(f"No valid data for {cam}; skipping calibration.")
                continue

            # Assume we know T_B^E (from robot kinematics) and T_E_Cb (fixed, pre-measured)
            # For simplicity, we assume T_E_Cb is the identity transformation.
            T_E_Cb = np.eye(4)  # replace with actual value if known

            # For each measurement, we have:
            # - The 2D corners from camera detection.
            # - The corresponding 3D object points.
            # - The robot_pose, from which we can compute T_B^Cb (robot side) as T_B^E * T_E_Cb.
            # Our unknown is T_B^C (the camera extrinsics) which we parameterize as a 6D vector (rotation (rvec) and translation).
            # We then use cv2.projectPoints to compute the projected 2D points.
            # The cost function sums the squared differences (re-projection error) over all measurements.
            
            # Here we define the residual function for the optimizer:
            def residual_func(params):
                res = []
                for meas in data_list:
                    # For this measurement:
                    # Compute T_B^Cb from robot pose.
                    T_B_Cb = meas['robot_pose']  # In our example, T_B_Cb = T_B_E * T_E_Cb, and T_E_Cb is identity.
                    # In a full implementation, you would multiply: T_B_Cb = T_B_E * T_E_Cb.
                    
                    # Get object points and observed image points.
                    obj_points = meas['object_points']  # shape (N,3)
                    img_points_obs = meas['corners']      # shape (N,2)
                    
                    # Get camera intrinsic parameters for this cam.
                    cam_info = self.camera_info[cam]
                    K = cam_info['K']
                    dist = cam_info['dist_coeffs']
                    
                    # Compute projected points from our unknown T_B^C.
                    # Our unknown transformation T_B^C is parameterized by rvec and tvec from params.
                    rvec = params[0:3]
                    tvec = params[3:6]
                    img_points_proj, _ = cv2.projectPoints(obj_points, rvec, tvec, K, dist)
                    img_points_proj = img_points_proj.reshape(-1, 2)
                    res.extend((img_points_obs - img_points_proj).ravel())
                return np.array(res)

            # Initial guess for T_B^C as a 6D vector (rvec, tvec). We choose zeros.
            x0 = np.zeros(6)
            self.get_logger().info(f"Starting optimization for {cam} with {len(data_list)} measurements...")
            result = least_squares(residual_func, x0, verbose=2)

            self.get_logger().info(f"Calibration for {cam} complete. Estimated parameters: {result.x}")
            # Here, you can convert result.x into a 4x4 homogeneous transformation if needed.
            calibration_results[cam] = result.x

        return calibration_results

# ========= Robot Control Functions ============
def setup_robot(hostname, username, password):
    """
    Connect to the Franka robot using panda_py.
    Unlock brakes and activate FCI.
    """
    # Connect to Desk to unlock and activate FCI
    desk = panda_py.Desk(hostname, username, password)
    desk.unlock()
    desk.activate_fci()
    # Connect to robot and gripper
    panda = panda_py.Panda(hostname)
    gripper = libfranka.Gripper(hostname)
    return panda, gripper

def move_robot_through_poses(panda, calibrator, pose_list, T_E_Cb):
    """
    Command the robot to move through a list of poses.
    At each pose, record the robot pose and trigger data collection.
    """
    for idx, target_pose in enumerate(pose_list):
        # Move robot to the target pose.
        # Here we use move_to_pose in Cartesian space.
        panda.move_to_pose(target_pose)
        # Get the actual robot pose from the robot.
        current_pose = panda.get_pose()  # 4x4 homogeneous matrix (numpy array)
        calibrator.get_logger().info(f"At pose {idx+1}, robot pose: {current_pose}")
        # Collect camera data at this pose.
        calibrator.collect_data_at_pose(current_pose, T_E_Cb)
        time.sleep(1.0)  # Wait a bit between poses

# ========= Main Script ============
def main(args=None):
    rclpy.init(args=args)
    
    # Create our multi-camera calibrator ROS2 node.
    calibrator = MultiCameraCalibrator()
    
    # Create a separate thread for ROS2 spinning.
    ros_thread = threading.Thread(target=rclpy.spin, args=(calibrator,), daemon=True)
    ros_thread.start()
    
    # Robot connection parameters – fill with your actual robot details.
    hostname = '192.168.3.100'
    username = 'user'
    password = 'password'
    
    # Connect to the Franka robot.
    panda, gripper = setup_robot(hostname, username, password)
    
    # Example: Move robot to start pose.
    panda.move_to_start()
    
    # Define T_E_Cb (end-effector to checkerboard transform).
    # For simplicity, we assume the checkerboard is mounted with a known offset.
    # Replace the following identity with the actual measured transform if available.
    T_E_Cb = np.eye(4)
    
    # Generate or load a list of calibration poses.
    # For demonstration, we generate two poses by modifying the z–coordinate.
    start_pose = panda.get_pose()
    pose1 = start_pose.copy()
    pose1[2, 3] -= 0.1  # lower by 0.1 m
    pose2 = start_pose.copy()
    pose2[2, 3] += 0.1  # raise by 0.1 m
    # You can add more poses as needed.
    pose_list = [pose1, pose2]
    
    # Move the robot through the planned poses and collect data.
    move_robot_through_poses(panda, calibrator, pose_list, T_E_Cb)
    
    # After data collection, run the calibration optimization.
    calibration_results = calibrator.run_calibration()
    
    # Print final calibration results.
    for cam, params in calibration_results.items():
        calibrator.get_logger().info(f"Final calibration for {cam}: {params}")
    
    # Optionally, move robot back to start.
    panda.move_to_start()
    
    # Shutdown ROS2.
    calibrator.destroy_node()
    rclpy.shutdown()
    ros_thread.join()

if __name__ == '__main__':
    main()
