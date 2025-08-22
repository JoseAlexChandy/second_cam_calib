#!/usr/bin/env python3
"""
This node implements a robust hand–eye calibration procedure using an ArUco marker board.
It computes each camera’s extrinsic parameters (pose in the robot base frame) relative to a Franka Emika robot.
The calibration procedure follows these steps:

1. Intrinsic Calibration:
   - Assumes each camera is calibrated. Intrinsic parameters are provided via the CameraInfo topics.

2. Marker Board Detection & Pose Estimation:
   - Uses an ArUco marker board (GridBoard) rather than a single marker.
   - The board is created with known dimensions:
         • markersX: number of markers along the X-axis.
         • markersY: number of markers along the Y-axis.
         • markerLength: the side length of each marker (in meters).
         • markerSeparation: distance between markers (in meters).
   - The board’s coordinate system is defined with the origin at the board’s center,
     the z-axis pointing outwards from the board, and x and y axes along the board.
   - Marker board detection is done using cv2.aruco.detectMarkers followed by cv2.aruco.estimatePoseBoard.
   - A check ensures that the estimated z-axis points in the expected (outward) direction.
     If not, the rotation is inverted.

3. Relating the Marker Board to the End Effector:
   - The board is rigidly mounted on the robot’s end effector.
   - We collect many observations:
         • T_base^ee: end effector (gripper) pose from robot kinematics.
         • T_camera^board: board pose estimated from each camera image.
   - The rigid relationship is:
         T_base^board = T_base^ee × T_ee^board
     We solve for X = (T_ee^board)^(-1) via a hand–eye calibration algorithm (Tsai–Lenz method) using relative motions:
         A_i = (T_base^ee_i)⁻¹ × T_base^ee_{i+1}
         B_i = T_camera^board_i × (T_camera^board_{i+1})⁻¹
     such that A_i * X = X * B_i.

4. Computing the Camera-to-Base Transformation:
   - With X = (T_ee^board)⁻¹ known, the camera’s pose is computed as:
         T_base^camera = T_base^ee (latest) × X × (T_camera^board (latest))⁻¹
     This matches the chain:
         T_base^camera = T_base^ee × (T_ee^board)⁻¹ × (T_camera^board)⁻¹

5. Determining Relative Camera Alignments:
   - With each camera’s pose computed, relative transformations (e.g., between camera1 and camera2)
     can be derived if needed.

Assumptions & Expected Values:
  - The physical marker board is printed with the following dimensions:
        • markerLength = 0.065 m (6.5 cm per marker side)
        • markerSeparation = 0.01 m (1 cm separation between markers)
        • markersX = 5 (markers along X-axis)
        • markersY = 7 (markers along Y-axis)
  - The board coordinate system: origin at board center, z-axis outward.
  - The robot publishes the end effector pose on the '/ee_pose' topic (in base frame).
  - Camera intrinsics are provided via camera_info topics.
  - User confirmation is required (press Enter in the OpenCV window) for each new pose to ensure robust data collection.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
from rclpy.qos import QoSProfile, DurabilityPolicy
from tf2_ros import TransformBroadcaster

# ---------------------------------------------------------------
# Utility Functions (Conversion between poses and matrices)
# ---------------------------------------------------------------

def pose_to_matrix(position, orientation):
    """
    Converts a 3D position and quaternion to a 4x4 homogeneous transformation matrix.
    Equation:
      T = [ R    t ]
          [ 0  0 0  1 ]
    where R is the rotation matrix derived from the quaternion.
    """
    r = R_scipy.from_quat(orientation).as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r
    mat[:3, 3] = position
    return mat

def rvec_tvec_to_matrix(rvec, tvec):
    """
    Converts a rotation vector (rvec) and translation vector (tvec) from OpenCV to a 4x4 matrix.
    Uses cv2.Rodrigues to convert rvec to a rotation matrix.
    """
    R_mtx, _ = cv2.Rodrigues(rvec)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_mtx
    mat[:3, 3] = tvec.flatten()
    return mat

def matrix_to_rvec_tvec(mat):
    """
    Converts a 4x4 transformation matrix to a rotation vector and translation vector.
    """
    R_mtx = mat[:3, :3]
    tvec = mat[:3, 3]
    rvec, _ = cv2.Rodrigues(R_mtx)
    return rvec.flatten(), tvec

def matrix_to_rpy_xyz(mat):
    """
    Converts a 4x4 transformation matrix to roll, pitch, yaw and translation (x,y,z).
    """
    R_mat = mat[:3, :3]
    rpy = R_scipy.from_matrix(R_mat).as_euler('xyz', degrees=False)
    xyz = mat[:3, 3]
    return rpy, xyz

# ---------------------------------------------------------------
# ROS2 Node: Hand–Eye Calibration with Marker Board
# ---------------------------------------------------------------
class CameraRobotCalibrationBoard(Node):
    def __init__(self):
        super().__init__('camera_robot_calibration_board')
        self.bridge = CvBridge()

        # ---------------------------------------------------
        # Board Parameters (Modify these to match your board)
        # ---------------------------------------------------
        # Expected physical dimensions (in meters):
        #  - markerLength: Side length of each marker (6.5 cm)
        #  - markerSeparation: Gap between markers (1 cm)
        #  - markersX: Number of markers along X-axis (e.g., 5)
        #  - markersY: Number of markers along Y-axis (e.g., 7)
        self.marker_length = 0.065      # 6.5 cm per marker side
        self.marker_separation = 0.01   # 1 cm separation between markers
        self.markers_x = 5              # Markers along X-axis
        self.markers_y = 7              # Markers along Y-axis

        # Create the ArUco dictionary and board.
        self.dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        self.board = cv2.aruco.GridBoard_create(
            markersX=self.markers_x,
            markersY=self.markers_y,
            markerLength=self.marker_length,
            markerSeparation=self.marker_separation,
            dictionary=self.dictionary
        )

        # ---------------------------------------------------
        # Step 1: Intrinsic Calibration
        # ---------------------------------------------------
        # Subscribe to camera topics to receive images and camera_info.
        self.camera_topics = {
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
        self.camera_images = {}   # Latest images from each camera.
        self.camera_infos = {}    # Latest CameraInfo messages (intrinsics).

        # ---------------------------------------------------
        # Step 3: Data Collection for Hand–Eye Calibration
        # ---------------------------------------------------
        # Collect pairs: T_base^ee (from robot kinematics) and T_camera^board (from board detection).
        self.robot_poses = {cam: [] for cam in self.camera_topics.keys()}
        self.board_poses = {cam: [] for cam in self.camera_topics.keys()}
        # X will represent (T_ee^board)^(-1), the unknown transformation from the end effector to the board.
        self.X_transform = {cam: None for cam in self.camera_topics.keys()}
        self.calibrated = {cam: False for cam in self.camera_topics.keys()}
        self.required_pairs = 9  # Need at least 10 observations (9 relative motions)

        # ---------------------------------------------------
        # Step 4: Robot Kinematics
        # ---------------------------------------------------
        # Subscribe to the end-effector pose (assumed in the base frame) on the '/ee_pose' topic.
        self.latest_ee_pose = None
        self.create_subscription(PoseStamped, '/ee_pose', self.robot_pose_callback, 10)

        # Subscribe to each camera's image and camera_info topics.
        for cam, topics in self.camera_topics.items():
            self.create_subscription(
                Image, topics['image'],
                lambda msg, cam_name=cam: self.image_callback(msg, cam_name),
                10
            )
            self.create_subscription(
                CameraInfo, topics['info'],
                lambda msg, cam_name=cam: self.info_callback(msg, cam_name),
                10
            )

        # ---------------------------------------------------
        # Publishers and TF Broadcaster
        # ---------------------------------------------------
        # Publishers for each camera's computed pose (T_base^camera).
        qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.camera_pose_publishers = {
            cam: self.create_publisher(PoseStamped, f"/{cam}_pose", qos)
            for cam in self.camera_topics.keys()
        }
        # TF broadcaster for sending the computed transforms.
        self.tf_broadcaster = TransformBroadcaster(self)
        self.base_frame = "panda_link0"  # Set your robot base frame

        self.get_logger().info("Camera-Robot Calibration Board Node initialized. Waiting for data...")

        # Timers for visualization and periodic calibration processing.
        self.visualize_timer = self.create_timer(0.1, self.visualize_callback)
        self.calibration_timer = self.create_timer(1.0, self.timer_callback)

    # ---------------------------------------------------
    # Callback and Processing Methods
    # ---------------------------------------------------

    def image_callback(self, msg, cam_name):
        """
        Receives images from cameras, converts them to OpenCV format, and stores them.
        """
        self.camera_images[cam_name] = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.get_logger().info(f"Image received from {cam_name}")

    def info_callback(self, msg, cam_name):
        """
        Receives camera calibration data (intrinsics) and stores them.
        """
        self.camera_infos[cam_name] = msg

    def preprocess_image(self, frame):
        """
        Converts the image to grayscale and applies CLAHE (adaptive histogram equalization)
        for improved marker board detection.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def get_board_pose_for_camera(self, cam_name):
        """
        Step 2: Marker Board Detection & Pose Estimation.
        
        Process:
          - Detect ArUco markers in the image using cv2.aruco.detectMarkers.
          - Use cv2.aruco.estimatePoseBoard to estimate the board pose (T_camera^board) from the detected markers.
          - Check for coordinate consistency: The board's z-axis is expected to point outward (i.e., [0, 0, 1]).
            If the estimated z-axis is flipped, invert the rotation.
        
        Returns:
          - T_camera^board : 4x4 homogeneous transformation matrix representing the board pose in the camera frame.
        
        Expected:
          - The physical board matches the defined parameters:
              markerLength = 0.065 m, markerSeparation = 0.01 m,
              markersX = 5, markersY = 7.
          - Camera intrinsics (camera_matrix, distortion coefficients) are available.
        """
        if cam_name not in self.camera_images or cam_name not in self.camera_infos:
            return None

        frame = self.camera_images[cam_name]
        info = self.camera_infos[cam_name]
        gray = self.preprocess_image(frame)

        # Reshape camera intrinsic matrix.
        camera_matrix = np.array(info.k).reshape(3, 3)
        dist_coeffs = np.array(info.d)

        # Detect markers on the board.
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, self.dictionary)
        if ids is not None and len(ids) > 0:
            # Estimate the board pose using all detected markers.
            # The function returns rvec and tvec that represent T_camera^board.
            retval, rvec, tvec = cv2.aruco.estimatePoseBoard(
                corners, ids, self.board, camera_matrix, dist_coeffs, None, None
            )
            if retval > 0:
                # Convert the rotation vector to a rotation matrix.
                R_mtx, _ = cv2.Rodrigues(rvec)
                # Check z-axis consistency: expected z-axis is [0, 0, 1].
                estimated_z = R_mtx[:, 2]
                expected_z = np.array([0, 0, 1])
                if np.dot(estimated_z, expected_z) < 0:
                    self.get_logger().warn(f"Z-axis flip detected in {cam_name}. Inverting rotation.")
                    rvec = -rvec
                    R_mtx, _ = cv2.Rodrigues(rvec)
                # Form the 4x4 transformation matrix T_camera^board.
                board_mat = np.eye(4, dtype=np.float64)
                board_mat[:3, :3] = R_mtx
                board_mat[:3, 3] = tvec.flatten()

                # For visualization: Draw detected markers and board axes.
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                cv2.aruco.drawAxis(frame, camera_matrix, dist_coeffs, rvec, tvec, self.marker_length/2)
                cv2.imshow(f"Board Detection - {cam_name}", frame)
                cv2.waitKey(1)
                self.get_logger().info(f"Board detected in {cam_name}: rvec={rvec}, tvec={tvec}")
                return board_mat
        return None

    def robot_pose_callback(self, msg):
        """
        Step 4: Receives the robot's end-effector (gripper) pose from the '/ee_pose' topic.
        
        Process:
          - Converts the received pose (position + quaternion) into a 4x4 transformation matrix T_base^ee.
          - Stores the latest pose.
          - For each camera, attempts to detect the marker board and stores the observation pair:
                (T_base^ee, T_camera^board)
          - Blocks for user confirmation (press Enter) to control data collection.
        """
        pos = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        ori = (msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w)
        current_ee_pose = pose_to_matrix(pos, ori)
        self.latest_ee_pose = current_ee_pose

        # For each camera, detect board pose and store the pair.
        for cam in self.camera_topics.keys():
            board_mat = self.get_board_pose_for_camera(cam)
            if board_mat is not None:
                self.robot_poses[cam].append(current_ee_pose)
                self.board_poses[cam].append(board_mat)
                self.get_logger().info(f"Recorded observation for {cam}: Total pairs = {len(self.robot_poses[cam])}")
        self.get_logger().info("Move the end effector to a new position, then press Enter to confirm.")
        self.request_user_input()

    def request_user_input(self):
        """
        Blocks until the user presses Enter (in the OpenCV window) to confirm the current observation.
        This allows controlled collection of calibration data.
        """
        self.get_logger().info("Press Enter in the OpenCV window to confirm the current pose.")
        while True:
            if cv2.waitKey(1) == 13:  # 13 is ASCII for Enter key.
                self.get_logger().info("Pose confirmed by user.")
                break

    def calibrate_hand_eye_for_camera(self, cam):
        """
        Step 3: Hand–Eye Calibration to solve for X = (T_ee^board)^(-1).
        
        We use the following relationship:
            T_base^board = T_base^ee × T_ee^board
        Rearranged to:
            T_base^ee × (T_ee^board)^(-1) × (T_camera^board)^(-1) = T_base^camera (constant)
        and by taking relative motions:
            A_i = (T_base^ee_i)^(-1) × T_base^ee_{i+1}
            B_i = T_camera^board_i × (T_camera^board_{i+1})^(-1)
        such that:
            A_i * X = X * B_i
        We use OpenCV's calibrateHandEye (Tsai method) to solve for X.
        """
        robot_list = self.robot_poses[cam]
        board_list = self.board_poses[cam]
        if len(robot_list) < self.required_pairs + 1:
            self.get_logger().warn(f"Not enough observations for {cam}: {len(robot_list)} pairs collected.")
            return None

        A_list = []  # Relative motions of the robot (gripper).
        B_list = []  # Relative motions of the board in the camera frame.
        for i in range(len(robot_list) - 1):
            # A = (T_base^ee_i)^(-1) * T_base^ee_{i+1}
            A = np.linalg.inv(robot_list[i]) @ robot_list[i+1]
            # B = T_camera^board_i * (T_camera^board_{i+1})^(-1)
            B = board_list[i] @ np.linalg.inv(board_list[i+1])
            # Convert to rotation and translation vectors.
            rA, tA = matrix_to_rvec_tvec(A)
            rB, tB = matrix_to_rvec_tvec(B)
            A_list.append((rA, tA))
            B_list.append((rB, tB))

        # Separate rotation and translation components.
        rvecs_A = np.array([a[0] for a in A_list], dtype=np.float64)
        tvecs_A = np.array([a[1] for a in A_list], dtype=np.float64)
        rvecs_B = np.array([b[0] for b in B_list], dtype=np.float64)
        tvecs_B = np.array([b[1] for b in B_list], dtype=np.float64)

        # Use the Tsai method for hand–eye calibration.
        flags = cv2.CALIB_HAND_EYE_TSAI
        R_X, t_X = cv2.calibrateHandEye(
            rvecs_A, tvecs_A, rvecs_B, tvecs_B, method=flags
        )
        # Form the transformation X = (T_ee^board)^(-1).
        X = np.eye(4, dtype=np.float64)
        X[:3, :3] = np.reshape(R_X, (3, 3))
        X[:3, 3] = t_X.ravel()
        return X

    def compute_camera_pose_in_base(self, cam):
        """
        Step 4: Compute the camera-to-base transformation.
        
        Equation:
            T_base^camera = T_base^ee_latest × X × (T_camera^board_latest)^(-1)
        where:
            - T_base^ee_latest is the latest end-effector pose (from robot kinematics).
            - X is the transformation computed from hand–eye calibration: X = (T_ee^board)^(-1).
            - T_camera^board_latest is the latest board pose in the camera frame.
        """
        if self.latest_ee_pose is None:
            self.get_logger().warn("No end-effector pose available!")
            return None
        if self.X_transform[cam] is None:
            self.get_logger().warn(f"Hand-eye calibration not done for {cam}.")
            return None
        if len(self.board_poses[cam]) == 0:
            self.get_logger().warn(f"No board observation available for {cam}.")
            return None

        T_cam_board = self.board_poses[cam][-1]
        T_board_cam = np.linalg.inv(T_cam_board)
        T_base_camera = self.latest_ee_pose @ self.X_transform[cam] @ T_board_cam
        return T_base_camera

    def publish_camera_pose(self, cam, T_cam_base):
        """
        Publishes the computed camera pose (T_base^camera) as a PoseStamped message.
        Also logs the translation and Euler angles (roll, pitch, yaw).
        """
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame

        t = T_cam_base[:3, 3]
        msg.pose.position.x = float(t[0])
        msg.pose.position.y = float(t[1])
        msg.pose.position.z = float(t[2])

        quat = R_scipy.from_matrix(T_cam_base[:3, :3]).as_quat()
        msg.pose.orientation.x = float(quat[0])
        msg.pose.orientation.y = float(quat[1])
        msg.pose.orientation.z = float(quat[2])
        msg.pose.orientation.w = float(quat[3])

        self.camera_pose_publishers[cam].publish(msg)
        rpy, xyz = matrix_to_rpy_xyz(T_cam_base)
        self.get_logger().info(f"Published {cam} pose in base frame:\nTranslation: {xyz}\nRPY: {rpy}")

    def broadcast_tf(self, cam, T_cam_base):
        """
        Broadcasts the computed camera pose as a TF transform.
        """
        t = T_cam_base[:3, 3]
        quat = R_scipy.from_matrix(T_cam_base[:3, :3]).as_quat()
        ts = TransformStamped()
        ts.header.stamp = self.get_clock().now().to_msg()
        ts.header.frame_id = self.base_frame
        ts.child_frame_id = f"{cam}_frame"
        ts.transform.translation.x = float(t[0])
        ts.transform.translation.y = float(t[1])
        ts.transform.translation.z = float(t[2])
        ts.transform.rotation.x = float(quat[0])
        ts.transform.rotation.y = float(quat[1])
        ts.transform.rotation.z = float(quat[2])
        ts.transform.rotation.w = float(quat[3])
        self.tf_broadcaster.sendTransform(ts)
        self.get_logger().info(f"Broadcasted TF for {cam}_frame.")

    def timer_callback(self):
        """
        Periodically checks if enough data has been collected for each camera.
        For each camera, if the required number of (T_base^ee, T_camera^board) pairs have been recorded,
        the node performs hand–eye calibration to solve for X = (T_ee^board)^(-1).
        Then, using the latest observation, it computes the camera-to-base pose:
            T_base^camera = T_base^ee_latest × X × (T_camera^board_latest)^(-1)
        Finally, it publishes the camera pose and broadcasts the corresponding TF.
        """
        all_calibrated = True
        for cam in self.camera_topics.keys():
            if not self.calibrated[cam]:
                if len(self.robot_poses[cam]) >= self.required_pairs + 1:
                    self.get_logger().info(f"Calibrating hand–eye for {cam} ...")
                    X = self.calibrate_hand_eye_for_camera(cam)
                    if X is not None:
                        self.X_transform[cam] = X
                        self.calibrated[cam] = True
                        self.get_logger().info(f"Calibration complete for {cam}. X = (T_ee^board)^-1:\n{X}")
                else:
                    all_calibrated = False

        if all_calibrated:
            self.get_logger().info("All cameras calibrated. Computing camera-to-base poses.")
            for cam in self.camera_topics.keys():
                T_cam_base = self.compute_camera_pose_in_base(cam)
                if T_cam_base is not None:
                    self.get_logger().info(f"Computed T_base^camera for {cam}:\n{T_cam_base}")
                    self.publish_camera_pose(cam, T_cam_base)
                    self.broadcast_tf(cam, T_cam_base)
            self.get_logger().info("Final calibration complete. Press any key in the OpenCV window to exit.")
            cv2.waitKey(0)
            rclpy.shutdown()

    def visualize_callback(self):
        """
        Visualization callback:
          - Displays the preprocessed grayscale images for each camera.
          - Useful for debugging marker board detection.
        """
        for cam, frame in self.camera_images.items():
            if frame is None:
                continue
            gray = self.preprocess_image(frame)
            cv2.imshow(f"Filtered Image - {cam}", gray)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = CameraRobotCalibrationBoard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
