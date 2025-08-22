#!/usr/bin/env python3
"""
This node implements a robust hand–eye calibration procedure to determine each camera’s extrinsic parameters
(i.e. its pose in the robot base frame) relative to a Franka Emika robot. The overall strategy is to use
a fixed ArUco marker attached to the robot’s end effector, and then combine the following steps:

1. Intrinsic Calibration:
   - Assumes each camera is calibrated beforehand.
   - Camera intrinsics (focal length, principal point, distortion coefficients) are received via ROS topics.

2. Marker Detection & Pose Estimation:
   - For each camera image, detect the ArUco marker using OpenCV.
   - Use the PnP algorithm (solvePnP through estimatePoseSingleMarkers) to compute the marker's pose relative to the camera,
     denoted as T_camera^marker.
   - The marker coordinate system is assumed to have its origin at the marker's center and its z-axis pointing outwards.
   - A consistency check is applied to ensure the z-axis of the detected pose is in the correct direction. If the
     dot product between the estimated z-axis and the expected [0,0,1] vector is negative, the rotation is inverted.

3. Relating the Marker to the End Effector:
   - Because the marker is rigidly attached to the robot’s end effector, there is a fixed transformation T_ee^marker.
   - Instead of manual measurement, we collect multiple observations:
       • T_base^ee: end effector (gripper) pose from the robot’s kinematics (in the robot base frame).
       • T_camera^marker: marker pose estimated from each camera image.
   - We set up the relation: T_base^marker = T_base^ee × T_ee^marker.
     Since we can indirectly determine T_base^marker via the camera observations, we use a hand–eye calibration algorithm
     (Tsai–Lenz method) to solve for X = (T_ee^marker)^(-1).
   - In our formulation, X is computed using relative motions:
       A_i = (T_base^ee_i)^(-1) * T_base^ee_{i+1}   and
       B_i = T_camera^marker_i * (T_camera^marker_{i+1})^(-1)
     then, the hand–eye calibration routine minimizes the error in the equation A_i * X = X * B_i.

4. Computing the Camera-to-Base Transformation:
   - Once X (which is (T_ee^marker)^(-1)) is known, the camera’s pose relative to the base is given by:
       T_base^camera = T_base^ee (latest observation) × X × (T_camera^marker (latest))^(-1)
     This chain corresponds to:
         T_base^camera = T_base^ee × (T_ee^marker)^(-1) × (T_camera^marker)^(-1)
   - T_base^ee is obtained from the robot kinematics (/ee_pose topic) and T_camera^marker is estimated from the image.

5. Determining Relative Camera Alignments:
   - Once each camera’s pose in the base frame is computed, you can compute relative transforms between cameras.
   - For example, T_camera1^camera2 = (T_base^camera1)^(-1) × T_base^camera2.
   - (This step is not explicitly implemented here, but the published base poses can be used for further analysis.)

Assumptions:
  - The robot publishes the end effector (gripper) pose on the '/ee_pose' topic, expressed in the robot base frame.
  - The ArUco marker is of known size (marker_length, here set to 0.065 meters).
  - Camera intrinsic parameters are published on the appropriate topics.
  - A blocking user input (pressing Enter in an OpenCV window) is used to confirm each new pose is recorded.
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

# ----------------------------------------------------------------
# Utility Functions
# ----------------------------------------------------------------

def pose_to_matrix(position, orientation):
    """
    Convert a position (x, y, z) and quaternion (x, y, z, w)
    into a 4x4 homogeneous transformation matrix.
    
    Equation:
      T = [ R    t ]
          [ 0  0 0  1 ]
    where R is the rotation matrix obtained from the quaternion.
    
    Expected:
      - 'position' is a tuple (x, y, z) from the robot pose.
      - 'orientation' is a tuple (x, y, z, w) representing the quaternion.
    """
    r = R_scipy.from_quat(orientation).as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r
    mat[:3, 3] = position
    return mat

def rvec_tvec_to_matrix(rvec, tvec):
    """
    Convert an OpenCV rotation vector (rvec) and translation vector (tvec)
    into a 4x4 homogeneous transformation matrix.
    
    Uses:
      cv2.Rodrigues(rvec) to convert to a rotation matrix.
    """
    R_mtx, _ = cv2.Rodrigues(rvec)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_mtx
    mat[:3, 3] = tvec.flatten()
    return mat

def matrix_to_rvec_tvec(mat):
    """
    Convert a 4x4 homogeneous transformation matrix into a rotation vector and translation vector.
    
    Uses:
      cv2.Rodrigues() on the rotation part of the matrix.
    """
    R_mtx = mat[:3, :3]
    tvec = mat[:3, 3]
    rvec, _ = cv2.Rodrigues(R_mtx)
    return rvec.flatten(), tvec

def matrix_to_rpy_xyz(mat):
    """
    Convert a 4x4 transformation matrix into roll, pitch, yaw (RPY) and translation (xyz).
    
    Expected:
      - Returns the Euler angles (in radians) and translation vector.
    """
    R_mat = mat[:3, :3]
    rpy = R_scipy.from_matrix(R_mat).as_euler('xyz', degrees=False)
    xyz = mat[:3, 3]
    return rpy, xyz

# ----------------------------------------------------------------
# ROS2 Node for Full Hand–Eye Calibration and Camera-to-Base Transformation
# ----------------------------------------------------------------
class CameraRobotCalibration(Node):
    def __init__(self):
        super().__init__('camera_robot_calibration')
        self.bridge = CvBridge()
        
        # Marker parameters (set to known value)
        self.marker_length = 0.065  # Marker size in meters (adjust as necessary)

        # -------------------------------------------
        # Step 1: Intrinsic Calibration
        # -------------------------------------------
        # Subscribe to each camera's image and camera_info topics.
        # The camera_info messages provide intrinsic calibration data.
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
        self.camera_images = {}   # Latest received images for each camera.
        self.camera_infos = {}    # Latest CameraInfo messages (intrinsics) for each camera.

        # -------------------------------------------
        # Step 3: Data Collection for Hand–Eye Calibration
        # -------------------------------------------
        # We will collect pairs of:
        #   T_base^ee : End-effector (gripper) pose (from robot kinematics)
        #   T_camera^marker : Marker pose (from image detection via PnP)
        # for each camera.
        self.robot_poses = {cam: [] for cam in self.camera_topics.keys()}
        self.marker_poses = {cam: [] for cam in self.camera_topics.keys()}
        # X will represent (T_ee^marker)^(-1). It is the unknown transformation from the end effector
        # to the marker that we solve for using a hand–eye calibration method.
        self.X_transform = {cam: None for cam in self.camera_topics.keys()}
        self.calibrated = {cam: False for cam in self.camera_topics.keys()}
        self.required_pairs = 9  # Collect at least 10 observations (resulting in 9 relative motion pairs).

        # -------------------------------------------
        # Step 4: Robot Kinematics
        # -------------------------------------------
        # Subscribe to the end-effector (gripper) pose. It is assumed that this pose is published in the robot base frame.
        self.latest_ee_pose = None
        self.create_subscription(PoseStamped, '/ee_pose', self.robot_pose_callback, 10)

        # Subscribe to the camera image and camera info topics.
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

        # -------------------------------------------
        # Publishers and TF Broadcaster
        # -------------------------------------------
        # Publishers for each camera's computed pose (in the robot base frame).
        qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.camera_pose_publishers = {
            cam: self.create_publisher(PoseStamped, f"/{cam}_pose", qos)
            for cam in self.camera_topics.keys()
        }
        # TF broadcaster for publishing transforms.
        self.tf_broadcaster = TransformBroadcaster(self)
        self.base_frame = "panda_link0"  # Robot base frame name

        self.get_logger().info("Camera-Robot Calibration Node initialized. Waiting for data...")

        # Timers for periodic visualization and calibration processing.
        self.visualize_timer = self.create_timer(0.1, self.visualize_callback)
        self.calibration_timer = self.create_timer(1.0, self.timer_callback)

    # ----------------------------------------------------------------
    # Callback Functions and Processing Methods
    # ----------------------------------------------------------------

    def image_callback(self, msg, cam_name):
        """
        Receives raw images from cameras, converts to OpenCV format, and stores them.
        """
        self.camera_images[cam_name] = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.get_logger().info(f"Image received from {cam_name}")

    def info_callback(self, msg, cam_name):
        """
        Receives camera calibration information (intrinsics) and stores them.
        """
        self.camera_infos[cam_name] = msg

    def preprocess_image(self, frame):
        """
        Convert image to grayscale and apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        for improved marker detection.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def get_marker_pose_for_camera(self, cam_name):
        """
        Step 2: Marker Detection & Pose Estimation.
        - Detect the ArUco marker using cv2.aruco.detectMarkers.
        - Estimate the marker's pose (T_camera^marker) using cv2.aruco.estimatePoseSingleMarkers.
        - Check the marker coordinate consistency: the marker's z-axis is expected to point outward (i.e. [0, 0, 1]).
          If the estimated z-axis (third column of the rotation matrix) is opposite, invert the rotation vector.
        
        Returns:
            T_camera^marker : 4x4 homogeneous transformation matrix representing the marker pose in the camera frame.
            
        Expected:
            - The marker's size is known (self.marker_length).
            - Camera intrinsics (camera_matrix and distortion coefficients) are obtained from the CameraInfo.
        """
        # Ensure image and info exist for the camera.
        if cam_name not in self.camera_images or cam_name not in self.camera_infos:
            return None

        frame = self.camera_images[cam_name]
        info = self.camera_infos[cam_name]
        gray = self.preprocess_image(frame)

        # Reshape intrinsic matrix from the CameraInfo.
        camera_matrix = np.array(info.k).reshape(3, 3)
        dist_coeffs = np.array(info.d)

        # Choose an ArUco dictionary. Here we use DICT_4X4_50.
        aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters_create()

        # Detect markers in the preprocessed (gray) image.
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
        if ids is not None and len(ids) > 0:
            # Estimate pose for the first detected marker.
            ret = cv2.aruco.estimatePoseSingleMarkers(corners, self.marker_length, camera_matrix, dist_coeffs)
            # ret[0] contains detection status, ret[1] rotation vectors, ret[2] translation vectors.
            if ret[0] is None:
                return None

            rvec = ret[1][0][0]  # Extract rotation vector of the marker.
            tvec = ret[2][0][0]  # Extract translation vector of the marker.

            # Convert rvec to a rotation matrix.
            R_mtx, _ = cv2.Rodrigues(rvec)
            # Extract the estimated z-axis (third column) from the rotation matrix.
            estimated_z = R_mtx[:, 2]
            # Define the expected z-axis (pointing outwards from the marker).
            expected_z = np.array([0, 0, 1])
            # If the dot product is negative, a flip is detected.
            if np.dot(estimated_z, expected_z) < 0:
                self.get_logger().warn(f"Z-axis flip detected in {cam_name}. Inverting rotation.")
                rvec = -rvec
                R_mtx, _ = cv2.Rodrigues(rvec)

            # Form the 4x4 transformation matrix for T_camera^marker.
            marker_mat = np.eye(4, dtype=np.float64)
            marker_mat[:3, :3] = R_mtx
            marker_mat[:3, 3] = tvec.flatten()

            # For visualization: draw detected markers on the frame.
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.imshow(f"Marker Detection - {cam_name}", frame)
            cv2.waitKey(1)
            self.get_logger().info(f"Marker detected in {cam_name}: rvec={rvec}, tvec={tvec}")
            return marker_mat

        return None

    def robot_pose_callback(self, msg):
        """
        Step 4: Receive and record the end-effector (gripper) pose.
        
        Expected:
          - The '/ee_pose' topic provides the robot's end effector pose in the base frame.
          - The pose includes both position and orientation (as a quaternion).
          
        Process:
          - Convert the received pose into a 4x4 homogeneous transformation matrix (T_base^ee).
          - Store the latest pose.
          - For each camera, attempt to detect the marker and record the pair (T_base^ee, T_camera^marker).
          - Wait for user confirmation (press Enter in OpenCV window) before accepting the pose.
        """
        pos = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        ori = (msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w)
        current_ee_pose = pose_to_matrix(pos, ori)
        self.latest_ee_pose = current_ee_pose

        # For each camera, detect marker and store the observation pair.
        for cam in self.camera_topics.keys():
            marker_mat = self.get_marker_pose_for_camera(cam)
            if marker_mat is not None:
                self.robot_poses[cam].append(current_ee_pose)
                self.marker_poses[cam].append(marker_mat)
                self.get_logger().info(
                    f"Recorded observation for {cam}: Total pairs = {len(self.robot_poses[cam])}"
                )

        self.get_logger().info("Move the end effector to a new position and then press Enter to confirm recording.")
        self.request_user_input()

    def request_user_input(self):
        """
        Blocks until the user presses Enter in the OpenCV window.
        This allows for controlled collection of calibration data.
        """
        self.get_logger().info("Press Enter in the OpenCV window to confirm the current pose.")
        while True:
            if cv2.waitKey(1) == 13:  # ASCII code for Enter key is 13.
                self.get_logger().info("Pose confirmed by user.")
                break

    def calibrate_hand_eye_for_camera(self, cam):
        """
        Step 3: Hand–Eye Calibration to solve for X = (T_ee^marker)^(-1).

        Our calibration equation is based on:
            T_base^marker = T_base^ee × T_ee^marker
        Rearranged (and taking inverses) we want:
            T_base^ee × (T_ee^marker)^(-1) × (T_camera^marker)^(-1) = T_base^camera (constant)

        To solve for X = (T_ee^marker)^(-1), we use relative motions:
            A_i = (T_base^ee_i)^(-1) × T_base^ee_{i+1}
            B_i = T_camera^marker_i × (T_camera^marker_{i+1})^(-1)
        Such that:
            A_i * X = X * B_i

        We use OpenCV's calibrateHandEye with the Tsai method.
        """
        robot_list = self.robot_poses[cam]
        marker_list = self.marker_poses[cam]
        if len(robot_list) < self.required_pairs + 1:
            self.get_logger().warn(f"Not enough observations for {cam}: {len(robot_list)} pairs collected.")
            return None

        # Compute relative motions for robot (A_i) and marker (B_i)
        A_list = []  # Relative gripper motions.
        B_list = []  # Relative marker motions in camera frame.
        for i in range(len(robot_list) - 1):
            # A = (T_base^ee_i)^{-1} * T_base^ee_{i+1}
            A = np.linalg.inv(robot_list[i]) @ robot_list[i+1]
            # B = T_camera^marker_i * (T_camera^marker_{i+1})^{-1}
            B = marker_list[i] @ np.linalg.inv(marker_list[i+1])
            # Convert the 4x4 relative motions into rotation vectors and translation vectors.
            rA, tA = matrix_to_rvec_tvec(A)
            rB, tB = matrix_to_rvec_tvec(B)
            A_list.append((rA, tA))
            B_list.append((rB, tB))

        # Separate the rotation and translation components for each list.
        rvecs_A = np.array([a[0] for a in A_list], dtype=np.float64)
        tvecs_A = np.array([a[1] for a in A_list], dtype=np.float64)
        rvecs_B = np.array([b[0] for b in B_list], dtype=np.float64)
        tvecs_B = np.array([b[1] for b in B_list], dtype=np.float64)

        # Use OpenCV's hand–eye calibration method (Tsai) to solve for X.
        flags = cv2.CALIB_HAND_EYE_TSAI
        R_X, t_X = cv2.calibrateHandEye(
            rvecs_A, tvecs_A, rvecs_B, tvecs_B, method=flags
        )
        # Form the homogeneous transformation X = (T_ee^marker)^(-1)
        X = np.eye(4, dtype=np.float64)
        X[:3, :3] = np.reshape(R_X, (3, 3))
        X[:3, 3] = t_X.ravel()
        return X

    def compute_camera_pose_in_base(self, cam):
        """
        Step 4: Compute the camera-to-base transformation using the derived chain.
        
        Equation:
            T_base^camera = T_base^ee_latest × X × (T_camera^marker_latest)^{-1}
        where:
            - T_base^ee_latest: The latest end-effector (gripper) pose (in the robot base frame).
            - X: The transformation (T_ee^marker)^(-1) obtained from hand–eye calibration.
            - T_camera^marker_latest: The most recent marker pose from the camera (via pose estimation).
        """
        if self.latest_ee_pose is None:
            self.get_logger().warn("No end-effector pose available yet!")
            return None
        if self.X_transform[cam] is None:
            self.get_logger().warn(f"Hand-eye calibration not completed for {cam}.")
            return None
        if len(self.marker_poses[cam]) == 0:
            self.get_logger().warn(f"No marker observations available for {cam}.")
            return None

        # Use the latest marker pose for the camera.
        T_cam_marker = self.marker_poses[cam][-1]
        # Compute its inverse: T_marker^cam.
        T_marker_cam = np.linalg.inv(T_cam_marker)
        # Compose the chain:
        # T_base^camera = T_base^ee_latest × X × T_marker^cam
        T_base_camera = self.latest_ee_pose @ self.X_transform[cam] @ T_marker_cam
        return T_base_camera

    def publish_camera_pose(self, cam, T_cam_base):
        """
        Publishes the computed camera pose (T_base^camera) as a PoseStamped message.
        Also logs the translation and Euler angles (RPY).
        """
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame

        # Extract translation.
        t = T_cam_base[:3, 3]
        msg.pose.position.x = float(t[0])
        msg.pose.position.y = float(t[1])
        msg.pose.position.z = float(t[2])

        # Extract rotation as quaternion.
        quat = R_scipy.from_matrix(T_cam_base[:3, :3]).as_quat()
        msg.pose.orientation.x = float(quat[0])
        msg.pose.orientation.y = float(quat[1])
        msg.pose.orientation.z = float(quat[2])
        msg.pose.orientation.w = float(quat[3])

        self.camera_pose_publishers[cam].publish(msg)
        rpy, xyz = matrix_to_rpy_xyz(T_cam_base)
        self.get_logger().info(
            f"Published {cam} pose in base frame:\nTranslation: {xyz}\nRPY: {rpy}"
        )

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
        Periodic callback to:
          - Check if enough data (pose pairs) have been collected for each camera.
          - If so, perform hand–eye calibration to solve for X = (T_ee^marker)^(-1) for each camera.
          - Then compute the camera-to-base transformation using:
                T_base^camera = T_base^ee_latest × X × (T_camera^marker_latest)^(-1)
          - Finally, publish the camera pose and broadcast it as a TF.
        """
        all_calibrated = True
        for cam in self.camera_topics.keys():
            if not self.calibrated[cam]:
                if len(self.robot_poses[cam]) >= self.required_pairs + 1:
                    self.get_logger().info(f"Performing hand–eye calibration for {cam} ...")
                    X = self.calibrate_hand_eye_for_camera(cam)
                    if X is not None:
                        self.X_transform[cam] = X
                        self.calibrated[cam] = True
                        self.get_logger().info(f"Calibration for {cam} complete. X (i.e., (T_ee^marker)^-1):\n{X}")
                else:
                    all_calibrated = False

        # When all cameras are calibrated, compute and publish their poses.
        if all_calibrated:
            self.get_logger().info("All cameras calibrated. Computing camera-to-base transformations.")
            for cam in self.camera_topics.keys():
                T_cam_base = self.compute_camera_pose_in_base(cam)
                if T_cam_base is not None:
                    self.get_logger().info(f"Computed T_base^camera for {cam} (4x4 matrix):\n{T_cam_base}")
                    self.publish_camera_pose(cam, T_cam_base)
                    self.broadcast_tf(cam, T_cam_base)
            self.get_logger().info("Final calibration complete. Press any key in the OpenCV window to exit.")
            cv2.waitKey(0)
            rclpy.shutdown()

    def visualize_callback(self):
        """
        Visualization callback for debugging:
          - Displays the preprocessed (CLAHE enhanced) grayscale images for each camera.
        """
        for cam, frame in self.camera_images.items():
            if frame is None:
                continue
            gray = self.preprocess_image(frame)
            cv2.imshow(f"Filtered Image - {cam}", gray)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = CameraRobotCalibration()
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

