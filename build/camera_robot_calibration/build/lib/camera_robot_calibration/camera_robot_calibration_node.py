#!/usr/bin/env python3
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

def pose_to_matrix(position, orientation):
    """
    Convert a position (x, y, z) and quaternion (x, y, z, w)
    into a 4x4 homogeneous transformation matrix.
    """
    r = R_scipy.from_quat(orientation).as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r
    mat[:3, 3] = position
    return mat

def rvec_tvec_to_matrix(rvec, tvec):
    """
    Convert an OpenCV rotation vector (rvec) and translation (tvec)
    into a 4x4 homogeneous transformation matrix.
    """
    R_mtx, _ = cv2.Rodrigues(rvec)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_mtx
    mat[:3, 3] = tvec
    return mat

def matrix_to_rvec_tvec(mat):
    """
    Convert a 4x4 homogeneous transformation matrix to (rvec, tvec).
    """
    R_mtx = mat[:3, :3]
    tvec = mat[:3, 3]
    rvec, _ = cv2.Rodrigues(R_mtx)
    return rvec.flatten(), tvec

def matrix_to_rpy_xyz(mat):
    """
    Convert a 4x4 matrix to roll, pitch, yaw and translation.
    """
    R_mat = mat[:3, :3]
    rpy = R_scipy.from_matrix(R_mat).as_euler('xyz', degrees=False)
    xyz = mat[:3, 3]
    return rpy, xyz

class CameraRobotCalibration(Node):
    def __init__(self):
        super().__init__('multi_camera_aruco_stitched')
        self.bridge = CvBridge()
        self.marker_length = 0.065  # (meters) Adjust to your marker's actual size

        # Define topics for the three cameras.
        self.camera_topics = {
            'camera_1': {
                'image': '/cameras/camera_1/camera_1/color/image_raw',
                'info': '/cameras/camera_1/camera_1/color/camera_info'
            },
            'camera_2': {
                'image': '/cameras/camera_2/camera_2/color/image_raw',
                'info': '/cameras/camera_2/camera_2/color/camera_info'
            },
            'camera_3': {
                'image': '/cameras/camera_3/camera_3/color/image_raw',
                'info': '/cameras/camera_3/camera_3/color/camera_info'
            }
        }

        self.camera_images = {}    # Latest images from cameras.
        self.camera_infos = {}     # Camera calibration info.

        # For each camera, record calibration data: pairs of (end‐effector pose, marker pose)
        self.robot_poses_per_camera = {cam: [] for cam in self.camera_topics.keys()}
        self.marker_poses = {cam: [] for cam in self.camera_topics.keys()}
        self.camera_transformations = {}  # To store T_cam^g (gripper-to-camera) for each camera.

        self.calibrated = {cam: False for cam in self.camera_topics.keys()}
        self.required_pairs = 9  # (10 positions give 9 relative motions for calibration)

        # Instead of subscribing to a separate robot_base_pose,
        # we use the /ee_pose messages (assumed to be in the robot base frame)
        self.latest_ee_pose = None  # This will hold the latest end-effector (gripper) pose.

        self.create_subscription(PoseStamped, '/ee_pose', self.robot_pose_callback, 10)

        # Subscribe to camera images and camera info.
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

        # Create publishers for each camera's final pose.
        qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.camera_pose_publishers = {
            cam: self.create_publisher(PoseStamped, f"/{cam}_pose", qos)
            for cam in self.camera_topics.keys()
        }

        # Create a TransformBroadcaster to send out TF transforms.
        self.tf_broadcaster = TransformBroadcaster(self)

        # Set the robot base frame (e.g., "panda_link0")
        self.base_frame = "panda_link0"

        self.get_logger().info("ROS2 Node initialized, waiting for data...")
        self.timer = self.create_timer(0.1, self.visualize_callback)
        self.calibration_timer = self.create_timer(1.0, self.timer_callback)

    def image_callback(self, msg, cam_name):
        self.camera_images[cam_name] = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.get_logger().info(f"📸 Image received from {cam_name}")

    def info_callback(self, msg, cam_name):
        self.camera_infos[cam_name] = msg

    def preprocess_image(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def get_marker_pose_for_camera(self, cam_name):
        if cam_name not in self.camera_images or cam_name not in self.camera_infos:
            return None
        frame = self.camera_images[cam_name]
        info = self.camera_infos[cam_name]
        gray = self.preprocess_image(frame)
        camera_matrix = np.array(info.k).reshape(3, 3)
        dist_coeffs = np.array(info.d)
        aruco_dicts = {
            "DICT_4X4_50": cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50),
            "DICT_4X4_100": cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_100),
            "DICT_5X5_50": cv2.aruco.Dictionary_get(cv2.aruco.DICT_5X5_50),
            "DICT_5X5_100": cv2.aruco.Dictionary_get(cv2.aruco.DICT_5X5_100),
            "DICT_6X6_50": cv2.aruco.Dictionary_get(cv2.aruco.DICT_6X6_50),
            "DICT_6X6_250": cv2.aruco.Dictionary_get(cv2.aruco.DICT_6X6_250),
            "DICT_7X7_50": cv2.aruco.Dictionary_get(cv2.aruco.DICT_7X7_50),
            "DICT_7X7_250": cv2.aruco.Dictionary_get(cv2.aruco.DICT_7X7_250),
        }
        parameters = cv2.aruco.DetectorParameters_create()
        for dict_name, dictionary in aruco_dicts.items():
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
            if ids is not None and len(ids) > 0:
                _, rvecs, tvecs = cv2.aruco.estimatePoseSingleMarkers(
                    corners, self.marker_length, camera_matrix, dist_coeffs
                )
                rvec = rvecs[0][0]
                tvec = tvecs[0][0]
                marker_mat = rvec_tvec_to_matrix(rvec, tvec)
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                cv2.imshow(f"Detected Marker - {cam_name}", frame)
                cv2.waitKey(1)
                self.get_logger().info(f"✅ Marker in {cam_name} dict={dict_name}, rvec={rvec}, tvec={tvec}")
                return marker_mat
        return None

    def robot_pose_callback(self, msg):
        # The /ee_pose message is assumed to be expressed in the robot base frame.
        pos = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        ori = (msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w)
        current_ee_pose = pose_to_matrix(pos, ori)
        # Also, save the latest ee pose for computing the final camera pose.
        self.latest_ee_pose = current_ee_pose

        # For each camera, try to detect the marker and record the pair.
        for cam in self.camera_topics.keys():
            marker_mat = self.get_marker_pose_for_camera(cam)
            if marker_mat is not None:
                self.robot_poses_per_camera[cam].append(current_ee_pose)
                self.marker_poses[cam].append(marker_mat)
                self.get_logger().info(
                    f"✅ {cam} - Position {len(self.robot_poses_per_camera[cam])} recorded.\nRobot:\n{current_ee_pose}\nMarker:\n{marker_mat}"
                )
        self.get_logger().info("Please move the end effector to the next position. Press Enter to confirm.")
        self.request_user_input()

    def calibrate_hand_eye_for_camera(self, cam):
        """
        Hand–Eye Calibration: Solve for T_cam^g (transform from gripper to camera)
        using the AX = XB formulation.
        """
        robot_list = self.robot_poses_per_camera[cam]
        marker_list = self.marker_poses[cam]
        if len(robot_list) < self.required_pairs + 1:
            self.get_logger().warn(f"Not enough data for {cam}: {len(robot_list)} pose pairs collected.")
            return None
        R_gripper2base, t_gripper2base = [], []
        R_target2cam, t_target2cam = [], []
        # For each consecutive pair, compute relative motions.
        for i in range(len(robot_list) - 1):
            A = np.linalg.inv(robot_list[i]) @ robot_list[i+1]  # Relative motion of the gripper (ee)
            rA, tA = matrix_to_rvec_tvec(A)
            B = np.linalg.inv(marker_list[i]) @ marker_list[i+1]  # Relative motion of the marker in the camera frame
            rB, tB = matrix_to_rvec_tvec(B)
            R_gripper2base.append(rA)
            t_gripper2base.append(tA)
            R_target2cam.append(rB)
            t_target2cam.append(tB)
        R_gripper2base = np.array(R_gripper2base, dtype=np.float64)
        t_gripper2base = np.array(t_gripper2base, dtype=np.float64)
        R_target2cam = np.array(R_target2cam, dtype=np.float64)
        t_target2cam = np.array(t_target2cam, dtype=np.float64)
        flags = cv2.CALIB_HAND_EYE_TSAI
        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, method=flags
        )
        X = np.eye(4, dtype=np.float64)
        X[:3, :3] = np.reshape(R_cam2gripper, (3, 3))
        X[:3, 3] = t_cam2gripper.ravel()
        return X

    def compute_camera_pose_in_base(self, cam):
        """
        Compute the camera pose in the robot base frame as:
          T_cam_base = T_ee_pose * T_cam^g
        where T_ee_pose is the latest end-effector (gripper) pose (in the robot base frame)
        and T_cam^g is the calibrated hand–eye transform.
        """
        if self.latest_ee_pose is None:
            self.get_logger().warn("No end-effector pose received yet!")
            return None
        if cam in self.camera_transformations:
            T_cam_g = self.camera_transformations[cam]
            return self.latest_ee_pose @ T_cam_g
        return None

    def publish_camera_pose(self, cam, T_cam_base):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        t = T_cam_base[:3, 3]
        msg.pose.position.x = float(t[0])
        msg.pose.position.y = float(t[1])
        msg.pose.position.z = float(t[2])
        R_mat = T_cam_base[:3, :3]
        quat = R_scipy.from_matrix(R_mat).as_quat()
        msg.pose.orientation.x = float(quat[0])
        msg.pose.orientation.y = float(quat[1])
        msg.pose.orientation.z = float(quat[2])
        msg.pose.orientation.w = float(quat[3])
        self.camera_pose_publishers[cam].publish(msg)
        rpy, xyz = matrix_to_rpy_xyz(T_cam_base)
        self.get_logger().info(
            f"Published {cam} pose in base frame:\nTranslation: x={xyz[0]:.3f}, y={xyz[1]:.3f}, z={xyz[2]:.3f}\n"
            f"RPY: roll={rpy[0]:.3f}, pitch={rpy[1]:.3f}, yaw={rpy[2]:.3f}"
        )

    def broadcast_tf(self, cam, T_cam_base):
        t = T_cam_base[:3, 3]
        R_mat = T_cam_base[:3, :3]
        quat = R_scipy.from_matrix(R_mat).as_quat()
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
        # Check that we have collected enough calibration data.
        all_calibrated = True
        for cam in self.camera_topics.keys():
            if not self.calibrated[cam]:
                if len(self.robot_poses_per_camera[cam]) >= self.required_pairs + 1:
                    self.get_logger().info(f"Starting hand–eye calibration for {cam}...")
                    X = self.calibrate_hand_eye_for_camera(cam)
                    if X is not None:
                        self.camera_transformations[cam] = X
                        self.calibrated[cam] = True
                        self.get_logger().info(f"=== Hand–Eye Calibration Result for {cam} ===")
                        self.get_logger().info(f"Full 4x4:\n{X}")
                        print(f"=== Hand–Eye Calibration Result for {cam} ===")
                        print("Full 4x4:\n", X)
                else:
                    all_calibrated = False

        if all_calibrated:
            self.get_logger().info("All cameras calibrated.")
            for cam in self.camera_topics.keys():
                T_cam_base = self.compute_camera_pose_in_base(cam)
                if T_cam_base is not None:
                    self.get_logger().info(f"--- Camera {cam} pose in robot base ---")
                    self.get_logger().info(f"Full 4x4:\n{T_cam_base}")
                    print(f"--- Camera {cam} pose in robot base ---")
                    print("Full 4x4:\n", T_cam_base)
                    self.publish_camera_pose(cam, T_cam_base)
                    self.broadcast_tf(cam, T_cam_base)
            self.get_logger().info("Final calibration complete. Press any key in the OpenCV window to exit.")
            cv2.waitKey(0)
            rclpy.shutdown()

    def visualize_callback(self):
        stitched_images = []
        for cam_name, frame in self.camera_images.items():
            if frame is None:
                continue
            gray = self.preprocess_image(frame)
            target_height = 480
            aspect_ratio = frame.shape[1] / frame.shape[0]
            new_width = int(target_height * aspect_ratio)
            resized_frame = cv2.resize(frame, (new_width, target_height))
            stitched_images.append(resized_frame)
            cv2.imshow(f'Filtered Image - {cam_name}', gray)
        if len(stitched_images) == len(self.camera_topics):
            stitched_frame = cv2.hconcat(stitched_images)
            screen_res = (1280, 720)
            scale_factor = min(screen_res[0] / stitched_frame.shape[1],
                               screen_res[1] / stitched_frame.shape[0])
            new_size = (int(stitched_frame.shape[1] * scale_factor),
                        int(stitched_frame.shape[0] * scale_factor))
            resized_frame = cv2.resize(stitched_frame, new_size, interpolation=cv2.INTER_AREA)
            cv2.imshow('Stitched Camera View', resized_frame)
            cv2.waitKey(1)

    def request_user_input(self):
        self.get_logger().info("Please move the end effector to the next position. Press Enter to confirm.")
        while True:
            if cv2.waitKey(1) == 13:  # Enter key
                self.get_logger().info("Position confirmed!")
                break

def main(args=None):
    rclpy.init(args=args)
    node = CameraRobotCalibration()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.camera_images:
            for cam, img in node.camera_images.items():
                if img is not None:
                    cv2.imshow(f"Final Output - {cam}", img)
            cv2.waitKey(0)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
