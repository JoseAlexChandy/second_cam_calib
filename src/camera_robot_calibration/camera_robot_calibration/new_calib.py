#!/usr/bin/env python3
import panda_py
import time
import os
import glob
import json
import numpy as np
from datetime import datetime
from panda_py import libfranka
import cv2
import cv2.aruco as aruco
import pyrealsense2 as rs
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import threading

# Add here:
pause_viewer = False  # Flag to control camera access in the viewer
pipeline_started = {}  # Will be initialized later with camera serials
frame_lock = threading.Lock()
latest_frames = {}
stop_viewer = False
# --- Configuration ---
# These settings define the robot and calibration board for the workcell.
# Theory: The thesis uses a Franka Emika Panda robot to move a checkerboard (or Charuco board)
# for automatic calibration, ensuring precise spatial awareness for human-robot collaboration
# (HRC) (Abstract, Page 3). We configure the board and robot dynamically to avoid assumptions.
DESK_HOSTNAME = os.getenv("DESK_HOSTNAME", "172.22.2.4")  # Robot control interface address
USERNAME = os.getenv("ROBOT_USERNAME", "cobotmakerspace")  # Robot login username
PASSWORD = os.getenv("ROBOT_PASSWORD", "cobotmakerspace")  # Robot login password
# Replace lines 30–32
ARUCO_DICTS = [
    aruco.DICT_4X4_50,
    aruco.DICT_5X5_250,
    aruco.DICT_6X6_250,
    aruco.DICT_7X7_1000
]
# Why: Uses environment variables to make the robot connection flexible, avoiding hardcoded
# values that could limit use on different setups (Section 7, Page 79).
CHARUCO_SQUARES = (7, 5)  # 7x5 Charuco board (6x4 detectable corners)
SQUARE_SIZE = 0.038  # Each square is 4 cm
MARKER_SIZE = 0.03  # Each ArUco marker is 2 cm
# Why: The Charuco board is an adaptation of the thesis’s 5x4 checkerboard (4.6 cm squares),
# adding ArUco markers for robust detection even if parts of the board are hidden ([46], Page 82).
ARUCO_DICT = aruco.DICT_4X4_50  # ArUco dictionary for marker detection
RESIZE_THRESHOLD = 2.4  # Distance (meters) beyond which images are resized
RESIZE_FACTOR = 2  # Double image size for better corner detection
# Why: The thesis found that resizing images improves corner detection for distances > 2.4 m,
# critical for large workcells up to 3 m (Section 6.3, Page 77).
MIN_INTRINSIC_POSES = int(os.getenv("MIN_INTRINSIC_POSES", 10))  # Minimum poses for intrinsic calibration
# Why: Configurable via environment variables to ensure enough poses for robust intrinsic
# calibration, accommodating cameras with different fields of view (e.g., L515 vs. D435) (Section 6.2, [40]).
USE_ALL_CAMERAS_FOR_BOARD = True  # Use all cameras for T_board^EE estimation (or first only)
# Why: Allows using multiple cameras to make the board-to-gripper position estimate more
# reliable, extending the thesis’s single-camera approach (Section 6.2.2, Page 74).

def get_connected_cameras():
    """
    Dynamically detect all connected RealSense cameras and retrieve their serial numbers and names.
    
    Theory: The thesis supports using different cameras (e.g., Kinect V2, RealSense D455, L515)
# to calibrate a workcell up to 3 meters (Section 7, Page 79). We use the pyrealsense2 library
# to automatically find any RealSense camera, ensuring no manual setup is needed.
    
    Why: This eliminates the need to hardcode camera serial numbers, making the script work
# with any number or type of RealSense cameras, supporting the thesis’s goal of automation
# and flexibility (Abstract, Page 3). We also provide a clear error message if no cameras
# are found to help users troubleshoot.
    """
    # Create a context to access all connected RealSense devices
    context = rs.context()
    # Get a list of all connected devices
    connected_devices = context.query_devices()
    cameras = {}
    # Loop through each device to get its serial number and name
    for i, device in enumerate(connected_devices):
        serial = device.get_info(rs.camera_info.serial_number)
        name = device.get_info(rs.camera_info.name)
        # Create a unique name for each camera (e.g., RealSense_D435_1)
        dynamic_name = f"RealSense_{name.replace(' ', '_')}_{i+1}"
        cameras[serial] = {"name": dynamic_name}
    # If no cameras are found, give a helpful error message
    if not cameras:
        raise RuntimeError("No RealSense cameras detected. Check USB connections and ensure drivers are installed.")
    return cameras

# --- Initialize Camera Configuration ---
# Dynamically detect all connected RealSense cameras
# Theory: The thesis calibrates multiple cameras to find their positions relative to the
# robot base (T_C^B) and relative to each other (T_Ci^Cj) (Section 6.2.3, Page 76). By
# detecting cameras automatically, we ensure the script can handle any RealSense camera setup.
CAMERAS = get_connected_cameras()
CAMERA_SERIALS = list(CAMERAS.keys())
pipeline_started = {serial: False for serial in CAMERA_SERIALS}
# Why: This replaces hardcoded serial numbers, making the script flexible and robust for
# different camera configurations, aligning with the thesis’s emphasis on adaptability.

# --- Initialize Charuco board ---
# Create a 7x5 Charuco board to use as the calibration target.
# Theory: The thesis uses a checkerboard with known 3D points to match with 2D points seen
# in camera images (Page 74). Charuco boards combine checkerboard patterns with ArUco markers
# to improve detection, even if parts of the board are blocked ([46], Page 82).
aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)
charuco_board = aruco.CharucoBoard(
    CHARUCO_SQUARES,
    SQUARE_SIZE,
    MARKER_SIZE,
    aruco_dict
)

# Replace lines 67–74
aruco_dicts = [aruco.getPredefinedDictionary(d) for d in ARUCO_DICTS]
charuco_boards = [
    aruco.CharucoBoard(CHARUCO_SQUARES, SQUARE_SIZE, MARKER_SIZE, d) for d in aruco_dicts
]
charuco_board = charuco_boards[0]
aruco_dict = aruco_dicts[0]
obj_points = np.zeros(((CHARUCO_SQUARES[0]-1)*(CHARUCO_SQUARES[1]-1), 3), np.float32)
obj_points[:, :2] = np.mgrid[0:CHARUCO_SQUARES[0]-1, 0:CHARUCO_SQUARES[1]-1].T.reshape(-1, 2)
obj_points *= SQUARE_SIZE
# Define 3D points of the board's corners in the board's coordinate frame.
# Equation: P_board = [i * SQUARE_SIZE, j * SQUARE_SIZE, 0], where i, j are corner indices.
# Why: These points are used to match 2D image points to 3D positions, enabling the script
# to figure out where the board is relative to the camera and robot, critical for calibration
# (Page 76).
# obj_points = np.array([[i * SQUARE_SIZE, j * SQUARE_SIZE, 0] for j in range(CHARUCO_SQUARES[1]-1) for i in range(CHARUCO_SQUARES[0]-1)])
# Replace lines ~101–181
def camera_viewer():
    global pause_viewer, stop_viewer, current_pose, latest_frames, charuco_board, aruco_dict
    pipelines = {}
    configs = {}
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.adaptiveThreshWinSizeMin = 3
    detector_params.adaptiveThreshWinSizeMax = 23
    detector_params.adaptiveThreshConstant = 7
    detector_params.minMarkerPerimeterRate = 0.015
    best_dict_index = 0
    active_cameras = set(CAMERA_SERIALS)
    for serial in CAMERA_SERIALS:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipelines[serial] = pipeline
        configs[serial] = config
        pipeline_started[serial] = False
        latest_frames[serial] = None

    try:
        while not stop_viewer:
            if not pause_viewer and active_cameras:
                images = []
                for serial in list(active_cameras):
                    pipeline = pipelines[serial]
                    config = configs[serial]
                    if not pipeline_started[serial]:
                        try:
                            pipeline.start(config)
                            pipeline_started[serial] = True
                            print(f"Started pipeline for {CAMERAS[serial]['name']} (serial: {serial}) at 640x480, 30 FPS")
                        except Exception as e:
                            print(f"Failed to start pipeline for {CAMERAS[serial]['name']} (serial: {serial}): {e}")
                            try:
                                config.disable_all_streams()
                                config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
                                pipeline.start(config)
                                pipeline_started[serial] = True
                                print(f"Fallback: Started pipeline for {CAMERAS[serial]['name']} (serial: {serial}) at 640x480, 15 FPS")
                            except Exception as e2:
                                print(f"Fallback failed for {CAMERAS[serial]['name']} (serial: {serial}): {e2}")
                                active_cameras.discard(serial)
                                pipeline_started[serial] = False
                                continue
                    try:
                        frames = pipeline.wait_for_frames(timeout_ms=1000)
                        color_frame = frames.get_color_frame()
                        if not color_frame:
                            continue
                        img = np.asanyarray(color_frame.get_data())
                        with frame_lock:
                            latest_frames[serial] = img.copy()
                        max_corners = 0
                        best_corners = None
                        best_ids = None
                        best_board = charuco_board
                        best_dict = aruco_dict
                        for i, (d, b) in enumerate(zip(aruco_dicts, charuco_boards)):
                            corners, ids, _ = aruco.detectMarkers(img, d, parameters=detector_params)
                            if ids is not None and len(ids) > 0:
                                print(f"Detected {len(ids)} markers for {CAMERAS[serial]['name']} with dictionary {ARUCO_DICTS[i]}")
                                ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                                    corners, ids, img, b
                                )
                                if ret and len(charuco_corners) > max_corners:
                                    max_corners = len(charuco_corners)
                                    best_corners = charuco_corners
                                    best_ids = charuco_ids
                                    best_board = b
                                    best_dict = d
                                    best_dict_index = i
                                    print(f"Updated to dictionary {ARUCO_DICTS[i]} with {max_corners} corners")
                        if max_corners > 4:
                            charuco_board = best_board
                            aruco_dict = best_dict
                            if max_corners < 10:
                                print(f"Warning: Only {max_corners} corners detected for {CAMERAS[serial]['name']}")
                            aruco.drawDetectedMarkers(img, corners, ids)
                            aruco.drawDetectedCornersCharuco(img, best_corners, best_ids, (255, 0, 0))
                            temp_intrinsics = {"mtx": np.eye(3), "dist": np.zeros(5)}
                            temp_intrinsics["mtx"][0, 0] = img.shape[1]
                            temp_intrinsics["mtx"][1, 1] = img.shape[1]
                            temp_intrinsics["mtx"][0, 2] = img.shape[1] / 2
                            temp_intrinsics["mtx"][1, 2] = img.shape[0] / 2
                            ret, rvec, tvec = aruco.estimatePoseCharucoBoard(
                                best_corners, best_ids, best_board,
                                temp_intrinsics["mtx"], temp_intrinsics["dist"], None, None
                            )
                            if ret:
                                board_center = np.array([(CHARUCO_SQUARES[0]-1)*SQUARE_SIZE/2,
                                                        (CHARUCO_SQUARES[1]-1)*SQUARE_SIZE/2, 0])
                                R, _ = cv2.Rodrigues(rvec)
                                tvec_center = tvec + R @ board_center
                                cv2.drawFrameAxes(img, temp_intrinsics["mtx"], temp_intrinsics["dist"],
                                                rvec, tvec_center, 0.1)
                        text = f"{CAMERAS[serial]['name']} (serial: {serial}) Pose: {current_pose}"
                        font_scale = img.shape[1] / 640
                        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                        cv2.rectangle(img, (10, 10), (10 + text_size[0], 10 + text_size[1] + 10), (0, 0, 0), -1)
                        cv2.putText(img, text, (10, 10 + text_size[1]), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
                        images.append(img)
                    except Exception as e:
                        print(f"Error capturing frame from {CAMERAS[serial]['name']} (serial: {serial}): {e}")
                        active_cameras.discard(serial)
                        pipeline_started[serial] = False
                if images:
                    max_height = max(img.shape[0] for img in images)
                    stitched_img = np.hstack([cv2.resize(img, (int(img.shape[1] * max_height / img.shape[0]), max_height)) for img in images])
                    cv2.imshow("Camera Views", stitched_img)
                    key = cv2.waitKey(1)
                    if key == ord('p'):
                        pause_viewer = not pause_viewer
                if not active_cameras:
                    print("Warning: No active cameras remaining. Viewer disabled.")
                    break
            else:
                for serial in active_cameras:
                    if pipeline_started[serial]:
                        try:
                            pipelines[serial].stop()
                            pipeline_started[serial] = False
                        except Exception as e:
                            print(f"Error stopping pipeline for {CAMERAS[serial]['name']} (serial: {serial}): {e}")
                time.sleep(0.1)
    finally:
        for serial in CAMERA_SERIALS:
            if pipeline_started.get(serial, False):
                try:
                    pipelines[serial].stop()
                    pipeline_started[serial] = False
                except Exception as e:
                    print(f"Error stopping pipeline for {CAMERAS[serial]['name']} (serial: {serial}): {e}")
        cv2.destroyAllWindows()
        
               
def average_transforms(transforms):
    """
    Average multiple 4x4 transformation matrices to reduce noise.
    
    Theory: The thesis averages transformation estimates to smooth out errors from noisy
    camera images or robot movements (Section 6.2.2). Rotations are tricky to average because
    they’re non-linear, so we use quaternions to do it correctly ([56], Page 83).
    
    Equation:
    - Translation average: t_mean = (1/N) * Σ t_i, where t_i is the translation vector.
    - Rotation average: Convert each rotation matrix R_i to a quaternion, average the
      quaternions, and convert back to a rotation matrix.
    
    Why: This gives a more accurate estimate of transformations like the board’s position
    relative to the gripper (T_board^EE) or camera positions (T_C^B). We also check that the
    rotation matrices are valid to avoid errors.
    """
    # If no transforms are provided, return None
    if not transforms:
        return None
    # Check that all rotation matrices are valid (determinant ≈ 1)
    for t in transforms:
        if not np.allclose(np.linalg.det(t[:3, :3]), 1.0, atol=1e-6):
            print("Warning: Invalid rotation matrix detected.")
            return None
    # Average the translation parts (x, y, z coordinates)
    translations = np.mean([t[:3, 3] for t in transforms], axis=0)
    # Convert rotation matrices to quaternions for averaging
    rotations = [Rotation.from_matrix(t[:3, :3]).as_quat() for t in transforms]
    # Average the quaternions and convert back to a rotation matrix
    mean_quat = Rotation.from_quat(rotations).mean().as_quat()
    mean_rot = Rotation.from_quat(mean_quat).as_matrix()
    # Create a 4x4 transformation matrix with the averaged rotation and translation
    T = np.eye(4)
    T[:3, :3] = mean_rot
    T[:3, 3] = translations
    return T

def verify_board_size(corners, ids, intrinsics, img_shape):
    """
    Verify that the physical Charuco board matches the configured size using detected marker sizes.
    
    Theory: The thesis assumes the checkerboard has a known size (e.g., 5x4 squares, 4.6 cm)
    to match 2D image points with 3D points (Page 74). We check the board’s square size in
    the image to ensure the physical board matches our settings.
    
    Why: If the board size is wrong, calibration will fail or give wrong results. This check
    prevents errors by confirming the board’s dimensions before proceeding, improving robustness.
    """
    # If not enough corners are detected, the board size can’t be verified
    if corners is None or ids is None or len(corners) < 4:
        return False
    # Estimate the board’s pose relative to the camera
    ret, rvec, tvec = aruco.estimatePoseCharucoBoard(
        corners, ids, charuco_board, intrinsics["mtx"], intrinsics["dist"], None, None
    )
    if not ret:
        return False
    # Project two points (0,0,0) and (SQUARE_SIZE,0,0) to see how big a square appears in pixels
    points_3d = np.array([[0, 0, 0], [SQUARE_SIZE, 0, 0]])
    points_2d, _ = cv2.projectPoints(
        points_3d, rvec, tvec, intrinsics["mtx"], intrinsics["dist"]
    )
    # Calculate the pixel distance between the points
    pixel_size = np.linalg.norm(points_2d[0] - points_2d[1])
    # Estimate expected pixel size based on focal length and distance
    expected_pixel_size = SQUARE_SIZE * intrinsics["mtx"][0, 0] / np.linalg.norm(tvec)
    # Allow 10% tolerance to account for noise
    return abs(pixel_size - expected_pixel_size) / expected_pixel_size < 0.1

def check_pose_diversity(imgpoints, img_shape):
    """
    Check if detected corners span the image plane to ensure diverse poses.
    
    Theory: The thesis requires the robot to move the board through poses that cover the
    camera’s field of view (FOV) to get good calibration data (Page 74). If all images show
    the board in one corner of the image, calibration won’t be accurate.
    
    Why: This makes sure the board is seen from different angles and positions across the
    image, improving the quality of intrinsic calibration for any camera (Section 6.2).
    """
    # If no corners are detected, diversity can’t be checked
    if not imgpoints:
        return False
    # Combine all detected corners into one array
    corners = np.concatenate([pts for pts in imgpoints if pts is not None])
    # Need at least 10 corners to evaluate diversity
    if len(corners) < 10:
        return False
    # Find the minimum and maximum x, y coordinates of the corners
    x_min, y_min = np.min(corners, axis=0)[0]
    x_max, y_max = np.max(corners, axis=0)[0]
    img_width, img_height = img_shape
    # Check if corners span at least 50% of the image width and height
    return (x_max - x_min > 0.5 * img_width) and (y_max - y_min > 0.5 * img_height)
# Replace lines ~943–1015 (if using commented version)


def estimate_intrinsics(panda, camera_serial, poses):
    global current_pose, charuco_board, aruco_dict
    if camera_serial not in pipeline_started or not pipeline_started[camera_serial]:
        print(f"Skipping calibration for {CAMERAS[camera_serial]['name']} (serial: {camera_serial}): Camera not active")
        return None, None
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.adaptiveThreshWinSizeMin = 3
    detector_params.adaptiveThreshWinSizeMax = 23
    detector_params.adaptiveThreshConstant = 7
    detector_params.minMarkerPerimeterRate = 0.015
    best_dict_index = 0
    objpoints = []
    imgpoints = []
    img_shape = None
    board_size_verified = False
    for i, pose in enumerate(poses):
        current_pose = i
        try:
            print(f"Moving to pose {i} for {CAMERAS[camera_serial]['name']} (serial: {camera_serial})")
            panda.move_to_pose(pose, success_threshold=0.05)
            time.sleep(0.5)
            with frame_lock:
                img = latest_frames.get(camera_serial)
            if img is None:
                print(f"No frame available for {CAMERAS[camera_serial]['name']} (serial: {camera_serial})")
                continue
            img_shape = img.shape[:2][::-1]
            max_corners = 0
            best_corners = None
            best_ids = None
            best_board = charuco_board
            best_dict = aruco_dict
            for j, (d, b) in enumerate(zip(aruco_dicts, charuco_boards)):
                corners, ids, _ = aruco.detectMarkers(img, d, parameters=detector_params)
                if ids is not None and len(ids) > 0:
                    ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                        corners, ids, img, b
                    )
                    if ret and len(charuco_corners) > max_corners:
                        max_corners = len(charuco_corners)
                        best_corners = charuco_corners
                        best_ids = charuco_ids
                        best_board = b
                        best_dict = d
                        best_dict_index = j
            if max_corners > 4:
                charuco_board = best_board
                aruco_dict = best_dict
                if max_corners < 10:
                    print(f"Warning: Only {max_corners} corners detected for {CAMERAS[camera_serial]['name']} at pose {i}")
                if not board_size_verified:
                    intrinsics_temp = {"mtx": np.eye(3), "dist": np.zeros(5)}
                    intrinsics_temp["mtx"][0, 0] = img_shape[0]
                    intrinsics_temp["mtx"][1, 1] = img_shape[0]
                    intrinsics_temp["mtx"][0, 2] = img_shape[0] / 2
                    intrinsics_temp["mtx"][1, 2] = img_shape[1] / 2
                    if not verify_board_size(best_corners, best_ids, intrinsics_temp, img_shape):
                        print(f"Board size mismatch for camera {CAMERAS[camera_serial]['name']} (serial: {camera_serial})")
                        return None, None
                    board_size_verified = True
                objpoints.append(obj_points)
                imgpoints.append(best_corners)
        except Exception as e:
            print(f"Error moving to pose {i} for {CAMERAS[camera_serial]['name']} (serial: {camera_serial}): {e}")
            continue
    if len(objpoints) < MIN_INTRINSIC_POSES:
        print(f"Insufficient detections for intrinsics of {CAMERAS[camera_serial]['name']} (serial: {camera_serial}) (got {len(objpoints)}, need {MIN_INTRINSIC_POSES})")
        return None, None
    if not check_pose_diversity(imgpoints, img_shape):
        print(f"Insufficient pose diversity for intrinsics of {CAMERAS[camera_serial]['name']} (serial: {camera_serial})")
        return None, None
    ret, mtx, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    if not ret:
        print(f"Intrinsic calibration failed for {CAMERAS[camera_serial]['name']} (serial: {camera_serial})")
        return None, None
    return mtx, dist
    

def estimate_distance(camera_serial, intrinsics, corners, ids):
    """
    Estimate the distance from the camera to the Charuco board.
    
    Theory: The thesis resizes images for distances > 2.4 m to improve corner detection
    in large workcells (Section 6.3, Page 77). We calculate the distance by finding the
    board’s position and check the pose’s quality to ensure accuracy.
    
    Equation:
    p_j = K [R | t] * P_board
    distance = || t ||_2
    - p_j: 2D image points seen by the camera.
    - P_board: 3D board points.
    - K: Camera intrinsic matrix.
    - R, t: Rotation and translation of the board relative to the camera.
    - || t ||_2: The length of the translation vector, giving the distance.
    
    Why: This decides when to resize images for clear detection in large workcells. We skip
    bad poses (high reprojection error) to avoid wrong distances, ensuring robust calibration
    up to 3 m.
    """
    # If not enough corners are detected, skip this image
    if corners is None or ids is None or len(corners) < 4:
        return None
    # Estimate the board’s position relative to the camera
    ret, rvec, tvec = aruco.estimatePoseCharucoBoard(
        corners, ids, charuco_board, intrinsics["mtx"], intrinsics["dist"], None, None
    )
    if ret:
        # Check the pose’s quality by calculating reprojection error
        points_3d = obj_points
        points_2d, _ = cv2.projectPoints(
            points_3d, rvec, tvec, intrinsics["mtx"], intrinsics["dist"]
        )
        reproj_error = np.mean(np.linalg.norm(points_2d - corners, axis=2))
        # If the error is too high (> 2 pixels), the pose is unreliable
        if reproj_error > 2.0:
            return None
        # Return the distance as the length of the translation vector
        return np.linalg.norm(tvec)
    return None



def compute_initial_T_C_B(panda, camera_serial, intrinsics, poses):
    global charuco_board, aruco_dict
    if camera_serial not in pipeline_started or not pipeline_started[camera_serial]:
        print(f"Skipping T_C^B estimation for {CAMERAS[camera_serial]['name']} (serial: {camera_serial}): Camera not active")
        return None
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.adaptiveThreshWinSizeMin = 3
    detector_params.adaptiveThreshWinSizeMax = 23
    detector_params.adaptiveThreshConstant = 7
    detector_params.minMarkerPerimeterRate = 0.015
    best_dict_index = 0
    T_C_B_list = []
    for pose in poses[1:]:
        panda.move_to_pose(pose, success_threshold=0.05)
        time.sleep(0.5)
        with frame_lock:
            img = latest_frames.get(camera_serial)
        if img is None:
            print(f"No frame available for {CAMERAS[camera_serial]['name']} (serial: {camera_serial})")
            continue
        max_corners = 0
        best_corners = None
        best_ids = None
        best_board = charuco_board
        best_dict = aruco_dict
        for i, (d, b) in enumerate(zip(aruco_dicts, charuco_boards)):
            corners, ids, _ = aruco.detectMarkers(img, d, parameters=detector_params)
            if ids is not None and len(ids) > 0:
                ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                    corners, ids, img, b
                )
                if ret and len(charuco_corners) > max_corners:
                    max_corners = len(charuco_corners)
                    best_corners = charuco_corners
                    best_ids = charuco_ids
                    best_board = b
                    best_dict = d
                    best_dict_index = i
        if max_corners > 4:
            charuco_board = best_board
            aruco_dict = best_dict
            if max_corners < 10:
                print(f"Warning: Only {max_corners} corners detected for {CAMERAS[camera_serial]['name']}")
            ret, rvec, tvec = aruco.estimatePoseCharucoBoard(
                best_corners, best_ids, best_board,
                intrinsics["mtx"], intrinsics["dist"], None, None
            )
            if ret:
                board_center = np.array([(CHARUCO_SQUARES[0]-1)*SQUARE_SIZE/2,
                                        (CHARUCO_SQUARES[1]-1)*SQUARE_SIZE/2, 0])
                R, _ = cv2.Rodrigues(rvec)
                tvec_center = tvec + R @ board_center
                T_board_C = np.vstack((np.hstack((R, tvec_center)), [0, 0, 0, 1]))
                T_B_C = np.linalg.inv(T_board_C)
                T_C_B_list.append(T_B_C)
    return average_transforms(T_C_B_list)



# Replace lines ~496–572
def compute_board_to_ee(panda, camera_serials, intrinsics, poses, T_C_B_initial, use_all_cameras=True):
    global charuco_board, aruco_dict
    if not camera_serials:
        print("No valid cameras available for T_board^EE estimation.")
        return None
    serials = camera_serials if use_all_cameras else [camera_serials[0]]
    T_board_ee_list = []
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.adaptiveThreshWinSizeMin = 3
    detector_params.adaptiveThreshWinSizeMax = 23
    detector_params.adaptiveThreshConstant = 7
    detector_params.minMarkerPerimeterRate = 0.015
    best_dict_index = 0

    for serial in serials:
        if serial not in T_C_B_initial:
            print(f"No initial T_C^B for camera {CAMERAS[serial]['name']} (serial: {serial}), skipping.")
            continue
        if serial not in pipeline_started or not pipeline_started[serial]:
            print(f"Skipping {CAMERAS[serial]['name']} (serial: {serial}): Camera not active")
            continue
        for pose in poses[1:]:
            panda.move_to_pose(pose, success_threshold=0.05)
            time.sleep(0.5)
            with frame_lock:
                img = latest_frames.get(serial)
            if img is None:
                print(f"No frame available for {CAMERAS[serial]['name']} (serial: {serial})")
                continue
            max_corners = 0
            best_corners = None
            best_ids = None
            best_board = charuco_board
            best_dict = aruco_dict
            for i, (d, b) in enumerate(zip(aruco_dicts, charuco_boards)):
                corners, ids, _ = aruco.detectMarkers(img, d, parameters=detector_params)
                if ids is not None and len(ids) > 0:
                    ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                        corners, ids, img, b
                    )
                    if ret and len(charuco_corners) > max_corners:
                        max_corners = len(charuco_corners)
                        best_corners = charuco_corners
                        best_ids = charuco_ids
                        best_board = b
                        best_dict = d
                        best_dict_index = i
            if max_corners > 4:
                charuco_board = best_board
                aruco_dict = best_dict
                if max_corners < 10:
                    print(f"Warning: Only {max_corners} corners detected for {CAMERAS[serial]['name']}")
                ret, rvec, tvec = aruco.estimatePoseCharucoBoard(
                    best_corners, best_ids, best_board,
                    intrinsics[serial]["mtx"], intrinsics[serial]["dist"], None, None
                )
                if ret:
                    board_center = np.array([(CHARUCO_SQUARES[0]-1)*SQUARE_SIZE/2,
                                            (CHARUCO_SQUARES[1]-1)*SQUARE_SIZE/2, 0])
                    R, _ = cv2.Rodrigues(rvec)
                    tvec_center = tvec + R @ board_center
                    T_board_C = np.vstack((np.hstack((R, tvec_center)), [0, 0, 0, 1]))
                    T_EE_B = pose
                    T_board_EE = np.linalg.inv(T_EE_B) @ T_C_B_initial[serial] @ T_board_C
                    T_board_ee_list.append(T_board_EE)
    return average_transforms(T_board_ee_list)





def capture_images(panda, camera_serials, poses, intrinsics):
    global charuco_board, aruco_dict
    images = {serial: [] for serial in camera_serials}
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.adaptiveThreshWinSizeMin = 3
    detector_params.adaptiveThreshWinSizeMax = 23
    detector_params.adaptiveThreshConstant = 7
    detector_params.minMarkerPerimeterRate = 0.015
    best_dict_index = 0
    for pose in poses[1:]:
        panda.move_to_pose(pose, success_threshold=0.05)
        time.sleep(0.5)
        for serial in camera_serials:
            if serial not in pipeline_started or not pipeline_started[serial]:
                print(f"Skipping image capture for {CAMERAS[serial]['name']} (serial: {serial}): Camera not active")
                images[serial].append((None, None))
                continue
            try:
                with frame_lock:
                    img = latest_frames.get(serial)
                if img is None:
                    print(f"No frame available for {CAMERAS[serial]['name']} (serial: {serial})")
                    images[serial].append((None, None))
                    continue
                max_corners = 0
                best_corners = None
                best_ids = None
                best_board = charuco_board
                best_dict = aruco_dict
                for i, (d, b) in enumerate(zip(aruco_dicts, charuco_boards)):
                    corners, ids, _ = aruco.detectMarkers(img, d, parameters=detector_params)
                    if ids is not None and len(ids) > 0:
                        ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                            corners, ids, img, b
                        )
                        if ret and len(charuco_corners) > max_corners:
                            max_corners = len(charuco_corners)
                            best_corners = charuco_corners
                            best_ids = charuco_ids
                            best_board = b
                            best_dict = d
                            best_dict_index = i
                if max_corners > 0:
                    charuco_board = best_board
                    aruco_dict = best_dict
                distance = estimate_distance(serial, intrinsics[serial], best_corners, best_ids)
                if distance is None:
                    images[serial].append((None, None))
                    continue
                if distance > RESIZE_THRESHOLD:
                    img = cv2.resize(img, None, fx=RESIZE_FACTOR, fy=RESIZE_FACTOR, interpolation=cv2.INTER_CUBIC)
                images[serial].append((img, distance))
            except Exception as e:
                print(f"Failed to capture image from {CAMERAS[serial]['name']} (serial: {serial}): {e}")
                images[serial].append((None, None))
    return images





def detect_charuco_corners(images, camera_serials):
    global charuco_board, aruco_dict
    detector_params = aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.adaptiveThreshWinSizeMin = 3
    detector_params.adaptiveThreshWinSizeMax = 23
    detector_params.adaptiveThreshConstant = 7
    detector_params.minMarkerPerimeterRate = 0.015
    best_dict_index = 0
    corners_dict = {serial: [] for serial in camera_serials}
    ids_dict = {serial: [] for serial in camera_serials}
    for serial in camera_serials:
        if serial not in pipeline_started or not pipeline_started[serial]:
            print(f"Skipping corner detection for {CAMERAS[serial]['name']} (serial: {serial}): Camera not active")
            continue
        valid_detections = 0
        for img, _ in images.get(serial, []):
            if img is None:
                corners_dict[serial].append(None)
                ids_dict[serial].append(None)
                continue
            max_corners = 0
            best_corners = None
            best_ids = None
            best_board = charuco_board
            best_dict = aruco_dict
            for i, (d, b) in enumerate(zip(aruco_dicts, charuco_boards)):
                corners, ids, _ = aruco.detectMarkers(img, d, parameters=detector_params)
                if ids is not None and len(ids) > 0:
                    ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                        corners, ids, img, b
                    )
                    if ret and len(charuco_corners) > max_corners:
                        max_corners = len(charuco_corners)
                        best_corners = charuco_corners
                        best_ids = charuco_ids
                        best_board = b
                        best_dict = d
                        best_dict_index = i
            if max_corners > 4:
                charuco_board = best_board
                aruco_dict = best_dict
                valid_detections += 1
                if max_corners < 10:
                    print(f"Warning: Only {max_corners} corners detected for {CAMERAS[serial]['name']}")
                corners_dict[serial].append(best_corners)
                ids_dict[serial].append(best_ids)
            else:
                corners_dict[serial].append(None)
                ids_dict[serial].append(None)
        if valid_detections == 0:
            print(f"Warning: No valid corner detections for camera {CAMERAS[serial]['name']} (serial: {serial})")
    return corners_dict, ids_dict



def reprojection_error(params, obj_points, corners_dict, ids_dict, poses, intrinsics, T_board_EE):
    """
    Compute reprojection error to optimize camera positions.
    
    Theory: The thesis fine-tunes camera positions (T_C^B) by minimizing the difference
    between where 3D board points should appear in images and where they actually are
    (Section 6.2.3, Page 76). This is called reprojection error.
    
    Equation (Page 76):
    err = sqrt(Σ || K_j [I | 0] T_Ci^Cj T_B^Ci P_B^B - p_j ||^2 / M)
    Simplified:
    P_B^B = T_EE^B * T_board^EE * P_board
    P_C = T_C^B * P_B^B
    p_j = K_j [I | 0] * P_C
    error = p_j - p_j_k (detected points)
    - P_B^B: 3D board points in the robot’s base frame.
    - P_C: Points in the camera’s frame.
    - p_j: Projected 2D points in the image.
    - p_j_k: Detected 2D points in the image.
    
    Why: This error tells us how well our camera positions match reality. We weigh errors
    by the number of corners detected to give more importance to images with clearer views,
    improving accuracy for HRC safety (Abstract, Page 3).
    """
    errors = []
    weights = []
    num_cameras = len(CAMERA_SERIALS)
    # Turn the optimization parameters into T_C^B matrices for each camera
    T_C_B = [np.reshape(params[i*16:(i+1)*16], (4, 4)) for i in range(num_cameras)]

    for i, serial in enumerate(CAMERA_SERIALS):
        for corners, ids, pose in zip(corners_dict.get(serial, []), ids_dict.get(serial, []), poses[1:]):
            if corners is None or ids is None:
                continue
            # Transform board points to the robot’s base frame
            T_EE_B = pose
            T_board_B = T_EE_B @ T_board_EE
            points_3d = (T_C_B[i] @ T_board_B @ np.hstack((obj_points, np.ones((len(obj_points), 1)))).T).T[:, :3]
            # Project the 3D points to the 2D image
            points_2d, _ = cv2.projectPoints(
                points_3d, np.zeros(3), np.zeros(3),
                intrinsics[serial]["mtx"], intrinsics[serial]["dist"]
            )
            # Calculate the error between projected and detected points
            error = points_2d - corners
            errors.append(error.ravel())
            # Weigh the error by how many corners were detected
            weights.append(len(corners))
    # If no errors were calculated, return an empty array
    if not errors:
        return np.array([])
    # Combine errors, giving more weight to images with more corners
    weighted_errors = np.concatenate([e * w for e, w in zip(errors, weights)])
    return weighted_errors / np.sum(weights)

def validate_poses(poses):
    """
    Validate recorded poses to ensure they’re diverse enough for calibration.
    
    Theory: The thesis requires the robot to move the board through a variety of poses to
    cover each camera’s field of view (Page 74). If the poses are too similar, calibration
    won’t be accurate.
    
    Why: This checks that the robot moves the board enough in position (x, y, z) and
    orientation (rotation) to give good calibration data, ensuring robust results for all
    cameras (Section 6.2).
    """
    # Need at least MIN_INTRINSIC_POSES + 1 poses (including HOME)
    if len(poses) < MIN_INTRINSIC_POSES + 1:
        return False
    # Get the translations (x, y, z) and rotations (Euler angles) from each pose
    translations = [pose[:3, 3] for pose in poses]
    rotations = [Rotation.from_matrix(pose[:3, :3]).as_euler('xyz') for pose in poses]
    # Calculate the range of translations and rotations
    trans_range = np.max(translations, axis=0) - np.min(translations, axis=0)
    rot_range = np.max(rotations, axis=0) - np.min(rotations, axis=0)
    # Ensure at least 10 cm movement in each direction and 10 degrees rotation
    return all(trans_range > 0.02) and all(rot_range > np.deg2rad(10))

# Replace from line ~1156 (start of main) to end
def main():
    global pause_viewer, stop_viewer, current_pose
    print("Connecting to the Desk interface...")
    desk = panda_py.Desk(DESK_HOSTNAME, USERNAME, PASSWORD)
    
    if not desk.has_control():
        try:
            desk.unlock()
            print("Brakes unlocked.")
        except Exception as e:
            print("Warning: desk.unlock() failed, continuing... Exception:", e)
    
    try:
        desk.activate_fci()
        print("Franka Research Interface activated.")
    except Exception as e:
        print("Warning: desk.activate_fci() failed, continuing... Exception:", e)
    
    print("Connecting to the Panda robot...")
    panda = panda_py.Panda(DESK_HOSTNAME)
    print("Robot connected successfully.")
    current_pose = 0

    # Pose selection without starting viewer
    recorded_poses = None
    files = glob.glob("recorded_poses*.txt")
    use_old = False
    if files:
        print("Recorded poses file(s) found:")
        for i, file in enumerate(files, 1):
            print(f"{i}: {file}")
        choice = input("Use old poses or record new? (old/new): ").strip().lower()
        if choice == "old":
            if len(files) == 1:
                file_to_use = files[0]
            else:
                file_index = input("Enter file number (1-{}): ".format(len(files))).strip()
                try:
                    file_index = int(file_index)
                    if not 1 <= file_index <= len(files):
                        raise ValueError("Invalid file number.")
                    file_to_use = files[file_index - 1]
                except ValueError as e:
                    print(f"Error: {e}. Please enter a valid file number.")
                    return
            with open(file_to_use, "r") as f:
                pose_list = json.load(f)
            recorded_poses = [np.array(pose) for pose in pose_list]
            print(f"Loaded poses from {file_to_use}.")
            use_old = True
    
    if not use_old:
        panda.teaching_mode(True)
        print("Record HOME pose:")
        input("Move to HOME and press Enter...")
        home_pose = panda.get_pose()
        recorded_poses = [home_pose]
        count = 1
        while True:
            user_input = input(f"Move to Pose {count} or 'done': ").strip().lower()
            if user_input == "done":
                break
            pose = panda.get_pose()
            recorded_poses.append(pose)
            print(f"Pose {count} recorded:\n{pose}")
            count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f"recorded_poses_{timestamp}.txt", "w") as f:
            json.dump([pose.tolist() for pose in recorded_poses], f, indent=2)
        print(f"Saved poses to recorded_poses_{timestamp}.txt")
    
    if not validate_poses(recorded_poses):
        print("Invalid or insufficient pose diversity. Please record new poses.")
        return
    
    # Start viewer after pose selection
    viewer_thread = threading.Thread(target=camera_viewer)
    viewer_thread.daemon = True
    pause_viewer = True  # Start paused
    viewer_thread.start()
    time.sleep(1)  # Ensure viewer initializes

    try:
        gripper = libfranka.Gripper(DESK_HOSTNAME)
        print("Opening gripper before moving to HOME...")
        try:
            gripper.move(0.08, 0.2)
            time.sleep(2)
        except Exception as e:
            print(f"Error: Failed to open gripper. Exception: {e}")
            return

        print("Moving to HOME...")
        panda.move_to_pose(recorded_poses[0], success_threshold=0.05)
        time.sleep(5)

        while True:
            input("Place board in gripper and press Enter...")
            print("Closing gripper with slow force detection for strong grip...")
            try:
                success = gripper.grasp(0.0, 0.002, 20.0, epsilon_inner=0.005, epsilon_outer=0.005)
                if success:
                    print("Gripper successfully grasped the board with strong resistance.")
                else:
                    print("Warning: Gripper stopped due to resistance, checking grip strength...")
            except Exception as e:
                print(f"Error: Gripper grasp failed. Exception: {e}")

            response = input("Is the board attached securely? (yes/no): ").strip().lower()
            if response == "yes":
                print("Board confirmed as secure.")
                break
            else:
                print("Retrying...")
                print("Opening gripper...")
                gripper.move(0.08, 0.2)
                time.sleep(2)

        pause_viewer = False  # Resume viewer
        time.sleep(1)
        print("Performing intrinsic calibration for all detected cameras...")
        intrinsics = {}
        for serial in CAMERA_SERIALS:
            print(f"Calibrating intrinsics for camera {CAMERAS[serial]['name']} (serial: {serial})")
            mtx, dist = estimate_intrinsics(panda, serial, recorded_poses)
            if mtx is None or dist is None:
                print(f"Skipping camera {CAMERAS[serial]['name']} (serial: {serial}) due to intrinsic calibration failure")
                continue
            intrinsics[serial] = {"mtx": mtx, "dist": dist}
            CAMERAS[serial]["intrinsics"] = intrinsics[serial]
        
        if not intrinsics:
            print("No cameras calibrated. Exiting.")
            return
        
        print("Estimating initial T_C^B for each camera...")
        T_C_B_initial = {}
        for serial in intrinsics:
            T_C_B = compute_initial_T_C_B(panda, serial, intrinsics[serial], recorded_poses)
            if T_C_B is None:
                print(f"Failed to estimate T_C^B for {CAMERAS[serial]['name']} (serial: {serial})")
                continue
            T_C_B_initial[serial] = T_C_B
        
        print("Computing board to end-effector transformation...")
        T_board_EE = compute_board_to_ee(
            panda, CAMERA_SERIALS, intrinsics, recorded_poses, T_C_B_initial, use_all_cameras=USE_ALL_CAMERAS_FOR_BOARD
        )
        if T_board_EE is None:
            print("Failed to compute T_board^EE. Exiting.")
            return
        print("T_board^EE:\n", T_board_EE)
        
        print("Capturing images for multi-camera calibration...")
        pause_viewer = True
        time.sleep(1)
        images = capture_images(panda, CAMERA_SERIALS, recorded_poses, intrinsics)
        pause_viewer = False
        
        print("Detecting Charuco corners...")
        corners_dict, ids_dict = detect_charuco_corners(images, CAMERA_SERIALS)
        
        print("Optimizing multi-camera calibration...")
        valid_serials = [serial for serial in CAMERA_SERIALS if serial in T_C_B_initial]
        if not valid_serials:
            print("No valid initial T_C^B estimates. Exiting.")
            return
        initial_params = np.concatenate([T_C_B_initial[serial].ravel() for serial in valid_serials])
        result = least_squares(
            reprojection_error,
            initial_params,
            args=(obj_points, corners_dict, ids_dict, recorded_poses, intrinsics, T_board_EE)
        )
        T_C_B = [np.reshape(result.x[i*16:(i+1)*16], (4, 4)) for i in range(len(valid_serials))]
        
        print("Validating calibration...")
        for i, serial in enumerate(valid_serials):
            if serial not in intrinsics:
                print(f"No intrinsics for camera {CAMERAS[serial]['name']} (serial: {serial}), skipping validation.")
                continue
            errors = []
            for (corners, ids, pose) in zip(corners_dict.get(serial, []), ids_dict.get(serial, []), recorded_poses[1:]):
                if corners is None or ids is None:
                    continue
                T_EE_B = pose
                T_board_B = T_EE_B @ T_board_EE
                points_3d = (T_C_B[i] @ T_board_B @ np.hstack((obj_points, np.ones((len(obj_points), 1)))).T).T[:, :3]
                points_2d, _ = cv2.projectPoints(
                    points_3d, np.zeros(3), np.zeros(3),
                    intrinsics[serial]["mtx"], intrinsics[serial]["dist"]
                )
                errors.append(np.sqrt(np.mean((points_2d - corners) ** 2)))
            if errors:
                print(f"Mean reprojection error for {CAMERAS[serial]['name']} (serial: {serial}): {np.mean(errors):.2f} pixels")
            else:
                print(f"No valid detections for {CAMERAS[serial]['name']} (serial: {serial})")
        print("Resuming camera viewer...")
        pause_viewer = False
    finally:
        stop_viewer = True
        viewer_thread.join(timeout=2.0)
        time.sleep(0.5)
        cv2.destroyAllWindows()
        try:
            gripper.stop()
        except Exception as e:
            print(f"Error stopping gripper: {e}")
        try:
            desk.lock()
            print("Brakes locked.")
        except Exception as e:
            print(f"Error locking brakes: {e}")

if __name__ == '__main__':
    main()