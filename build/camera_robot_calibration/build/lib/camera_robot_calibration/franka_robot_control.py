#!/usr/bin/env python3
import panda_py
import time
import os
import glob
import json
import numpy as np
from datetime import datetime
from panda_py import libfranka  # For gripper control

def main():
    # --- Configuration ---
    desk_hostname = "172.22.2.4"
    username = "cobotmakerspace"
    password = "cobotmakerspace"

    # --- Connect to the Desk interface ---
    print("Connecting to the Desk interface...")
    desk = panda_py.Desk(desk_hostname, username, password)
    
    if not desk.has_control():
        try:
            desk.unlock()
            print("Brakes unlocked.")
        except Exception as e:
            print("Warning: desk.unlock() failed, continuing... Exception:", e)
    else:
        print("Desk already controlled by", username, ", skipping unlock.")
    
    try:
        desk.activate_fci()
        print("Franka Research Interface activated.")
    except Exception as e:
        print("Warning: desk.activate_fci() failed, continuing... Exception:", e)
    
    # --- Connect to the Panda robot ---
    print("Connecting to the Panda robot...")
    panda = panda_py.Panda(desk_hostname)
    print("Robot connected successfully.")
    
    try:
        panda.teaching_mode(True)
        print("Teaching mode enabled. You can now manually move the robot arm.")
    except Exception as e:
        print("Warning: Failed to enable teaching mode:", e)
    
    # --- Check for existing recorded poses files ---
    recorded_poses = None
    files = glob.glob("recorded_poses*.txt")
    use_old = False
    if files:
        print("Recorded poses file(s) found: " + ", ".join(files))
        choice = input("Would you like to use one of the old recorded poses or record new ones? (Enter 'old' or 'new'): ").strip().lower()
        if choice == "old":
            if len(files) == 1:
                file_to_use = files[0]
            else:
                print("Multiple files found:")
                for i, fname in enumerate(files):
                    print(f"{i+1}: {fname}")
                idx = int(input("Enter the number of the file you want to use: ")) - 1
                file_to_use = files[idx]
            try:
                with open(file_to_use, "r") as f:
                    pose_list = json.load(f)
                recorded_poses = [np.array(pose) for pose in pose_list]
                print(f"Loaded recorded poses from {file_to_use}.")
                use_old = True
            except Exception as e:
                print("Failed to load recorded poses from file:", e)
                print("Proceeding to record new poses.")
    
    # --- If not using old, record new poses (with HOME as first pose) ---
    if not use_old:
        print("Record HOME pose:")
        input("Bring the robot to your desired HOME position and press Enter to record it...")
        home_pose = panda.get_pose()
        print("HOME pose recorded:")
        print(home_pose)
        print("")
        
        # Use HOME pose as the first element
        recorded_poses = [home_pose]
        print("Now record additional poses. Type 'done' when finished.")
        count = 1
        while True:
            user_input = input(f"Move the robot to Pose {count} and press Enter to record it (or type 'done' if finished): ").strip().lower()
            if user_input == "done":
                break
            pose = panda.get_pose()
            recorded_poses.append(pose)
            print(f"Pose {count} recorded:")
            print(pose)
            print("")
            count += 1
        
        if len(recorded_poses) <= 1:
            print("No additional poses recorded. Exiting.")
            return
        else:
            print(f"Recorded {len(recorded_poses)-1} poses (excluding HOME).")
        
        # Save new poses to a file with a unique timestamp.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_file_name = f"recorded_poses_{timestamp}.txt"
        try:
            pose_list = [pose.tolist() for pose in recorded_poses]
            with open(new_file_name, "w") as f:
                json.dump(pose_list, f, indent=2)
            print(f"Recorded poses saved to {new_file_name}")
        except Exception as e:
            print("Warning: Failed to save recorded poses to file:", e)
    
    # --- Use recorded_poses[0] as HOME ---
    home_pose = recorded_poses[0]
    
    # --- Automatically move robot to HOME position before execution ---
    print("Moving robot to HOME position...")
    if panda.move_to_pose(home_pose, success_threshold=0.05):
        print("HOME position reached.")
    else:
        print("Warning: Failed to reach HOME position initially.")
    time.sleep(5)  # Wait 5 seconds at HOME
    
    # --- Place the checkerboard with gripper control ---
    gripper = libfranka.Gripper(desk_hostname)
    while True:
        input("Place the checkerboard between the gripper and press Enter to initiate closure...")
        print("Waiting 5 seconds before closing gripper...")
        time.sleep(5)
        print("Closing gripper over 5 seconds...")
        try:
            gripper.move(0.0, 0.2)  # Command the gripper to close (target width 0, speed 0.2)
        except Exception as e:
            print("Gripper command failed:", e)
        time.sleep(5)
        confirm = input("Did you manage to attach the board? (yes/no): ").strip().lower()
        if confirm == "yes":
            break
        else:
            print("Opening gripper for reattempt...")
            try:
                gripper.move(0.08, 0.2)  # Open gripper to a target width (e.g., 0.08 m)
            except Exception as e:
                print("Failed to open gripper:", e)
            print("Please try again when ready.")
    
    # --- Execute the recorded poses sequentially ---
    print("Now commanding the robot to move to the recorded poses sequentially.")
    # Start execution from recorded_poses[1] (since recorded_poses[0] is HOME)
    for i in range(1, len(recorded_poses)):
        print(f"Moving to recorded pose {i}...")
        success = panda.move_to_pose(recorded_poses[i], success_threshold=0.05)
        if success:
            print(f"Reached pose {i}.")
        else:
            print(f"Failed to reach pose {i}. (Robot may be near the target but did not meet the strict threshold)")
            print("Attempting recovery: Moving to HOME position...")
            print("Waiting 5 seconds at current position before proceeding...")
            time.sleep(5)  # Wait 5 seconds at each pose
            recov_success = panda.move_to_pose(home_pose, success_threshold=0.05)
            if recov_success:
                print("HOME position reached.")
            else:
                print("Warning: Failed to recover to HOME position. Continuing to next pose.")
        print("Waiting 5 seconds at current position before proceeding...")
        time.sleep(5)  # Wait 5 seconds at each pose
    
    print("Robot has completed moving to all recorded poses.")

if __name__ == '__main__':
    main()
