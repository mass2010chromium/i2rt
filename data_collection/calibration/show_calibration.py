import argparse
import json
import pickle

import cv2
import cv2.aruco as aruco
# Used for 3d calculations.
import numpy as np

from calibration_utils import (
    unflatten_pose7,
    unflatten_pose6,
    detect_aruco_corner_pixels,
    read_intrinsics,
    read_wrist_offset,
    get_aruco_marker_grid
)

parser = argparse.ArgumentParser(description="Calibrate the extrinsics of a "
    + "camera using the chess board poster")
parser.add_argument("path", type=str, help="directory containing the "
    + "calibration images")
args = parser.parse_args()

# calibrate_wrist_camera.py's cache: poses of tcp_site, which wrist_calibration.json is relative to.
cache_name = "tmp_data_tcp.p"
# termination criteria
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
aruco_points = get_aruco_marker_grid(0.1)

import sys
sys.path.insert(0, "..")
from synchronize_data import SyncData
data_loader = SyncData(args.path, action_mode='ee')
# Arrays to store object points and image points from all the images.
with open(cache_name, "rb") as tmp_file:
    calib_poses, imgpoints, img_indices = pickle.load(tmp_file)

camera_matrix = read_intrinsics("wrist_intrinsics.json")

import matplotlib.pyplot as plt
import mediapy
def show_calibration(camera_offset, marker_pose):
    """The fit's marker corners (red: detected, blue: projected) over each wrist image, as out.mp4."""

    video_frames = []
    err = 0
    camera_transform_inv = np.linalg.inv(camera_offset)
    marker_transform = np.asarray(marker_pose, dtype=float)
    corner_world = marker_transform @ aruco_points
    for pose_inv, corners, i in zip(calib_poses, imgpoints, img_indices):
        full_inverse = camera_transform_inv @ pose_inv
        corner_local = full_inverse @ corner_world
        projected_points = camera_matrix[:2, :2] @ corner_local[:2]
        projected_pixels = (projected_points / corner_local[2:3, :]) + camera_matrix[:2, 2:3]
        pixel_error = corners - projected_pixels.T

        cur_err = np.sum(pixel_error.flatten() ** 2)
        err += cur_err

        if cur_err > 0:
            image_data = data_loader.get_images(i, key="cam2")
            img = cv2.polylines(image_data['rgb'], [np.int32(corners)], isClosed=False, color=(255, 0, 0), thickness=2)
            img = cv2.circle(img, center=np.int32(corners[0]), radius=4, color=(255, 0, 0), thickness=-1)
            img = cv2.polylines(img, [np.int32(projected_pixels.T)], isClosed=False, color=(0, 0, 255), thickness=2)
            img = cv2.circle(img, center=np.int32(projected_pixels.T[0]), radius=4, color=(0, 0, 255), thickness=-1)
            img = cv2.putText(img, f"{i}", (2, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            video_frames.append(img)
            #print(np.linalg.inv(pose_inv))
            #print(np.linalg.inv(full_inverse))
            #input(i)

    mediapy.write_video("out.mp4", video_frames)
    return err / len(calib_poses)

with open("wrist_calibration.json", "r") as calib_file:
    marker_pose = json.load(calib_file)["marker_pose"]
show_calibration(read_wrist_offset("wrist_calibration.json"), marker_pose)
