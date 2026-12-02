import json

import cv2
import cv2.aruco as aruco
import numpy as np
from motionlib import so3, se3
import mujoco

def detect_aruco_corner_pixels(pic: np.ndarray, dictionary: int) -> tuple[list[np.ndarray], np.ndarray]:
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    parameters = aruco.DetectorParameters()
    # parameters.adaptiveThreshWinSizeMin = 3  # default 3
    # parameters.adaptiveThreshWinSizeMax = 700  # default 23
    # parameters.adaptiveThreshWinSizeStep = 5  # default 10
    # parameters.adaptiveThreshConstant = 10      # default 7
    aruco_dict = aruco.getPredefinedDictionary(dictionary)
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    corners, detected_ids, _ = detector.detectMarkers(gray)
    if detected_ids is None:
        return None, None
    return corners, detected_ids.flatten()

WRIST_FRAME = "tcp_site"
"""The frame wrist_calibration.json's camera_offset is relative to: i2rt's tcp_site, the tool flange.
Unlike grasp_site (a chosen point between the fingertips, which may be moved), it is fixed to the
hardware, so moving grasp_site does not move the calibrated camera."""


def tcp_kdl(gripper: str = "linear_4310"):
    """i2rt's kinematics of the YAM with this gripper, as get_yam_robot composes it, reporting tcp_site."""
    import os

    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
    from i2rt.utils.mujoco_utils import MuJoCoKDL

    path = combine_arm_and_gripper_xml(ArmType.YAM, GripperType.from_string_name(gripper))
    try:
        return MuJoCoKDL(path, site_name=WRIST_FRAME)
    finally:
        os.unlink(path)


def tcp_pose(kdl, joint_pos) -> np.ndarray:
    """tcp_site in the base frame (4x4) at these joints (a robot log's joint.pos; the six arm joints are used)."""
    return kdl.fk(np.asarray(joint_pos, dtype=float)[:6])


def read_wrist_offset(fname: str = "wrist_calibration.json") -> np.ndarray:
    """The wrist camera in tcp_site's frame (4x4). Refuses a file relative to any other frame: older ones
    are relative to grasp_site, as it was when their data was recorded, which a later grasp_site does not match."""
    with open(fname, "r") as calib_file:
        data = json.load(calib_file)
    frame = data.get("frame")
    if frame != WRIST_FRAME:
        raise ValueError(f"{fname}: camera_offset must be relative to {WRIST_FRAME} (\"frame\": \"{WRIST_FRAME}\"), "
                         f"not {frame or 'grasp_site (no frame given: an older calibration)'}")
    return np.array(data["camera_offset"], dtype=float)


def read_intrinsics(fname):
    with open(fname, "r") as intrinsics_file:
        intr_data = json.load(intrinsics_file)
        return np.array([
            [intr_data['fx'], 0, intr_data['cx']],
            [0, intr_data['fy'], intr_data['cy']],
            [0, 0, 1]
        ])

def unflatten_pose7(pose_7d):
    pose = np.eye(4, dtype=np.float32)
    rot_flat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot_flat, pose_7d[:4])
    pose[:3, :3] = rot_flat.reshape((3, 3))
    pose[:3, 3] = pose_7d[4:]
    return pose

def unflatten_pose6(pose_6d):
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = so3.matrix(so3.from_moment(pose_6d[:3]))
    pose[:3, 3] = pose_6d[3:]
    return pose

# Aruco points, homogenous, column vectors. clockwise
def get_aruco_marker_grid(size):
    return np.array([
        [0, 0, 0, 1],
        [0, size, 0, 1],
        [size, size, 0, 1],
        [size, 0, 0, 1]
    ]).T
