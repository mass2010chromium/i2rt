import time
from dataclasses import dataclass
from typing import Dict, Literal, Optional
import threading

import numpy as np
import portal
import tyro

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.robot import Robot
from i2rt.robots.utils import GripperType

DEFAULT_ROBOT_PORT = 11333


class YAMLeaderRobot:
    def __init__(self, robot: MotorChainRobot):
        self._robot = robot
        self._motor_chain = robot.motor_chain

    def get_info(self) -> np.ndarray:
        qpos = self._robot.get_observations()["joint_pos"]
        encoder_obs = self._motor_chain.get_same_bus_device_states()
        time.sleep(0.01)
        gripper_cmd = 1 - encoder_obs[0].position
        qpos_with_gripper = np.concatenate([qpos, [gripper_cmd]])
        return qpos_with_gripper, encoder_obs[0].io_inputs

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        assert joint_pos.shape[0] == 6
        self._robot.command_joint_pos(joint_pos)

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self._robot.update_kp_kd(kp, kd)

class ClientRobot(Robot):
    """A simple client for a follower robot."""

    def __init__(self, port: int = DEFAULT_ROBOT_PORT, host: str = "127.0.0.1"):
        self._client = portal.Client(f"{host}:{port}")

    def num_dofs(self) -> int:
        """Get the number of joints in the robot.

        Returns:
            int: The number of joints in the robot.
        """
        return self._client.num_dofs().result()

    def get_joint_pos(self) -> np.ndarray:
        """Get the current state of the follower robot.

        Returns:
            T: The current state of the follower robot.
        """
        return self._client.get_joint_pos().result()

    def get_tcp_pose(self, site: str = None, q: Optional[np.ndarray] = None) -> np.ndarray:
        """The follower's end effector pose (4x4), at its current joints or at ``q`` (as the robot's get_tcp_pose)."""
        return self._client.get_tcp_pose(site, q).result()

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """Command the follower robot to the given state.

        Args:
            joint_pos (T): The state to command the follower robot to.
        """
        self._client.command_joint_pos(joint_pos)

    def command_tcp_pose(self, tcp_pose: np.ndarray, gripper: float, site: str = None) -> None:
        """Command the follower robot to the given SE3 pose

        Args:
            joint_pos (T): The state to command the follower robot to.
        """
        self._client.command_tcp_pose(tcp_pose, gripper, site)

    def command_joint_state(self, joint_state: Dict[str, np.ndarray]) -> None:
        """Command the follower robot to the given state.

        Args:
            joint_state (Dict[str, np.ndarray]): The state to command the follower robot to.
        """
        self._client.command_joint_state(joint_state)

    def get_observations(self) -> Dict[str, np.ndarray]:
        """Get the current observations of the follower robot.

        Returns:
            Dict[str, np.ndarray]: The current observations of the follower robot.
        """
        return self._client.get_observations().result()

    def log_message(self, message: str):
        self._client.log_message(message)


@dataclass
class Args:
    gripper: Literal["crank_4310", "linear_3507", "linear_4310", "yam_teaching_handle", "no_gripper"] = (
        "yam_teaching_handle"
    )
    server_host: str = "localhost"
    server_port: int = DEFAULT_ROBOT_PORT
    can_channel: str = "can1"
    bilateral_kp: float = 0.0
    ee_mass: Optional[float] = None
    """Override end-effector (link_6) mass in kg for gravity compensation. Defaults to the value in the XML."""


def main(args: Args) -> None:
    gripper_type = GripperType.from_string_name(args.gripper)

    _robot = get_yam_robot(channel=args.can_channel, gripper_type=gripper_type, ee_mass=args.ee_mass, start_thread=False)
    robot = YAMLeaderRobot(_robot)
    robot_default_kp = robot._robot._kp
    robot_default_kd = robot._robot._kd
    client_robot = ClientRobot(args.server_port, host=args.server_host)

    # sync the robot state
    robot._robot.update(separate_thread=False)
    current_joint_pos, current_button = robot.get_info()
    current_follower_joint_pos = client_robot.get_joint_pos()
    print(f"Current leader joint pos: {current_joint_pos}")
    print(f"Current follower joint pos: {current_follower_joint_pos}")

    def slow_move(joint_pos: np.ndarray, duration: float = 1.0) -> None:
        robot.update_kp_kd(kp=robot_default_kp, kd=robot_default_kd)
        robot.command_joint_pos(joint_pos[:6])
        for i in range(100):
            current_joint_pos = joint_pos
            follower_command_joint_pos = current_joint_pos * i / 100 + current_follower_joint_pos * (1 - i / 100)
            client_robot.command_joint_pos(follower_command_joint_pos)
            robot._robot.update(separate_thread=False)
            time.sleep(0.03)
        robot.update_kp_kd(kp=robot_default_kp * args.bilateral_kp, kd=np.ones(6) * 0.0)

    synchronized = False
    prev_button1_pressed = False
    frozen = False
    frozen_joint_pos = None
    while True:
        current_joint_pos, current_button = robot.get_info()
        if current_button[0] > 0.5:
            if not synchronized:
                robot.update_kp_kd(kp=robot_default_kp * args.bilateral_kp, kd=np.ones(6) * 0.0)
                robot.command_joint_pos(current_joint_pos[:6])
                slow_move(current_joint_pos)
                print("Synchronized, ready for teleop")
            else:
                print("clear bilateral pd")
                robot.update_kp_kd(kp=np.ones(6) * 0.0, kd=np.ones(6) * 0.0)
                robot.command_joint_pos(current_follower_joint_pos[:6])
            synchronized = not synchronized
            while current_button[0] > 0.5:
                time.sleep(0.03)
                robot._robot.update(separate_thread=False)
                current_joint_pos, current_button = robot.get_info()
        
        button1_pressed = current_button[1] > 0.5
        if button1_pressed and not prev_button1_pressed:
            if not frozen:
                print("Freezing arm, stopping episode")
                client_robot.log_message("end_episode")
                frozen_joint_pos = np.copy(current_joint_pos)
            else:
                print("Resuming teleop")
                client_robot.log_message("start_episode")
                robot.update_kp_kd(kp=robot_default_kp * args.bilateral_kp, kd=np.ones(6) * 0.0)
            frozen = not frozen
        prev_button1_pressed = button1_pressed

        current_follower_joint_pos = client_robot.get_joint_pos()

        if frozen:
            robot.update_kp_kd(kp=robot_default_kp, kd=robot_default_kd)
            robot.command_joint_pos(frozen_joint_pos[:6])

        elif synchronized:
            gripper = current_joint_pos[6]
            tcp_pose = _robot.get_tcp_pose()
            offset_transform = np.array([
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, -1]
            ])
            #offset_transform = np.eye(3)
            tcp_pose[:3, :3] = tcp_pose[:3, :3] @ offset_transform.T
            #client_robot.command_joint_pos(current_joint_pos)
            client_robot.command_tcp_pose(tcp_pose, gripper)
            # this will set the bilateral force in joint space proportional to the bilateral kp
            robot.command_joint_pos(current_follower_joint_pos[:6])
        robot._robot.update(separate_thread=False)

        time.sleep(0.001)

if __name__ == "__main__":
    main(tyro.cli(Args))
