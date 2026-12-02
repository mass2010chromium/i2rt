"""Simulated robot that implements the Robot protocol using MuJoCo.

No real hardware (CAN bus, motors) is required. Joint positions are tracked
in-memory and MuJoCo forward kinematics keeps the model consistent.
Gravity-compensation torques and temperatures are simulated via MuJoCo
inverse dynamics so that the feedback matches what MotorChainRobot provides.
"""

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np

from i2rt.robots.pose_qp import PoseQP, has_arm, require_arm
from i2rt.robots.robot import Robot
from i2rt.utils.mujoco_utils import MuJoCoKDL

# The control loop's period, as MotorChainRobot's (command_tcp_pose is tracked one QP step per tick).
_CONTROL_DT = 0.004

# Simulated motor temperatures (°C) — typical idle values for real hardware.
_SIM_TEMP_MOS = 35.0
_SIM_TEMP_ROTOR = 40.0


@dataclass
class _SimJointState:
    """Lightweight mirror of MotorChainRobot's JointStates for duck-typing."""

    names: List[str]
    pos: np.ndarray
    vel: np.ndarray
    eff: np.ndarray
    temp_mos: np.ndarray
    temp_rotor: np.ndarray
    timestamp: float


class SimRobot(Robot):
    """A simulated robot backed by a MuJoCo model.

    Implements the same Robot protocol as MotorChainRobot so it can be used
    as a drop-in replacement for testing, visualization, and offline work.
    """

    def __init__(
        self,
        xml_path: str,
        n_dofs: int,
        joint_limits: Optional[np.ndarray] = None,
        gripper_index: Optional[int] = None,
        gripper_limits: Optional[np.ndarray] = None,
        initial_qpos: Optional[np.ndarray] = None,
        max_joint_speed: Optional[float] = None,
        gripper_speed: Optional[float] = None,
    ) -> None:
        """
        Args:
            max_joint_speed: under pose control (``command_tcp_pose``), the arm joints' speed limit (rad/s),
                a stand-in for the motors. None: each tick takes the QP's whole step.
            gripper_speed: under pose control, how fast the gripper moves toward its target (normalized
                units per second; 1 = full travel). None: it reaches the target in one tick.

        Joint commands (``command_joint_pos``, ``move_joints``) are applied as given, without these.
        """
        self.xml_path = xml_path
        self.max_joint_speed = max_joint_speed
        self.gripper_speed = gripper_speed
        self._n_dofs = n_dofs
        self._joint_limits = joint_limits
        self._gripper_index = gripper_index
        self._gripper_limits = gripper_limits

        self._model = mujoco.MjModel.from_xml_path(xml_path)
        self._data = mujoco.MjData(self._model)

        # Build mapping from [0, 1] command space to actual MuJoCo joint range
        # for the gripper joint.  This is needed because the command convention
        # is 0 = closed, 1 = open, but the underlying MuJoCo joint range may
        # differ (e.g. [-0.048, 0] for flexible grippers).
        self._gripper_qpos_range = None
        if gripper_index is not None and gripper_index < self._model.njnt:
            jnt_lo, jnt_hi = self._model.jnt_range[gripper_index]
            if jnt_lo != 0.0 or jnt_hi != 1.0:
                self._gripper_qpos_range = (float(jnt_lo), float(jnt_hi))

        self._lock = threading.Lock()
        self._qpos = np.zeros(n_dofs) if initial_qpos is None else np.array(initial_qpos, dtype=float)
        self._qvel = np.zeros(n_dofs)

        # Push the initial state into MuJoCo so FK is consistent.
        n = min(n_dofs, self._model.nq)
        mj_qpos = self._cmd_to_mj_qpos(self._qpos)
        self._data.qpos[:n] = mj_qpos[:n]
        mujoco.mj_forward(self._model, self._data)

        # End-effector pose control (command_tcp_pose): the real arm's QP, run kinematically on its own
        # thread at the real control loop's rate; each tick the arm joints move by the QP's dq.
        self._kdl = MuJoCoKDL(xml_path)
        arm_limits = joint_limits if joint_limits is not None else self._model.jnt_range
        self._pose_qp = (PoseQP(np.asarray(arm_limits)[:6], bias_config=np.zeros(6))
                         if has_arm(n_dofs, gripper_index) else None)
        self._tcp_command: Optional[tuple] = None
        self._command_lock = threading.Lock()     # a command and a control tick never interleave
        self._tcp_stop = threading.Event()
        self._tcp_thread: Optional[threading.Thread] = None

        # Scratch MjData for inverse dynamics (reused every call).
        self._inv_data = mujoco.MjData(self._model)
        self._last_motor_torques: Optional[np.ndarray] = None
        self._joint_state: Optional[_SimJointState] = None
        self._update_joint_state()

    def _cmd_to_mj_qpos(self, cmd: np.ndarray) -> np.ndarray:
        """Map command-space positions to MuJoCo qpos.

        For the gripper joint, [0, 1] is mapped to the actual MuJoCo joint range.
        All other joints pass through unchanged.
        """
        mj = cmd.copy()
        if self._gripper_qpos_range is not None and self._gripper_index is not None:
            lo, hi = self._gripper_qpos_range
            mj[self._gripper_index] = lo + cmd[self._gripper_index] * (hi - lo)
        return mj

    # ---- simulated feedback --------------------------------------------------

    def _compute_gravity_torques(self) -> np.ndarray:
        """Compute gravity-compensation torques via MuJoCo inverse dynamics.

        Returns an array of length ``n_dofs``.  If the MuJoCo model has fewer
        joints (e.g. the gripper joint lives outside the model), the extra
        entries are zero-padded.
        """
        nq = min(self._n_dofs, self._model.nq)
        mj_qpos = self._cmd_to_mj_qpos(self._qpos)
        self._inv_data.qpos[:nq] = mj_qpos[:nq]
        self._inv_data.qvel[:] = 0.0
        self._inv_data.qacc[:] = 0.0
        mujoco.mj_inverse(self._model, self._inv_data)
        torques = np.zeros(self._n_dofs)
        torques[:nq] = self._inv_data.qfrc_inverse[:nq]
        # Zero out gripper torque (matching MotorChainRobot behaviour).
        if self._gripper_index is not None:
            torques[self._gripper_index] = 0.0
        return torques

    def _update_joint_state(self) -> None:
        """Recompute _joint_state and _last_motor_torques from current state."""
        torques = self._compute_gravity_torques()
        self._last_motor_torques = torques.copy()
        n = self._n_dofs
        power = np.abs(torques * self._qvel)
        self._joint_state = _SimJointState(
            names=[str(i) for i in range(n)],
            pos=self._qpos.copy(),
            vel=self._qvel.copy(),
            eff=torques,
            temp_mos=_SIM_TEMP_MOS + power * 0.5 + np.random.uniform(-0.5, 0.5, n),
            temp_rotor=_SIM_TEMP_ROTOR + power * 0.8 + np.random.uniform(-0.5, 0.5, n),
            timestamp=time.time(),
        )

    # ---- Robot protocol ------------------------------------------------------

    def num_dofs(self) -> int:
        return self._n_dofs

    def get_joint_pos(self) -> np.ndarray:
        with self._lock:
            return self._qpos.copy()

    def get_joint_state(self) -> Dict[str, np.ndarray]:
        with self._lock:
            return {"pos": self._qpos.copy(), "vel": self._qvel.copy()}

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        with self._command_lock:
            self._tcp_command = None            # a joint command replaces a pose target, as on the real robot
            self._set_joint_pos(joint_pos)

    def _set_joint_pos(self, joint_pos: np.ndarray) -> None:
        pos = np.array(joint_pos, dtype=float)
        if self._joint_limits is not None:
            arm_end = self._gripper_index if self._gripper_index is not None else len(pos)
            pos[:arm_end] = np.clip(
                pos[:arm_end],
                self._joint_limits[:, 0],
                self._joint_limits[:, 1],
            )
        if self._gripper_index is not None and self._gripper_limits is not None:
            pos[self._gripper_index] = np.clip(
                pos[self._gripper_index],
                min(self._gripper_limits),
                max(self._gripper_limits),
            )
        with self._lock:
            self._qpos = pos
            n = min(len(pos), self._model.nq)
            mj_qpos = self._cmd_to_mj_qpos(pos)
            self._data.qpos[:n] = mj_qpos[:n]
            mujoco.mj_forward(self._model, self._data)
            self._update_joint_state()

    @property
    def kdl(self) -> MuJoCoKDL:
        """The arm's kinematics (forward kinematics, Jacobians), as ``MotorChainRobot.kdl``."""
        return self._kdl

    def get_tcp_pose(self, site: Optional[str] = None, q: Optional[np.ndarray] = None) -> np.ndarray:
        """The pose (4x4, world frame) of ``site`` (default ``grasp_site``; ``tcp_site`` is the other one).

        Args:
            site: the site to report.
            q: joint positions to compute it at (the arm's six, or more: the gripper's does not move the
                sites); default: the robot's current ones.

        As MotorChainRobot.get_tcp_pose. Raises RuntimeError on a robot without an arm (a gripper on its own).
        """
        require_arm(type(self).__name__, self._n_dofs, self._gripper_index)
        if q is None:
            with self._lock:
                q = self._qpos.copy()
        q = np.asarray(q, dtype=float)
        return self._kdl.fk(q[: self._gripper_index] if self._gripper_index is not None else q, site)

    def command_tcp_pose(self, target_pose: np.ndarray, gripper: float, site: str = "grasp_site") -> None:
        """Track a pose (4x4) of ``site`` with the arm, and move the gripper to ``gripper`` (normalized, 0-1),
        as MotorChainRobot.command_tcp_pose: one step of the same QP every control tick. Kinematic: each
        tick the arm joints reach q + dq (the real arm's position control only approaches it)."""
        require_arm(type(self).__name__, self._n_dofs, self._gripper_index)
        with self._command_lock:
            self._tcp_command = (np.array(target_pose, dtype=float), float(gripper), site)
        if self._tcp_thread is None:
            self._tcp_thread = threading.Thread(target=self._tcp_loop, name="sim-tcp-control", daemon=True)
            self._tcp_thread.start()

    def _tcp_loop(self) -> None:
        next_tick = time.monotonic()
        while not self._tcp_stop.is_set():
            next_tick += _CONTROL_DT
            with self._command_lock:
                command = self._tcp_command
                if command is not None:
                    self.tcp_step(*command)
            delay = next_tick - time.monotonic()
            if delay > 0:
                self._tcp_stop.wait(delay)
            else:
                next_tick = time.monotonic()      # behind (a slow solve): don't try to catch up

    def tcp_step(self, target_pose: np.ndarray, gripper: float, site: str = "grasp_site") -> Optional[np.ndarray]:
        """One control tick toward a pose target (what the loop runs; public for stepping in tests).
        Returns the arm's dq, or None if the QP had no solution (the arm then holds; the real arm goes
        limp under gravity compensation instead). The limits given to the constructor apply."""
        with self._lock:
            q = self._qpos.copy()
        dq = self._arm_step(q, np.asarray(target_pose, dtype=float), site)
        new = q.copy()
        if dq is not None:
            new[:6] = q[:6] + dq
        if self._gripper_index is not None:
            new[self._gripper_index] = self._gripper_toward(q[self._gripper_index], float(gripper))
        self._set_joint_pos(new)
        with self._lock:
            self._qvel = np.zeros(self._n_dofs)
            if dq is not None:
                self._qvel[:6] = dq / _CONTROL_DT
        return dq

    def _arm_step(self, q: np.ndarray, target_pose: np.ndarray, site: str) -> Optional[np.ndarray]:
        """The arm joints' change this tick, or None if the QP had no solution."""
        dq = self._pose_qp.step(self._kdl, q[:6], target_pose, site)
        if dq is not None and self.max_joint_speed is not None:
            step = self.max_joint_speed * _CONTROL_DT
            dq = np.clip(dq, -step, step)
        return dq

    def _gripper_toward(self, opening: float, target: float) -> float:
        if self.gripper_speed is None:
            return target
        step = self.gripper_speed * _CONTROL_DT
        return opening + float(np.clip(target - opening, -step, step))

    def move_joints(self, target_joint_positions: np.ndarray, time_interval_s: float = 2.0) -> None:
        """Move to these joint positions in a straight line in joint space, blocking: as
        MotorChainRobot.move_joints (50 joint commands over ``time_interval_s``)."""
        current = self.get_joint_pos()
        target = np.asarray(target_joint_positions, dtype=float)
        assert len(current) == len(target)
        steps = 50
        for i in range(steps + 1):
            alpha = i / steps
            self.command_joint_pos((1 - alpha) * current + alpha * target)
            time.sleep(time_interval_s / steps)

    def command_target_vel(self, joint_vel: np.ndarray) -> None:
        with self._lock:
            self._qvel = np.array(joint_vel, dtype=float)
            self._update_joint_state()

    def command_joint_state(self, joint_state: Dict[str, np.ndarray]) -> None:
        self.command_joint_pos(joint_state["pos"])
        if "vel" in joint_state:
            self.command_target_vel(joint_state["vel"])

    def get_observations(self) -> Dict[str, np.ndarray]:
        with self._lock:
            self._update_joint_state()
            eff = self._joint_state.eff
            if self._gripper_index is None:
                return {
                    "joint_pos": self._qpos.copy(),
                    "joint_vel": self._qvel.copy(),
                    "joint_eff": eff.copy(),
                }
            else:
                gi = self._gripper_index
                return {
                    "joint_pos": self._qpos[:gi].copy(),
                    "joint_vel": self._qvel[:gi].copy(),
                    "joint_eff": eff[:gi].copy(),
                    "gripper_pos": np.array([self._qpos[gi]]),
                    "gripper_vel": np.array([self._qvel[gi]]),
                    "gripper_eff": np.array([eff[gi]]),
                }

    def get_motor_torques(self) -> Optional[np.ndarray]:
        """Return the last computed gravity compensation torques."""
        return self._last_motor_torques

    def get_robot_info(self) -> Dict[str, Any]:
        return {
            "joint_limits": self._joint_limits,
            "gripper_limits": self._gripper_limits,
            "gripper_index": self._gripper_index,
            "sim": True,
        }

    def close(self) -> None:
        self._tcp_stop.set()
        if self._tcp_thread is not None:
            self._tcp_thread.join(timeout=1.0)
            self._tcp_thread = None
