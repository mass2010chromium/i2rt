"""The YAM's end-effector pose controller, one control tick at a time.

Each tick solves a small QP for the joint change ``dq`` that best closes the 6D error between a
target pose and the current one (through the site's Jacobian), with a small penalty on ``dq`` and a
weak pull toward a bias configuration, inside the joint limits:

    min  |dx - J dq|^2_Wx + |dq|^2_Wv + |q - q_bias + dq|^2_Wb    s.t.  lo <= q + dq <= hi

``MotorChainRobot`` runs it in its control loop (``command_tcp_pose``) and commands ``q + dq`` through
the motors' position control; ``SimRobot`` runs it kinematically (``q <- q + dq`` each tick), so
both follow a pose target with the same controller.

The objective is written with ``sum_squares`` of parameter-affine terms (DPP), so cvxpy compiles the
problem once and each tick only re-solves it (about 4x faster than with ``quad_form`` of the same
terms, the same solution within the solver's tolerance).
"""

from typing import Optional

import cvxpy as cp
import mujoco
import numpy as np

from i2rt.utils.mujoco_utils import MuJoCoKDL

# The weights the controller was tuned with (diagonal).
W_X = np.array([1, 1, 1, 1, 1, 1], dtype=float)                    # pose error (rot, pos)
W_V = np.array([1, 1, 1, 1, 1, 1], dtype=float) * 0.02             # joint change
W_B = np.array([10, 1, 1, 1, 1, 1], dtype=float) * 0.0001          # pull toward the bias configuration


ARM_JOINTS = 6
"""The arm joints the controller drives (the YAM's)."""


def has_arm(n_dofs: int, gripper_index: Optional[int]) -> bool:
    """Whether a robot of ``n_dofs`` joints has an arm before its gripper (the joints up to ``gripper_index``).
    A gripper on its own has none: its ``grasp_site`` is only a fixed offset in the gripper's own frame, not a
    pose in the world, so it has no pose to report or track (``get_tcp_pose``, ``command_tcp_pose``)."""
    arm = n_dofs if gripper_index is None else gripper_index
    return arm >= ARM_JOINTS


def require_arm(robot_name: str, n_dofs: int, gripper_index: Optional[int]) -> None:
    if not has_arm(n_dofs, gripper_index):
        raise RuntimeError(f"{robot_name} has no arm (a gripper on its own): it has no end-effector pose in the world")


def get_6d_error(target_4x4: np.ndarray, current_4x4: np.ndarray) -> np.ndarray:
    """
    Computes target - current, as a 6d difference vector (rot, pos).
    Assumes both matrices are in a shared (world) frame.
    Returns the result in the world frame. (involves rotating by current,
        since the difference computed is in the "current" frame.)
    """
    # Translation error
    pos_err = target_4x4[:3, 3] - current_4x4[:3, 3]

    # Rotation error
    q_curr = np.zeros(4)
    q_targ = np.zeros(4)
    mujoco.mju_mat2Quat(q_curr, current_4x4[:3, :3].flatten())
    mujoco.mju_mat2Quat(q_targ, target_4x4[:3, :3].flatten())

    rot_err = np.zeros(3)
    # Computes the 3D rotation vector that maps q_curr to q_targ
    mujoco.mju_subQuat(rot_err, q_targ, q_curr)

    return np.concatenate([current_4x4[:3, :3] @ rot_err, pos_err])


class PoseQP:
    """The QP, built once for a 6-joint arm's limits; ``solve`` runs one tick."""

    def __init__(self, joint_limits: np.ndarray, bias_config: Optional[np.ndarray] = None, solver: str = "SCS"):
        limits = np.asarray(joint_limits, dtype=float)[:6]
        self.solver = solver
        self.bias_config = np.zeros(6) if bias_config is None else np.asarray(bias_config, dtype=float)
        self._J = cp.Parameter((6, 6))
        self._dx = cp.Parameter(6)
        self._q = cp.Parameter(6)
        self._q_bias = cp.Parameter(6)
        self._dq = cp.Variable(6)
        objective = (
            cp.sum_squares(cp.multiply(np.sqrt(W_X), self._dx - self._J @ self._dq))
            + cp.sum_squares(cp.multiply(np.sqrt(W_V), self._dq))
            + cp.sum_squares(cp.multiply(np.sqrt(W_B), self._q - self._q_bias + self._dq))
        )
        constraints = [limits[:, 0] <= self._q + self._dq, limits[:, 1] >= self._q + self._dq]
        self._problem = cp.Problem(cp.Minimize(objective), constraints)

    def solve(self, q: np.ndarray, jac: np.ndarray, dx: np.ndarray) -> Optional[np.ndarray]:
        """The joint change for this tick, or None if the QP has no solution."""
        self._J.value = np.asarray(jac, dtype=float)[:, :6]
        self._dx.value = np.asarray(dx, dtype=float)
        self._q.value = np.asarray(q, dtype=float)[:6]
        self._q_bias.value = self.bias_config
        try:
            self._problem.solve(solver=self.solver)
        except cp.SolverError:
            return None
        return None if self._dq.value is None else np.array(self._dq.value)

    def step(self, kdl: MuJoCoKDL, q: np.ndarray, target_pose: np.ndarray, site: str = "grasp_site") -> Optional[np.ndarray]:
        """One tick toward ``target_pose`` (4x4) for ``site``, with a ``MuJoCoKDL`` for FK and the Jacobian.
        ``q`` holds at least the six arm joints (the rest, such as a gripper, are passed through to the KDL)."""
        cur_pose = kdl.fk(q, site)
        dx = get_6d_error(target_pose, cur_pose)
        jac = kdl.compute_jacobian(q, site)     # after fk with the same q: MuJoCoKDL's Jacobian reuses its kinematics
        return self.solve(q, jac, dx)
