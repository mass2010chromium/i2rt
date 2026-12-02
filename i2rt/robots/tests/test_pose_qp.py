"""The end-effector pose controller (i2rt/robots/pose_qp.py) and SimRobot.command_tcp_pose."""

import time
import warnings

import cvxpy as cp
import numpy as np
import pytest

from i2rt.robots import pose_qp
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.pose_qp import PoseQP, get_6d_error
from i2rt.robots.utils import ArmType, GripperType

HOME = np.array([0.0, 1.2, 1.3, -0.5, 0.0, 0.0, 1.0])


def _quad_form_qp(limits: np.ndarray) -> tuple:
    """The controller as first written (quad_form of the same terms), to check the DPP form against."""
    J, dx, q, qb = cp.Parameter((6, 6)), cp.Parameter(6), cp.Parameter(6), cp.Parameter(6)
    dq = cp.Variable(6)
    objective = (cp.quad_form(dx - J @ dq, np.diag(pose_qp.W_X)) + cp.quad_form(dq, np.diag(pose_qp.W_V))
                 + cp.quad_form(q - qb + dq, np.diag(pose_qp.W_B)))
    problem = cp.Problem(cp.Minimize(objective), [limits[:, 0] <= q + dq, limits[:, 1] >= q + dq])
    return problem, (J, dx, q, qb, dq)


def test_dpp_form_matches_the_original_controller() -> None:
    robot = get_yam_robot(sim=True)
    try:
        limits = np.array(robot.get_robot_info()["joint_limits"])[:6]
        qp = PoseQP(limits)
        ref, (J, dx, q, qb, dq) = _quad_form_qp(limits)
        rng = np.random.default_rng(0)
        for i in range(10):
            q0 = np.clip(HOME[:6] + rng.normal(0, 0.3, 6), limits[:, 0] + 0.01, limits[:, 1] - 0.01)
            if i == 0:
                q0 = limits[:, 1] - 0.002          # at the limits: the constraints are active
            cur = robot._kdl.fk(q0)
            target = cur.copy()
            target[:3, 3] += rng.normal(0, 0.01, 3)
            err = get_6d_error(target, cur)
            jac = robot._kdl.compute_jacobian(q0)
            J.value, dx.value, q.value, qb.value = jac[:, :6], err, q0, np.zeros(6)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # the original form is not DPP
                ref.solve(solver="SCS")
            assert np.abs(qp.solve(q0, jac, err) - dq.value).max() < 5e-4
    finally:
        robot.close()


def test_sim_robot_reaches_a_pose_target(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without the pull toward the bias configuration, the controller has no steady-state error.
    monkeypatch.setattr(pose_qp, "W_B", pose_qp.W_B * 0)
    robot = get_yam_robot(sim=True)
    try:
        robot.command_joint_pos(HOME)
        start = robot._kdl.fk(robot.get_joint_pos()[:6])
        target = start.copy()
        target[:3, 3] += [0.02, -0.01, 0.02]
        c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
        target[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ start[:3, :3]
        for _ in range(300):
            robot.tcp_step(target, 0.3)
        reached = robot._kdl.fk(robot.get_joint_pos()[:6])
        assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) < 5e-4
        assert np.linalg.norm(get_6d_error(target, reached)[:3]) < np.radians(0.1)
        assert robot.get_joint_pos()[6] == pytest.approx(0.3)
    finally:
        robot.close()


def test_a_joint_command_replaces_a_pose_target() -> None:
    robot = get_yam_robot(sim=True)
    try:
        robot.command_joint_pos(HOME)
        target = robot._kdl.fk(robot.get_joint_pos()[:6])
        target[:3, 3] += [0.0, 0.0, 0.03]
        robot.command_tcp_pose(target, 1.0)          # the control thread tracks it
        time.sleep(0.1)
        assert not np.allclose(robot.get_joint_pos(), HOME)
        robot.command_joint_pos(HOME)
        time.sleep(0.05)
        assert np.allclose(robot.get_joint_pos(), HOME)
    finally:
        robot.close()


def _motor_chain_robot_for_fk(xml_path: str, q: np.ndarray) -> MotorChainRobot:
    """A MotorChainRobot without hardware: only what get_tcp_pose reads (its KDL, joints, arm shape)."""
    import threading
    from types import SimpleNamespace

    from i2rt.utils.mujoco_utils import MuJoCoKDL

    robot = object.__new__(MotorChainRobot)
    robot.kdl = MuJoCoKDL(xml_path)
    robot.motor_chain = [None] * 7
    robot._gripper_index = 6
    robot._state_lock = threading.Lock()
    robot._joint_state = SimpleNamespace(pos=np.array(q, dtype=float))
    return robot


def test_get_tcp_pose_is_the_same_on_the_sim_and_the_real_robot() -> None:
    sim = get_yam_robot(sim=True)
    try:
        sim.command_joint_pos(HOME)
        real = _motor_chain_robot_for_fk(sim.xml_path, HOME)
        other = HOME.copy()
        other[:6] += [0.3, -0.2, 0.1, 0.2, -0.1, 0.4]
        for site in (None, "grasp_site", "tcp_site"):
            # The current joints, and any others (q: the arm's six, or with the gripper's).
            assert np.allclose(sim.get_tcp_pose(site), real.get_tcp_pose(site))
            for q in (other, other[:6]):
                assert np.allclose(sim.get_tcp_pose(site, q=q), real.get_tcp_pose(site, q=q))
        assert np.allclose(sim.get_tcp_pose(q=HOME), sim.get_tcp_pose())
        assert not np.allclose(sim.get_tcp_pose(q=other), sim.get_tcp_pose())
        # q is only an input: the robot stays where it is.
        assert np.allclose(sim.get_joint_pos(), HOME)
        assert np.allclose(sim.get_tcp_pose(), sim.kdl.fk(HOME[:6]))
    finally:
        sim.close()


@pytest.mark.parametrize("gripper", [GripperType.LINEAR_4310, GripperType.CRANK_4310])
def test_a_gripper_on_its_own_has_no_pose(gripper: GripperType) -> None:
    robot = get_yam_robot(arm_type=ArmType.NO_ARM, gripper_type=gripper, sim=True)
    try:
        with pytest.raises(RuntimeError, match="no arm"):
            robot.get_tcp_pose()
        with pytest.raises(RuntimeError, match="no arm"):
            robot.command_tcp_pose(np.eye(4), 0.5)
        robot.command_joint_pos(np.array([0.5]))          # its joint commands are still accepted
        assert robot.get_joint_pos().shape == (1,)
    finally:
        robot.close()


def test_has_arm() -> None:
    assert pose_qp.has_arm(7, 6)            # YAM: six arm joints, then the gripper
    assert pose_qp.has_arm(6, None)         # an arm without a gripper
    assert not pose_qp.has_arm(1, 0)        # a gripper on its own
    assert not pose_qp.has_arm(0, None)
