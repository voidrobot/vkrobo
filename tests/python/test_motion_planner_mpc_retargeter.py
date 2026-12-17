# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""MotionPlanner, BatchMotionPlanner, MPC, Retargeter, and Optimizers tests (_src/motion, _src/optim)."""

from __future__ import annotations

import numpy as np

from vkrobo.batch_motion_planner import BatchMotionPlanner
from vkrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.motion_retargeter import MotionRetargeter, MotionRetargeterCfg, SequenceGoalToolPose
from vkrobo.optim import (
    EvolutionStrategies,
    EvolutionStrategiesCfg,
    LBFGSOpt,
    LBFGSOptCfg,
    MPPI,
    MPPICfg,
    MultiStageOptimizer,
    ScipyOpt,
    ScipyOptCfg,
)
from vkrobo.rollout import RosenbrockCfg, RosenbrockRollout
from vkrobo.types import GoalToolPose, JointState


def test_motion_planner_cspace_pose_and_batch() -> None:
    cfg = MotionPlannerCfg.create(robot="franka.yml", scene_model="collision_table.yml")
    mp = MotionPlanner(cfg)
    assert mp.warmup()
    q0 = mp.default_joint_state
    q1 = JointState.from_position(q0.position + np.array([[0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                                  joint_names=mp.joint_names)
    res_c = mp.plan_cspace(q1, q0)
    assert bool(res_c.success.item())

    goal = mp.compute_kinematics(q1).tool_poses.as_goal()
    res_p = mp.plan_pose(goal, q0, max_attempts=3)
    assert bool(res_p.success.item())

    # BatchMotionPlanner with B=2
    bmp = BatchMotionPlanner(MotionPlannerCfg.create(robot="franka.yml", max_batch_size=2))
    g2 = GoalToolPose(
        tool_frames=goal.tool_frames,
        position=np.concatenate([goal.position, goal.position], axis=0),
        quaternion=np.concatenate([goal.quaternion, goal.quaternion], axis=0),
    )
    res_b = bmp.plan_pose(g2, q0, max_attempts=2)
    assert res_b.success.shape == (2,)
    assert bool(np.all(res_b.success))


def test_mpc_closed_loop_tracking() -> None:
    cfg = ModelPredictiveControlCfg.create(robot="franka.yml", scene_model="collision_table.yml")
    mpc = ModelPredictiveControl(cfg)
    cur = mpc.default_joint_state
    mpc.setup(cur)
    q_goal = JointState.from_position(cur.position + np.array([[0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                                      joint_names=mpc.joint_names)
    mpc.update_goal_state(q_goal)
    for _ in range(5):
        res = mpc.optimize_action_sequence(cur)
        assert np.all(np.isfinite(res.next_action.position))
        cur = res.next_action


def test_motion_retargeter_dual_arm() -> None:
    cfg = MotionRetargeterCfg.create(robot="dual_ur10e.yml", use_mpc=False, num_seeds_global=16)
    rt = MotionRetargeter(cfg)
    fk = rt.kinematics.compute_kinematics(rt.default_joint_state).tool_poses
    res = rt.solve_frame(fk.as_goal())
    assert res.joint_state.position.shape == (1, rt.num_dof)
    assert np.all(np.isfinite(res.joint_state.position))


def test_general_optimizers_lbfgs_mppi_es_scipy_multistage() -> None:
    rb = RosenbrockRollout(RosenbrockCfg(a=1.0, b=100.0, dimensions=2))
    x0 = np.array([[[-0.5, 0.5]]], dtype=np.float32)
    c0 = float(rb.evaluate_action(x0).costs_and_constraints.get_sum_cost()[0])

    x_lbfgs = LBFGSOpt(LBFGSOptCfg(num_iters=40), [rb]).optimize(x0)
    assert float(rb.evaluate_action(x_lbfgs).costs_and_constraints.get_sum_cost()[0]) < c0

    x_mppi = MPPI(MPPICfg(num_iters=10, num_particles=32), [rb]).optimize(x0)
    assert np.all(np.isfinite(x_mppi))

    x_es = EvolutionStrategies(EvolutionStrategiesCfg(num_iters=10, num_particles=32), [rb]).optimize(x0)
    assert np.all(np.isfinite(x_es))

    x_scipy = ScipyOpt(ScipyOptCfg(maxiter=40), [rb]).optimize(x0)
    assert float(rb.evaluate_action(x_scipy).costs_and_constraints.get_sum_cost()[0]) < 1e-2

    x_ms = MultiStageOptimizer([MPPI(MPPICfg(num_iters=5, num_particles=16), [rb]),
                                LBFGSOpt(LBFGSOptCfg(num_iters=30), [rb])]).optimize(x0)
    assert float(rb.evaluate_action(x_ms).costs_and_constraints.get_sum_cost()[0]) < c0
