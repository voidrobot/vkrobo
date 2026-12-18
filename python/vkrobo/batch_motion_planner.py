# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Batched motion planner wrapper (1:1 Top-Down API compatible with curobo.batch_motion_planner)."""

from __future__ import annotations

from typing import Any, List

import numpy as np

from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.trajectory_optimizer import TrajectoryOptimizerResult
from vkrobo.types import GoalToolPose, JointState, Pose


class BatchMotionPlanner(MotionPlanner):
    """Batched motion planner delegating each problem to C++17 + Vulkan MotionPlanner."""

    @property
    def batch_size(self) -> int:
        return int(self.config.max_batch_size)

    def plan_pose(
        self,
        goal_tool_poses: GoalToolPose | Pose,
        current_state: JointState,
        use_implicit_goal: bool = True,
        max_attempts: int = 1,
        enable_graph_attempt: int = 0,
        tool_relative_transform_target: Any = None,
        finetune_attempts: int = 1,
        outer_iterations: int = 1,
        success_ratio: float = 1.0,
        **kwargs: Any,
    ) -> TrajectoryOptimizerResult:
        if isinstance(goal_tool_poses, Pose):
            goal_tool_poses = GoalToolPose.from_poses({self.tool_frames[0]: goal_tool_poses})
        B = goal_tool_poses.batch_size
        if B == 1:
            return super().plan_pose(
                goal_tool_poses, current_state,
                use_implicit_goal=use_implicit_goal,
                max_attempts=max_attempts, enable_graph_attempt=enable_graph_attempt,
                tool_relative_transform_target=tool_relative_transform_target,
                finetune_attempts=finetune_attempts, outer_iterations=outer_iterations,
            )
        results: List[TrajectoryOptimizerResult] = []
        for i in range(B):
            g_i = GoalToolPose(
                goal_tool_poses.tool_frames,
                goal_tool_poses.position[i : i + 1],
                goal_tool_poses.quaternion[i : i + 1],
            )
            cp = current_state.position
            c_pos = cp[i : i + 1] if (cp.ndim >= 2 and cp.shape[0] > 1) else cp
            c_i = JointState.from_position(c_pos, joint_names=current_state.joint_names)
            results.append(super().plan_pose(
                g_i, c_i, max_attempts=max_attempts, enable_graph_attempt=enable_graph_attempt,
                finetune_attempts=finetune_attempts, outer_iterations=outer_iterations,
            ))
        pos = np.stack([r.js_solution.position for r in results], axis=0)
        succ = np.concatenate([r.success for r in results], axis=0)
        js = JointState.from_position(pos, joint_names=self.joint_names)
        return TrajectoryOptimizerResult(
            success=succ,
            solution=pos[:, None, :, :],
            js_solution=js,
            interpolated_trajectory=js.clone(),
            interpolated_last_tstep=np.concatenate([r.interpolated_last_tstep for r in results], axis=0),
            position_error=np.concatenate([r.position_error for r in results], axis=0),
            rotation_error=np.concatenate([r.rotation_error for r in results], axis=0),
            trajectory_dt=results[0].trajectory_dt,
            solve_time=sum(r.solve_time for r in results),
            total_time=sum(r.total_time for r in results),
        )


__all__ = ["BatchMotionPlanner", "MotionPlannerCfg"]
