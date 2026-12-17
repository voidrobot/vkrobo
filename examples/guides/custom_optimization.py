# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Custom optimization guide (1:1 port of curobo/examples/guides/custom_optimization.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.optim import LBFGSOpt, LBFGSOptCfg
from vkrobo.profiling import CudaEventTimer
from vkrobo.rollout import RosenbrockCfg, RosenbrockRollout
from vkrobo.types import DeviceCfg


def custom_optimization_example() -> bool:
    device_cfg = DeviceCfg(device="cpu")
    rb_cfg = RosenbrockCfg(a=1.0, b=100.0, dimensions=2, time_horizon=1, time_action_horizon=1, device_cfg=device_cfg)
    opt_cfg = LBFGSOptCfg(**LBFGSOptCfg.create_data_dict({"num_iters": 80, "history_m": 8, "store_debug": True}, device_cfg))
    rollouts = [RosenbrockRollout(rb_cfg) for _ in range(opt_cfg.num_rollout_instances)]
    optimizer = LBFGSOpt(opt_cfg, rollouts)

    batch_size = 4
    optimizer.update_num_problems(batch_size)
    rollouts[0].batch_size = batch_size
    init_action = rollouts[0].get_initial_action()
    init_cost = float(np.mean(rollouts[0].evaluate_action(init_action).costs_and_constraints.get_sum_cost()))

    with CudaEventTimer() as timer:
        optimizer.reinitialize(init_action)
        opt_action = optimizer.optimize(init_action)

    final_cost = float(np.mean(rollouts[0].evaluate_action(opt_action).costs_and_constraints.get_sum_cost()))
    trace = optimizer.get_recorded_trace()["debug"]
    assert len(trace) > 1
    assert final_cost < init_cost, f"Expected cost reduction: {init_cost} -> {final_cost}"
    print(f"[custom_optimization] PASS: cost {init_cost:.4f} -> {final_cost:.6f} in {timer.elapsed_ms:.2f} ms")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert custom_optimization_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
