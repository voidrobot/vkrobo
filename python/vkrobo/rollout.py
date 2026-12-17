# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Analytic Rosenbrock rollout (1:1 Top-Down API compatible with curobo.rollout, zero PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from vkrobo._native import as_f32
from vkrobo.types import DeviceCfg


@dataclass
class RosenbrockCfg:
    a: float = 1.0
    b: float = 100.0
    dimensions: int = 2
    time_horizon: int = 1
    time_action_horizon: int = 1
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)


@dataclass
class _CostsAndConstraints:
    cost: np.ndarray

    def get_sum_cost(self) -> np.ndarray:
        return self.cost


@dataclass
class _RolloutEvalResult:
    costs_and_constraints: _CostsAndConstraints


class RosenbrockRollout:
    def __init__(self, config: RosenbrockCfg, use_cuda_graph: bool = False) -> None:
        self.config = config
        self.batch_size: int = 1

    def get_initial_action(self) -> np.ndarray:
        rng = np.random.default_rng(42)
        return rng.uniform(-1.5, 1.5, size=(self.batch_size, self.config.time_action_horizon, self.config.dimensions)).astype(np.float32)

    def evaluate_with_grad(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = as_f32(action)
        a, b = float(self.config.a), float(self.config.b)
        x0 = x[..., :-1]
        x1 = x[..., 1:]
        cost = np.sum((a - x0) ** 2 + b * (x1 - x0 ** 2) ** 2, axis=(-2, -1)).astype(np.float32)
        grad = np.zeros_like(x, dtype=np.float32)
        grad[..., :-1] += -2.0 * (a - x0) - 4.0 * b * x0 * (x1 - x0 ** 2)
        grad[..., 1:] += 2.0 * b * (x1 - x0 ** 2)
        return cost, grad

    def evaluate_action(self, action: np.ndarray) -> _RolloutEvalResult:
        cost, _ = self.evaluate_with_grad(action)
        return _RolloutEvalResult(_CostsAndConstraints(cost))


__all__ = ["RosenbrockCfg", "RosenbrockRollout"]
