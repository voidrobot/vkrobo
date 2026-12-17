# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""General numerical optimizers (1:1 Top-Down API compatible with curobo.optim, zero PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from vkrobo._native import as_f32
from vkrobo.types import DeviceCfg


@dataclass
class LBFGSOptCfg:
    num_iters: int = 50
    history_m: int = 8
    step_scale: float = 1.0
    line_search_scale: List[float] = field(default_factory=lambda: [0.01, 0.1, 0.5, 1.0])
    num_rollout_instances: int = 1
    store_debug: bool = False
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    @classmethod
    def create_data_dict(cls, data_dict: Dict[str, Any], device_cfg: Optional[DeviceCfg] = None) -> Dict[str, Any]:
        out = {
            "num_iters": int(data_dict.get("num_iters", 50)),
            "history_m": int(data_dict.get("history_m", 8)),
            "step_scale": float(data_dict.get("step_scale", 1.0)),
            "line_search_scale": list(data_dict.get("line_search_scale", [0.01, 0.1, 0.5, 1.0])),
            "store_debug": bool(data_dict.get("store_debug", False)),
            "device_cfg": device_cfg or DeviceCfg(),
        }
        return out


class LBFGSOpt:
    """Two-loop L-BFGS optimizer with backtracking Armijo line search over any Rollout."""

    def __init__(self, config: LBFGSOptCfg, rollouts: List[Any], use_cuda_graph: bool = False) -> None:
        self.config = config
        self.rollouts = rollouts
        self.num_problems = 1
        self._trace: List[np.ndarray] = []

    def update_num_problems(self, batch_size: int) -> None:
        self.num_problems = int(batch_size)

    def reinitialize(self, init_action: np.ndarray) -> None:
        self._trace.clear()

    def optimize(self, init_action: np.ndarray) -> np.ndarray:
        x = as_f32(init_action).copy()
        rollout = self.rollouts[0]
        self._trace = [x.copy()]
        s_hist: List[np.ndarray] = []
        y_hist: List[np.ndarray] = []
        m = max(1, self.config.history_m)

        cost, grad = rollout.evaluate_with_grad(x)
        for _ in range(self.config.num_iters):
            q = grad.copy()
            alphas = []
            for s, y in zip(reversed(s_hist), reversed(y_hist)):
                sy = np.sum(s * y, axis=(-2, -1), keepdims=True)
                rho = np.where(np.abs(sy) > 1e-12, 1.0 / np.where(np.abs(sy) > 1e-12, sy, 1.0), 0.0)
                a = rho * np.sum(s * q, axis=(-2, -1), keepdims=True)
                alphas.append(a)
                q = q - a * y
            if s_hist:
                sy = np.sum(s_hist[-1] * y_hist[-1], axis=(-2, -1), keepdims=True)
                yy = np.sum(y_hist[-1] * y_hist[-1], axis=(-2, -1), keepdims=True)
                gamma = np.where(yy > 1e-12, np.clip(sy / np.where(yy > 1e-12, yy, 1.0), 1e-5, 1e3), 1.0)
                r = gamma * q
            else:
                r = q
            for (s, y), a in zip(zip(s_hist, y_hist), reversed(alphas)):
                sy = np.sum(s * y, axis=(-2, -1), keepdims=True)
                rho = np.where(np.abs(sy) > 1e-12, 1.0 / np.where(np.abs(sy) > 1e-12, sy, 1.0), 0.0)
                b = rho * np.sum(y * r, axis=(-2, -1), keepdims=True)
                r = r + s * (a - b)
            direction = -r
            # Backtracking line search
            step_size = float(self.config.step_scale)
            best_x, best_c, best_g = x, cost, grad
            for alpha in [step_size, 0.5 * step_size, 0.1 * step_size, 0.01 * step_size, 1e-3 * step_size, 1e-4 * step_size]:
                cand = x + alpha * direction
                c_new, g_new = rollout.evaluate_with_grad(cand)
                improved = c_new < best_c
                if np.any(improved):
                    mask = improved.reshape((-1,) + (1,) * (x.ndim - 1))
                    best_x = np.where(mask, cand, best_x)
                    best_c = np.where(improved, c_new, best_c)
                    best_g = np.where(mask, g_new, best_g)
                    if np.all(improved):
                        break
            s_k = best_x - x
            y_k = best_g - grad
            s_hist.append(s_k)
            y_hist.append(y_k)
            if len(s_hist) > m:
                s_hist.pop(0)
                y_hist.pop(0)
            x, cost, grad = best_x, best_c, best_g
            if self.config.store_debug:
                self._trace.append(x.copy())
        return x

    def get_recorded_trace(self) -> Dict[str, List[np.ndarray]]:
        return {"debug": list(self._trace)}


@dataclass
class MPPICfg:
    num_iters: int = 20
    num_particles: int = 64
    beta: float = 0.1
    init_cov: float = 0.5
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)


class MPPI:
    def __init__(self, config: MPPICfg, rollouts: List[Any]) -> None:
        self.config = config
        self.rollouts = rollouts

    def optimize(self, init_action: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(123)
        mean = as_f32(init_action).copy()
        std = float(self.config.init_cov)
        rollout = self.rollouts[0]
        for _ in range(self.config.num_iters):
            noise = rng.normal(0.0, std, size=(self.config.num_particles,) + mean.shape).astype(np.float32)
            samples = mean[None, ...] + noise
            costs = np.array([float(np.mean(rollout.evaluate_action(s).costs_and_constraints.get_sum_cost())) for s in samples])
            shifted = -(costs - np.min(costs)) / max(self.config.beta, 1e-6)
            w = np.exp(np.clip(shifted, -50.0, 0.0))
            w /= max(float(np.sum(w)), 1e-12)
            mean = np.tensordot(w, samples, axes=(0, 0)).astype(np.float32)
            std *= 0.9
        return mean


@dataclass
class EvolutionStrategiesCfg(MPPICfg):
    pass


class EvolutionStrategies(MPPI):
    pass


class MultiStageOptimizer:
    def __init__(self, optimizers: List[Any]) -> None:
        self.optimizers = list(optimizers)

    def optimize(self, init_action: np.ndarray) -> np.ndarray:
        x = init_action
        for opt in self.optimizers:
            x = opt.optimize(x)
        return x


@dataclass
class ScipyOptCfg:
    method: str = "L-BFGS-B"
    maxiter: int = 50


class ScipyOpt:
    def __init__(self, config: ScipyOptCfg, rollouts: List[Any]) -> None:
        self.config = config
        self.rollouts = rollouts

    def optimize(self, init_action: np.ndarray) -> np.ndarray:
        from scipy.optimize import minimize

        x0 = as_f32(init_action)
        shape = x0.shape
        rollout = self.rollouts[0]

        def _fn(flat_x: np.ndarray):
            c, g = rollout.evaluate_with_grad(flat_x.reshape(shape).astype(np.float32))
            return float(np.sum(c)), g.reshape(-1).astype(np.float64)

        res = minimize(_fn, x0.reshape(-1).astype(np.float64), method=self.config.method,
                       jac=True, options={"maxiter": self.config.maxiter})
        return res.x.reshape(shape).astype(np.float32)


__all__ = [
    "EvolutionStrategies",
    "EvolutionStrategiesCfg",
    "LBFGSOpt",
    "LBFGSOptCfg",
    "MPPI",
    "MPPICfg",
    "MultiStageOptimizer",
    "ScipyOpt",
    "ScipyOptCfg",
]
