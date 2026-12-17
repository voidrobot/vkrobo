# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Host wall-clock timer compatible with curobo.profiling.CudaEventTimer."""

from __future__ import annotations

import time


class CudaEventTimer:
    """Drop-in replacement for cuRobo CudaEventTimer using time.perf_counter."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self._elapsed: float = 0.0

    def start(self) -> "CudaEventTimer":
        self._start = time.perf_counter()
        return self

    def stop(self) -> float:
        self._elapsed = time.perf_counter() - self._start
        return self._elapsed

    @property
    def elapsed_s(self) -> float:
        return self._elapsed

    @property
    def elapsed_ms(self) -> float:
        return self._elapsed * 1000.0

    def __enter__(self) -> "CudaEventTimer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


__all__ = ["CudaEventTimer"]
