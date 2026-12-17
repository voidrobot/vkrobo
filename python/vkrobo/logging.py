# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Logging utilities (API-compatible with curobo.logging)."""

from __future__ import annotations

import logging
from typing import NoReturn

_LOGGER = logging.getLogger("vkrobo")


def setup_logger(level: str | int = "warning") -> logging.Logger:
    if isinstance(level, str):
        lvl = getattr(logging, level.upper(), logging.WARNING)
    else:
        lvl = int(level)
    if not _LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s][vkrobo] %(message)s"))
        _LOGGER.addHandler(handler)
    _LOGGER.setLevel(lvl)
    return _LOGGER


def log_debug(msg: str) -> None:
    _LOGGER.debug(msg)


def log_info(msg: str) -> None:
    _LOGGER.info(msg)


def log_warn(msg: str) -> None:
    _LOGGER.warning(msg)


def log_and_raise(msg: str) -> NoReturn:
    _LOGGER.error(msg)
    raise ValueError(msg)


__all__ = ["log_and_raise", "log_debug", "log_info", "log_warn", "setup_logger"]
