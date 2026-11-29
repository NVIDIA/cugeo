# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA device identity for development evidence.

The probe uses the active CuPy device and CUDA runtime. It does not inspect the
cugeo-proj shared library or make a runtime qualification claim.
"""

from __future__ import annotations

import uuid
from typing import Any


class DeviceIdentityError(RuntimeError):
    """The active CUDA device identity could not be inspected."""


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.split(b"\0", 1)[0].decode("utf-8", "replace")
    return str(value)


def _uuid(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        raw = bytes((int(byte) & 0xFF for byte in value))
        return str(uuid.UUID(bytes=raw))
    except (TypeError, ValueError) as error:
        raise DeviceIdentityError("CUDA returned an unreadable device UUID") from error


def cuda_runtime_lane(cp: Any) -> dict[str, Any]:
    """Return the identity of CuPy's active CUDA device and runtime."""

    try:
        device = cp.cuda.Device()
        properties = cp.cuda.runtime.getDeviceProperties(int(device.id))
        major = int(properties["major"])
        minor = int(properties["minor"])
        return {
            "compute_capability": f"{major}.{minor}",
            "driver_version": int(cp.cuda.runtime.driverGetVersion()),
            "runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
            "device_name": _text(properties["name"]),
            "device_uuid": _uuid(properties["uuid"]),
            "multiprocessors": int(properties["multiProcessorCount"]),
            "total_global_memory_bytes": int(properties["totalGlobalMem"]),
        }
    except DeviceIdentityError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise DeviceIdentityError(f"CUDA device identity is unavailable: {error}") from error
