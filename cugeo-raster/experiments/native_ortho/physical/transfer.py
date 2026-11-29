# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python array transfers and export diagnostics with a per-run ledger.

Native model uploads are owned and reported by its native adapter. This ledger
records only calls through these Python array-binding helpers.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cupy as cp


@dataclass(slots=True)
class TransferRecord:
    direction: str
    label: str
    bytes: int


@dataclass(slots=True)
class TransferLedger:
    """Transfers performed while the ledger was active."""

    records: list[TransferRecord] = field(default_factory=list)

    def summary(self) -> dict[str, dict[str, int]]:
        totals: dict[str, dict[str, int]] = {}
        for record in self.records:
            entry = totals.setdefault(record.direction, {"count": 0, "bytes": 0})
            entry["count"] += 1
            entry["bytes"] += record.bytes
        return totals


_active = threading.local()


@contextmanager
def recording(ledger: TransferLedger) -> Iterator[TransferLedger]:
    """Record transfers made by this thread into ``ledger``."""
    previous = getattr(_active, "ledger", None)
    _active.ledger = ledger
    try:
        yield ledger
    finally:
        _active.ledger = previous


def _record(direction: str, label: str, nbytes: int) -> None:
    ledger: TransferLedger | None = getattr(_active, "ledger", None)
    if ledger is not None:
        ledger.records.append(TransferRecord(direction, label, nbytes))


def to_device(array: np.ndarray, *, label: str) -> cp.ndarray:
    """Copy a host array to the current device on the active stream."""
    import cupy as cp
    from cupyx.profiler import time_range

    with time_range(f"h2d:{label}"):
        result = cp.asarray(array)
    _record("h2d", label, int(np.asarray(array).nbytes))
    return result


def to_host(array: cp.ndarray, *, label: str) -> np.ndarray:
    """Copy a device array to the host; this synchronizes the active stream."""
    import cupy as cp
    from cupyx.profiler import time_range

    with time_range(f"d2h:{label}"):
        result = cp.asnumpy(array)
    _record("d2h", label, int(result.nbytes))
    return result
