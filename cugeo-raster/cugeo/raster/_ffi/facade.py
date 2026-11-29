# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Late-bound access to the compatibility facade's shared binding services.

Operation modules are imported while ``cugeo.raster._core`` is still assembling.
Resolve these services at call time so internal consumers and tests that
replace the compatibility facade's loader/checker continue to observe one
process-wide authority rather than stale imported callables.
"""

from __future__ import annotations

from typing import Any


def _core() -> Any:
    from .. import _core as module

    return module


def library() -> Any:
    return _core()._lib()


def check(result: int, error: Any) -> None:
    _core()._check(result, error)


def capabilities() -> dict[str, Any]:
    return _core().capabilities()


def symbol(name: str) -> Any:
    return getattr(_core(), name)
