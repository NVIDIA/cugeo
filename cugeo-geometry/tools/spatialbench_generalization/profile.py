# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read cugeo-geometry-query JSON-line profile diagnostics for host tools."""

from __future__ import annotations

import json
import math
from typing import NamedTuple


MAX_NESTING = 64


class QueryProfile(NamedTuple):
    e2e_ms: float | None
    other_stages: tuple[dict, ...]
    error: str | None


def nests_too_deep(line: str) -> bool:
    """Whether `line` opens more than MAX_NESTING arrays or objects at once, outside JSON strings."""
    depth = 0
    in_string = False
    escaped = False
    for char in line:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_NESTING:
                return True
        elif char in "]}":
            depth -= 1
    return False


def read_profile(stderr: str) -> QueryProfile:
    """Return the sole finite, nonnegative end-to-end interval and other stages, or a parse error.

    A record nested deeper than MAX_NESTING is malformed on every Python version, not only where
    `json` runs out of recursion."""
    intervals = []
    other_stages = []
    error = None
    for line in stderr.splitlines():
        if "cugeo_geometry_cudf_query_profile" not in line:
            continue
        try:
            event = None if nests_too_deep(line) else json.loads(line)
        except (ValueError, RecursionError):
            error = error or "malformed profile record"
            event = None
        if not isinstance(event, dict):
            error = error or "malformed profile record"
            continue
        if type(event.get("cugeo_geometry_cudf_query_profile")) is not int or event["cugeo_geometry_cudf_query_profile"] != 1:
            error = error or "wrong profile version"
            continue
        stage = event.get("stage")
        if not isinstance(stage, str):
            error = error or "malformed profile stage"
            continue
        if stage != "end_to_end":
            other_stages.append(event)
            continue
        value = event.get("elapsed_ms")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            error = error or "malformed end_to_end elapsed_ms"
            continue
        try:
            elapsed = float(value)
        except OverflowError:
            elapsed = math.inf
        if not math.isfinite(elapsed) or elapsed < 0:
            error = error or "nonfinite end_to_end elapsed_ms"
            continue
        intervals.append(elapsed)
    if len(intervals) > 1:
        error = error or "duplicate end_to_end interval"
    if not intervals:
        error = error or "missing end_to_end interval"
    return QueryProfile(intervals[0] if error is None else None, tuple(other_stages), error)
