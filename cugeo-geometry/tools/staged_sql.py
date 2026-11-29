# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reader of authored staged SQL assets: input parsing only; it imports no reference or database code."""

from __future__ import annotations

import re


def stage_queries(script: str, views: tuple[str, ...], *, prefix: str = "") -> tuple[tuple[str, str], ...]:
    """Extract SELECT bytes from fixed authored temporary-view/table declarations.

    Match each declared view with ``prefix`` prepended, return its unprefixed
    name, and consume the whole script in dependency order. SELECT bytes are
    unchanged. This bounded asset reader accepts no other statements or embedded
    statement terminators; it is not a public SQL script execution interface.
    """
    if not views or len(set(views)) != len(views):
        raise ValueError("missing or duplicate stage declarations")
    declaration = re.compile(
        r"\s*CREATE TEMP (?:VIEW|TABLE) ([a-z_][a-z0-9_]*) AS\n(SELECT\b[^;]*)(?:;|\Z)", re.S)
    position, queries = 0, []
    for view in views:
        authored_name = prefix + view
        match = declaration.match(script, position)
        if match is None or match[1] != authored_name:
            raise ValueError(f"{authored_name}: authored stage declaration differs")
        queries.append((view, match[2]))
        position = match.end()
    if script[position:].strip():
        raise ValueError("extra authored stage content")
    return tuple(queries)
