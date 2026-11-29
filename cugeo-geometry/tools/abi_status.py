# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The status enumerations of a parsed header set, which tools/abi_mirrors.py renders.

`status_group(api, anchor)` is the enumerators of the enumeration that declares `anchor`, in
declaration order, and `statuses` the same as (name, value) pairs; both raise
`abi_model.GenerationError` when the header defines no `anchor`. The Rust mirror renders its status
table and enum from `status_group`; `tools/status_classes.py` validates its tables against
`statuses` of both C ABIs and renders them.
"""
from __future__ import annotations

from abi_model import Api, Constant, GenerationError


def status_group(api: Api, anchor: str) -> list[Constant]:
    """The enumerators of the status enum `anchor` belongs to, in declaration order; GenerationError when
    the header defines no `anchor`."""
    group = next((constant.group for constant in api.constants if constant.name == anchor), None)
    if group is None:
        raise GenerationError(f"{anchor}, the anchor of a status enum, is not a constant of the parsed header")
    return [constant for constant in api.constants if constant.group == group]


def statuses(api: Api, anchor: str) -> list[tuple[str, int]]:
    """The enumerators of the status enum `anchor` belongs to, with their values, in declaration order."""
    return [(constant.name, constant.value) for constant in status_group(api, anchor)]
