#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility adapter for the repository-internal tools package."""
from __future__ import annotations

import sys

_adapter_name = __name__
_adapter_is_main = _adapter_name == "__main__"

try:
    from tools.cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark import *  # noqa: F401,F403
    from tools.cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark import __dict__ as _implementation_namespace
    from tools.cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark import main as _entry
    import tools.cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark as _implementation
except ModuleNotFoundError:
    from cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark import *  # type: ignore[no-redef]  # noqa: F401,F403
    from cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark import __dict__ as _implementation_namespace
    from cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark import main as _entry
    import cugeo_proj_dev.evidence.validate_usd_point_strategy_benchmark as _implementation

globals().update(_implementation_namespace)

if _adapter_is_main:
    raise SystemExit(_implementation.main())

if not _adapter_is_main:
    sys.modules[_adapter_name] = _implementation
