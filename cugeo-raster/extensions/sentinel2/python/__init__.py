# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional Sentinel-2 processing declarations."""

from ._physical import PhysicalModel

__all__ = ["PhysicalModel"]
PhysicalModel.__module__ = __name__
