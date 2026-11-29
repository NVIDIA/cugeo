# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuGeo-owned raster exception and warning categories."""

from ._ffi.errors import (
    CugeoRasterError,
    RasterioError,
    RasterIOError,
    RasterioIOError,
    CRSError,
    RPCError,
    WindowError,
    WindowEvaluationError,
    DatasetIOShapeError,
    UnsupportedOperation,
    WarpOptionsError,
    WarpOperationError,
    UnsupportedError,
    DriverCapabilityError,
    ResourceLimitError,
    NotGeoreferencedWarning,
    NodataShadowWarning,
)

__all__ = [
    "CugeoRasterError",
    "RasterioError",
    "RasterIOError",
    "RasterioIOError",
    "CRSError",
    "RPCError",
    "WindowError",
    "WindowEvaluationError",
    "DatasetIOShapeError",
    "UnsupportedOperation",
    "WarpOptionsError",
    "WarpOperationError",
    "UnsupportedError",
    "DriverCapabilityError",
    "ResourceLimitError",
    "NotGeoreferencedWarning",
    "NodataShadowWarning",
]
