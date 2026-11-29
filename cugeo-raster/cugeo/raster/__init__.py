# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordinary cugeo-raster Python facade and canonical advanced namespaces."""

from . import crs, cuda, diagnostics, enums, errors, geolocation, io, lowlevel, rpc, transform, warp, windows
from ._core import CugeoRasterError, Reducer, UnsupportedError
from ._rpc_grid import RpcGridProposal, plan_rpc_grid
from ._facade import (
    OrthorectificationReceipt,
    OrthorectificationResult,
    OrthorectificationPlan,
    TemporalComposite,
    orthorectify,
    warp_affine,
)
from .io import (
    Band,
    band,
    Affine,
    BoundingBox,
    CRS,
    ColorInterp,
    DType,
    DatasetReader,
    DatasetReadPending,
    DatasetWriteBudget,
    DatasetWriteReceipt,
    DatasetWriter,
    Layout,
    OverviewPolicy,
    MaskFlags,
    Profile,
    RasterWriteProfile,
    Sentinel2Band,
    Sentinel2Product,
    Sentinel2Radiometry,
    Sentinel2SourceOffset,
    Sentinel2SourceOffsetState,
    Sentinel2Conversion,
    open,
)


__all__ = [
    "Band",
    "band",
    "Affine",
    "BoundingBox",
    "CRS",
    "ColorInterp",
    "CugeoRasterError",
    "DType",
    "DatasetReader",
    "DatasetReadPending",
    "DatasetWriteBudget",
    "DatasetWriteReceipt",
    "DatasetWriter",
    "Layout",
    "OrthorectificationPlan",
    "OrthorectificationReceipt",
    "OrthorectificationResult",
    "OverviewPolicy",
    "MaskFlags",
    "Profile",
    "RasterWriteProfile",
    "RpcGridProposal",
    "Reducer",
    "Sentinel2Band",
    "Sentinel2Product",
    "Sentinel2Radiometry",
    "Sentinel2SourceOffset",
    "Sentinel2SourceOffsetState",
    "Sentinel2Conversion",
    "TemporalComposite",
    "UnsupportedError",
    "cuda",
    "diagnostics",
    "errors",
    "geolocation",
    "io",
    "lowlevel",
    "open",
    "orthorectify",
    "plan_rpc_grid",
    "rpc",
    "transform",
    "warp",
    "warp_affine",
    "windows",
]

__version__ = "0.1.0"
