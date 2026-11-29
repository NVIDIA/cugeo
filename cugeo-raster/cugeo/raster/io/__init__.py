# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary NumPy and CUDA Array Interface raster I/O.

This module is Rasterio-familiar, but it is intentionally not a drop-in
Rasterio implementation. TIFF host work delegates to the native dataset and
affine owners and returns completed host pixels. Device arrays establish
selected-stream ordering and retain their format-specific execution owners
through completion. Completed receipts and write mutations wait before return.
"""

from __future__ import annotations

from .. import _core
from . import gds, jpeg2000, nvimagecodec, nvtiff
from ._reader import DatasetReader, open
from ._band import Band, band
from ._values import BoundingBox, ColorInterp, Profile
from ._jpeg2000_queue import DatasetReadPending
from ._types import (
    CRS,
    Affine,
    BandInfo,
    ChipBatch,
    DatasetInfo,
    DatasetReadReceipt,
    DatasetWriteBudget,
    DatasetWriteReceipt,
    DType,
    Georeference,
    ImageInfo,
    Layout,
    MetadataCatalog, MetadataDomain, MetadataItem,
    MetadataStatus,
    MetadataValue,
    OverviewPolicy,
    MaskFlags,
    RasterWriteProfile,
)
from ._writer import DatasetWriter
from .gds import GdsReadReceipt, GdsReadResult
from .sentinel2 import (
    Sentinel2Band,
    Sentinel2Product,
    Sentinel2Radiometry,
    Sentinel2SourceOffset,
    Sentinel2SourceOffsetState,
    Sentinel2Conversion,
    Sentinel2Reader,
    Sentinel2AssetDescriptor,
    Sentinel2AssetKind,
    Sentinel2AssetMetadata,
)

ReadRequest = _core.ReadRequest
ReadPolicy = _core.ReadPolicy
ReadBackendPolicy = _core.ReadBackendPolicy
ReadBatch = _core.ReadBatch
ReadBatchCompletion = _core.ReadBatchCompletion
ReadBatchError = _core.ReadBatchError
ReadBatchMemoryResource = _core.ReadBatchMemoryResource
ReadBatchPlan = _core.ReadBatchPlan
ReadBatchPlanInfo = _core.ReadBatchPlanInfo
ReadWorkerDecision = _core.ReadWorkerDecision
ReadWorkerSelection = _core.ReadWorkerSelection
ReadBatchReceipt = _core.ReadBatchReceipt
ReadCancellation = _core.ReadCancellation
ReadResult = _core.ReadResult
ReadRequestStatus = _core.ReadRequestStatus
ReadStatus = _core.ReadStatus
IoBackend = _core.IoBackend
IoStrategy = _core.IoStrategy


__all__ = [
    "Sentinel2Band",
    "Sentinel2Product",
    "Sentinel2Radiometry",
    "Sentinel2SourceOffset",
    "Sentinel2SourceOffsetState",
    "Sentinel2Conversion",
    "Sentinel2Reader",
    "Sentinel2AssetDescriptor",
    "Sentinel2AssetKind",
    "Sentinel2AssetMetadata",
    "Band",
    "band",
    "Affine",
    "BandInfo",
    "BoundingBox",
    "ChipBatch",
    "CRS",
    "ColorInterp",
    "DType",
    "DatasetInfo",
    "DatasetReadReceipt",
    "DatasetReadPending",
    "DatasetReader",
    "DatasetWriteBudget",
    "DatasetWriteReceipt",
    "DatasetWriter",
    "Georeference",
    "GdsReadReceipt",
    "GdsReadResult",
    "gds",
    "ImageInfo",
    "jpeg2000",
    "Layout",
    "MetadataCatalog",
    "MetadataDomain",
    "MetadataItem",
    "MetadataStatus",
    "MetadataValue",
    "OverviewPolicy",
    "MaskFlags",
    "Profile",
    "RasterWriteProfile",
    "nvimagecodec",
    "nvtiff",
    "IoBackend",
    "IoStrategy",
    "ReadBatch",
    "ReadBatchCompletion",
    "ReadBatchError",
    "ReadBatchMemoryResource",
    "ReadBatchPlan",
    "ReadBatchPlanInfo",
    "ReadWorkerDecision",
    "ReadWorkerSelection",
    "ReadBatchReceipt",
    "ReadBackendPolicy",
    "ReadCancellation",
    "ReadPolicy",
    "ReadRequest",
    "ReadRequestStatus",
    "ReadResult",
    "ReadStatus",
    "open",
]
