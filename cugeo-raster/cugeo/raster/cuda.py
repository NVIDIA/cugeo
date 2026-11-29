# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical namespace for CUDA lifecycle and memory-resource objects.

These exports do not add a stream abstraction, allocate hidden work buffers,
or change the explicit query/wait/close requirements of their implementations.
"""

from ._composite_cuda import (
    CompositeCudaExecution,
    CompositeCudaOutputs,
    CompositeCudaPrepared,
    CompositeCudaSession,
    prepare_cuda,
)
from ._core import (
    CudaExecution,
    CudaOrthorectify,
    CudaOrthorectifyExecution,
    CudaOrthorectifyGeometry,
    CudaReproject,
    CudaReprojectExecution,
    CudaWarp,
)
from ._layout_cuda import (
    CudaBipAllocation,
    CudaBipAllocationInfo,
    CudaLayoutCopy,
    CudaLayoutCopyExecution,
    CudaLayoutCopyReceipt,
    CudaLayoutCopyResult,
)
from ._jpeg2000_pool import Jpeg2000Pool, Jpeg2000PoolInfo
from ._memory_resource import (
    MemoryAdmission,
    MemoryAdmissionInfo,
    MemoryLease,
    MemoryResource,
    MemoryResourceInfo,
    MemoryResourceKind,
    RmmResourceInfo,
)
from ._sample_minimum_cuda import (
    SampleMinimumExecution,
    SampleMinimumPrepared,
    SampleMinimumReceipt,
    SampleMinimumSpec,
)


__all__ = [
    "CompositeCudaExecution",
    "CompositeCudaOutputs",
    "CompositeCudaPrepared",
    "CompositeCudaSession",
    "CudaBipAllocation",
    "CudaBipAllocationInfo",
    "CudaExecution",
    "CudaLayoutCopy",
    "CudaLayoutCopyExecution",
    "CudaLayoutCopyReceipt",
    "CudaLayoutCopyResult",
    "CudaOrthorectify",
    "CudaOrthorectifyExecution",
    "CudaOrthorectifyGeometry",
    "CudaReproject",
    "CudaReprojectExecution",
    "CudaWarp",
    "Jpeg2000Pool",
    "Jpeg2000PoolInfo",
    "MemoryAdmission",
    "MemoryAdmissionInfo",
    "MemoryLease",
    "MemoryResource",
    "MemoryResourceInfo",
    "MemoryResourceKind",
    "RmmResourceInfo",
    "SampleMinimumExecution",
    "SampleMinimumPrepared",
    "SampleMinimumReceipt",
    "SampleMinimumSpec",
    "prepare_cuda",
]
