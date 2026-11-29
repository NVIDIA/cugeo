# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import subprocess
import sys
import unittest

import cugeo.raster


EXPECTED_ROOT_EXPORTS = (
    "Band", "band",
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
    "warp", "warp_affine",
    "windows",
)

EXPECTED_NAMESPACE_EXPORTS = {
    "cugeo.raster.extensions.sentinel2": ("PhysicalModel",),
    "cugeo.raster.io": (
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
        "Band", "band",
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
    ),
    "cugeo.raster.lowlevel": (
        "RpcUncertaintyStatus",
        "RpcUncertaintyCause",
        "RpcUncertaintyResult",
        "CorrectedRPCTransformer",
        "AffineWarp",
        "Composite",
        "CompositeHostSession",
        "CudaBipAllocation",
        "CudaExecution",
        "CudaLayoutCopy",
        "CudaLayoutCopyExecution",
        "CugeoRasterError",
        "NvImageCodecExecution",
        "NvTiffExecution",
        "NvTiffPrepared",
        "Orthorectify",
        "OrthorectifyCancellation",
        "OrthorectifyFileError",
        "OrthorectifyFileExecution",
        "OrthorectifyFilePlan",
        "OrthorectifyGeometry",
        "OrthorectifyHostBuffers",
        "PreparedLayoutCopy",
        "PreparedLayoutCopyPolicy",
        "RasterSource",
        "ReadBackendPolicy",
        "ReadBatch",
        "ReadBatchCompletion",
        "ReadBatchError",
        "ReadBatchMemoryResource",
        "ReadBatchPlan",
        "ReadCancellation",
        "ReadPolicy",
        "ReadRequest",
        "ReadRequestStatus",
        "ReadStatus",
        "ReadWorkerDecision",
        "ReadWorkerSelection",
        "Reducer",
        "Reproject",
        "RpcModel",
        "Terrain",
        "UnsupportedError",
        "Window",
        "copy_layout",
    ),
    "cugeo.raster.diagnostics": (
        "CandidateStatus",
        "CompositePixelStatus",
        "CompositeResult",
        "ComputeReceipt",
        "WarpResult",
        "DatasetReadReceipt",
        "IoBackend",
        "IoStrategy",
        "LayoutCopyReceipt",
        "LayoutCopyResult",
        "OrthorectifyResult",
        "OrthorectificationReceipt",
        "PixelStatus",
        "PreparedLayoutCopyMemory",
        "PreparedLayoutCopyReceipt",
        "PreparedLayoutCopyResult",
        "PreparedLayoutCopyRoute",
        "ReadBatchPlanInfo",
        "ReadBatchReceipt",
        "ReadResult",
        "ReadWorkerDecision",
        "ReadWorkerSelection",
        "SensorEvaluation",
        "SensorResult",
        "capabilities",
    ),
    "cugeo.raster.cuda": (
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
    ),
    "cugeo.raster.io.nvtiff": (
        "configure_default_pool",
        "trim_default_pool",
        "shutdown_default_pool",
        "DeviceReadDestinationSpec",
        "DeviceReadExecution",
        "DeviceReadPlan",
        "DeviceReadPlanInfo",
        "DeviceReadPool",
        "DeviceReadPoolInfo",
        "DeviceReadPoolMember",
        "DeviceReadPoolPolicy",
        "DeviceReadPoolReceipt",
        "DeviceReadPrepareReceipt",
        "DeviceReadPrepared",
        "DeviceReadReceipt",
        "DeviceReadRequest",
        "DeviceReadRequestSpec",
        "DeviceReadResult",
        "DeviceReadStatus",
        "DeviceReadSubmissionError",
        "NvTiffExecution",
        "NvTiffPrepared",
        "plan_device_reads",
    ),
    "cugeo.raster.io.nvimagecodec": (
        "NvImageCodecExecution",
    ),
    "cugeo.raster.io.jpeg2000": (
        "Jpeg2000AffineExecution",
        "Jpeg2000AffinePrepared",
        "Jpeg2000BandMetadata",
        "Jpeg2000BatchReceipt",
        "PendingBatch",
        "Jpeg2000Execution",
        "Jpeg2000Info",
        "Jpeg2000Prepared",
        "Jpeg2000RejectedError",
        "Jpeg2000RejectionReason",
        "Jpeg2000RejectionReceipt",
        "Jpeg2000Source",
    ),
    "cugeo.raster.io.gds": (
        "GdsReadReceipt", "GdsReadResult", "read_tile_into",
    ),
    "cugeo.raster.io.nvcomp": (
        "DeflateTiffIntegrityError", "DeflateTiffReader", "DeflateTiffPending",
        "DeflateTiffReceipt", "DeflateTiffRequest", "DeflateTiffResult",
        "DeflateTiffStatus",
    ),
}

REMOVED_ROOT_EXPORTS = {
    "AffineWarp",
    "BandInfo",
    "CandidateStatus",
    "Composite",
    "CompositeCudaExecution",
    "CompositeCudaOutputs",
    "CompositeCudaPrepared",
    "CompositeCudaSession",
    "CompositeHostSession",
    "CompositePixelStatus",
    "CompositeResult",
    "ComputeReceipt",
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
    "DatasetInfo",
    "Georeference",
    "ImageInfo",
    "IoBackend",
    "IoStrategy",
    "LayoutCopyReceipt",
    "LayoutCopyResult",
    "MetadataStatus",
    "MetadataValue",
    "Jpeg2000Info",
    "Jpeg2000Source",
    "NvImageCodecExecution",
    "NvTiffExecution",
    "NvTiffPrepared",
    "Orthorectify",
    "OrthorectifyCancellation",
    "OrthorectifyFileError",
    "OrthorectifyFileExecution",
    "OrthorectifyFilePlan",
    "OrthorectifyGeometry",
    "OrthorectifyHostBuffers",
    "OrthorectifyResult",
    "PixelStatus",
    "PreparedLayoutCopy",
    "PreparedLayoutCopyMemory",
    "PreparedLayoutCopyPolicy",
    "PreparedLayoutCopyReceipt",
    "PreparedLayoutCopyResult",
    "PreparedLayoutCopyRoute",
    "RasterSource",
    "ReadBackendPolicy",
    "ReadBatch",
    "ReadBatchCompletion",
    "ReadBatchError",
    "ReadBatchMemoryResource",
    "ReadBatchPlan",
    "ReadBatchPlanInfo",
    "ReadBatchReceipt",
    "ReadCancellation",
    "ReadPolicy",
    "ReadRequest",
    "ReadRequestStatus",
    "ReadResult",
    "ReadStatus",
    "ReadWorkerDecision",
    "ReadWorkerSelection",
    "Reproject",
    "RpcModel",
    "SampleMinimumExecution",
    "SampleMinimumPrepared",
    "SampleMinimumReceipt",
    "SampleMinimumSpec",
    "SensorEvaluation",
    "SensorResult",
    "Terrain",
    "capabilities",
    "copy_layout",
    "prepare_cuda",
    "write_device_tiff",
}


class TestFirstReleaseNamespaceContract(unittest.TestCase):
    def test_literal_root_inventory(self):
        self.assertEqual(tuple(cugeo.raster.__all__), EXPECTED_ROOT_EXPORTS)
        self.assertEqual(set(vars(cugeo.raster)) & REMOVED_ROOT_EXPORTS, set())
        for name in REMOVED_ROOT_EXPORTS:
            with self.subTest(name=name):
                self.assertFalse(hasattr(cugeo.raster, name))

    def test_canonical_namespace_inventories(self):
        for module_name, expected in EXPECTED_NAMESPACE_EXPORTS.items():
            module = importlib.import_module(module_name)
            with self.subTest(module=module_name):
                self.assertEqual(tuple(module.__all__), expected)
                for name in expected:
                    self.assertTrue(hasattr(module, name), name)

    def test_friendly_and_canonical_identity(self):
        from cugeo.raster.io import _values

        for name in ("BoundingBox", "ColorInterp", "Profile"):
            self.assertIs(getattr(cugeo.raster, name), getattr(_values, name))
            self.assertIs(getattr(cugeo.raster.io, name), getattr(_values, name))
        self.assertIs(cugeo.raster.TemporalComposite, cugeo.raster.lowlevel.Composite)
        self.assertIs(cugeo.raster.OrthorectificationPlan, cugeo.raster.lowlevel.Orthorectify)
        self.assertIs(cugeo.raster.lowlevel.copy_layout, cugeo.raster._core.copy_layout)
        self.assertIs(
            cugeo.raster.diagnostics.CompositeResult, cugeo.raster._core.CompositeResult
        )
        self.assertIs(
            cugeo.raster.diagnostics.PreparedLayoutCopyRoute,
            cugeo.raster._core.PreparedLayoutCopyRoute,
        )

    def test_plain_canonical_and_star_imports_are_warning_free(self):
        script = """
import cugeo.raster
import cugeo.proj
assert cugeo.raster.crs.CRS is cugeo.raster.CRS is cugeo.proj.CRS
assert cugeo.raster.enums.Resampling.nearest == 0
assert "crs" not in cugeo.raster.__all__ and "enums" not in cugeo.raster.__all__
import cugeo.raster.cuda
import cugeo.raster.diagnostics
import cugeo.raster.io
import cugeo.raster.io.gds
import cugeo.raster.io.nvimagecodec
import cugeo.raster.io.nvtiff
import cugeo.raster.lowlevel
namespace = {}
exec('from cugeo.raster import *', namespace)
assert set(namespace) >= set(cugeo.raster.__all__)
assert cugeo.raster.lowlevel.RasterSource is not None
assert cugeo.raster.diagnostics.SensorResult is not None
assert not hasattr(cugeo.raster, 'RasterSource')
"""
        completed = subprocess.run(
            [sys.executable, "-W", "error", "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
