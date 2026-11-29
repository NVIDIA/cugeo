#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --cuda ]]; then
  shift
  exec uv run --no-project python "$repo_dir/tools/cuda_wheel_qualification.py" "$@"
fi
if [[ $# -ne 0 ]]; then
  echo "usage: $0 [--cuda FRESH_EVIDENCE_DIRECTORY]" >&2
  exit 2
fi
if ! python3 -c "import packaging"; then
  echo "test-wheel.sh requires Python with packaging: $(command -v python3)" >&2
  exit 1
fi
wheel_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-wheel.XXXXXX")
sdist_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-sdist.XXXXXX")
install_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-install.XXXXXX")
source_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-source.XXXXXX")
trap 'rm -rf "$wheel_dir" "$sdist_dir" "$install_dir" "$source_dir"' EXIT

cd "$repo_dir"
python3 setup.py sdist --dist-dir "$sdist_dir"
sdist=$(find "$sdist_dir" -maxdepth 1 -name '*.tar.gz' -print -quit)
if [[ -z "$sdist" ]]; then
  echo "source-package build produced no archive" >&2
  exit 1
fi
python3 - "$sdist" <<'PY'
import pathlib
import sys
import tarfile

archive = pathlib.Path(sys.argv[1])
contract = {}
for raw in pathlib.Path("config/production-build.txt").read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if line and not line.startswith("#"):
        key, value = line.split("=", 1)
        contract[key] = value
required = {item for item in contract["package.source"].split(";") if item}
with tarfile.open(archive) as stream:
    members = {}
    for member in stream.getmembers():
        path = pathlib.PurePosixPath(member.name)
        if len(path.parts) > 1:
            members[path.relative_to(path.parts[0]).as_posix()] = member
    notice = stream.extractfile(members["THIRD_PARTY_NOTICES.md"])
    assert notice is not None
    notice_bytes = notice.read()
missing = {
    item
    for item in required
    if item not in members and not any(name.startswith(f"{item}/") for name in members)
}
assert not missing, sorted(missing)
assert notice_bytes == pathlib.Path("THIRD_PARTY_NOTICES.md").read_bytes()
print(f"source-package contents passed: {archive.name} ({len(members)} entries)")
PY
tar -xzf "$sdist" -C "$source_dir"
source_root=$(find "$source_dir" -mindepth 1 -maxdepth 1 -type d -print -quit)
if [[ -z "$source_root" || ! -d "$source_root/examples/product" ]]; then
  echo "source package contains no product demo bundle" >&2
  exit 1
fi
demo_dir="$source_root/examples/product"
python3 -m pip wheel "$sdist" --no-deps --no-build-isolation --wheel-dir "$wheel_dir"
wheel=$(find "$wheel_dir" -maxdepth 1 -name '*.whl' -print -quit)
if [[ -z "$wheel" ]]; then
  echo "wheel build produced no artifact" >&2
  exit 1
fi
case "$wheel" in
  *-any.whl)
    echo "native wheel was tagged as platform-independent" >&2
    exit 1
    ;;
esac

python3 - "$wheel" <<'PY'
import pathlib
import sys
import zipfile

sys.path.insert(0, "tools")
import wheel_requirements

wheel = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
    metadata = archive.read(metadata_name).decode()
    notice_names = [
        name
        for name in names
        if name.endswith(".dist-info/THIRD_PARTY_NOTICES.md")
        or name.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES.md")
    ]
    assert len(notice_names) == 1, notice_names
    notice = archive.read(notice_names[0])
assert notice == pathlib.Path("THIRD_PARTY_NOTICES.md").read_bytes()
assert "cugeo/raster/libcugeo_raster.so" in names, names
contract = dict(
    line.strip().split("=", 1)
    for line in pathlib.Path("config/production-build.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.strip().startswith("#")
)
headers = [header for header in contract["headers"].split(";") if header]
assert "cugeo/raster/raster.h" in headers, headers
assert "cugeo/raster/raster.hpp" in headers, headers
assert "cugeo/raster/detail/core.hpp" in headers, headers
for header in headers:
    assert f"cugeo/raster/include/{header}" in names, (header, names)
assert "cugeo/raster/cuda.py" in names, names
assert "cugeo/raster/io/__init__.py" in names, names
assert "cugeo/raster/io/nvtiff.py" in names, names
assert "cugeo/raster/io/nvimagecodec.py" in names, names
assert "cugeo/raster/io/jpeg2000.py" in names, names
assert "cugeo/raster/io/nvcomp.py" in names, names
assert "cugeo/raster/io/gds.py" in names, names
for module in (
    "_abi", "_chips", "_jpeg2000_partition", "_jpeg2000_prepared", "_metadata",
    "_nvtiff_abi", "_nvtiff_convert", "_presentation", "_reader", "_reader_cuda",
    "_types", "_writer",
):
    assert f"cugeo/raster/io/{module}.py" in names, names
assert "cugeo/raster/_ffi/cuda_driver.py" in names, names
assert "cugeo/raster/_ffi/facade.py" in names, names
assert "cugeo/raster/_ffi/signatures.py" in names, names
assert "cugeo/raster/_operations/io.py" in names, names
assert "cugeo/raster/_operations/read_requests.py" in names, names
assert "cugeo/raster/_operations/codec_handles.py" in names, names
assert "cugeo/raster/_operations/ortho.py" in names, names
assert "cugeo/raster/_operations/ortho_host.py" in names, names
assert "cugeo/raster/_operations/ortho_cuda.py" in names, names
assert "cugeo/raster/_operations/ortho_file.py" in names, names
requirement_problems = wheel_requirements.mismatches(
    metadata,
    {
        "nvimagecodec": (
            "nvidia-nvimgcodec-cu13[nvjpeg2k]==0.9.0.20",
            "nvidia-nvjpeg2k-cu13==0.12.0.58",
            "nvidia-nvtiff-cu13==0.9.0.86",
            "nvidia-libnvcomp-cu13==6.0.0.12",
        ),
        "nvjpeg2k": ("nvidia-nvjpeg2k-cu13==0.12.0.58",),
        "nvtiff": ("nvidia-nvtiff-cu13==0.9.0.86", "nvidia-libnvcomp-cu13==6.0.0.12"),
        "nvcomp": ("nvidia-libnvcomp-cu13==6.0.0.12",),
    },
)
assert not requirement_problems, requirement_problems
forbidden_optional_runtime_prefixes = (
    "libcuda.so",
    "libcudart.so",
    "libcugeo_proj.so",
    "libnvimgcodec.so",
    "libnvjpeg2k.so",
    "libnvtiff.so",
    "libnpp",
    "librmm.so",
    "librapids_logger.so",
    "libopenjp",
    "libgdal.so",
)
for requirement in metadata.splitlines():
    if requirement.startswith("Requires-Dist:"):
        assert "kvikio" not in requirement.lower(), requirement
for name in names:
    basename = pathlib.PurePosixPath(name).name.lower()
    assert not basename.startswith(forbidden_optional_runtime_prefixes), name
    assert not basename.startswith("libcufile.so"), name
    assert ".planning" not in name, name
    assert "benchmarks/data/generated" not in name, name
    assert not name.startswith("experiments/"), name
    assert "libnvimgcodec" not in name, name
    assert "libnvjpeg2k" not in name, name
print(f"wheel contents passed: {wheel.name} ({len(names)} entries)")
PY

CUGEO_PROJ_PREBUILT_LIBRARY="${CUGEO_PROJ_LIBRARY:?set CUGEO_PROJ_LIBRARY to the shared host service}"   python3 -m pip wheel "$repo_dir/../cugeo-proj" --no-deps --no-build-isolation --wheel-dir "$wheel_dir"
proj_wheel=$(find "$wheel_dir" -maxdepth 1 -name 'cugeo_proj-*.whl' -print -quit)
[[ -n "$proj_wheel" ]] || { echo "shared PROJ wheel missing" >&2; exit 1; }
python3 -m pip install --no-deps --target "$install_dir" "$proj_wheel" "$wheel"
export CUGEO_PROJ_LIBRARY="$install_dir/cugeo/proj/libcugeo_proj.so"
export LD_LIBRARY_PATH="$install_dir/cugeo/proj${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
(
cd "$install_dir"
PYTHONPATH="$install_dir" CUGEO_RASTER_LIBRARY="$install_dir/cugeo/raster/libcugeo_raster.so" \
  CUGEO_RASTER_TEST_FIXTURE="$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif" \
  CUGEO_RASTER_TEST_ORACLE="$repo_dir/tests/data/nvtiff_u16_c3_oracle_v1.json" \
  CUGEO_RASTER_INSTALL_ROOT="$install_dir" PYTHONWARNINGS=error python3 - <<'PY'
import numpy as np
import cugeo.raster
import cugeo.proj
assert cugeo.raster.CRS is cugeo.proj.CRS
from cugeo.raster import _core
from cugeo.raster import _layout_cuda
import ctypes as ct
import hashlib
import importlib
import inspect
import json
import os
import pathlib

assert pathlib.Path(cugeo.raster.__file__).is_relative_to(
    pathlib.Path(os.environ["CUGEO_RASTER_INSTALL_ROOT"])
)

report = cugeo.raster.diagnostics.capabilities()
assert report["host_core"] == "rust"
assert "gdal" not in report
assert report["cuda"] is False
assert report["cuda_layout_copy"] is False
assert report["cuda_bip_allocation"] is False
assert report["gds"] is False
expected_root = {
    "Affine", "Band", "band", "BoundingBox", "CRS", "ColorInterp", "CugeoRasterError", "DType",
    "DatasetReader", "DatasetReadPending", "DatasetWriteBudget",
    "DatasetWriteReceipt", "DatasetWriter", "Layout", "MaskFlags",
    "OrthorectificationPlan", "OrthorectificationReceipt",
    "OrthorectificationResult", "OverviewPolicy", "Profile", "RasterWriteProfile",
    "Reducer", "RpcGridProposal", "TemporalComposite", "UnsupportedError",
    "Sentinel2Band", "Sentinel2Product", "Sentinel2Radiometry",
    "Sentinel2SourceOffset", "Sentinel2SourceOffsetState", "Sentinel2Conversion",
    "cuda", "diagnostics", "errors", "io", "lowlevel", "open", "windows",
    "geolocation", "orthorectify", "plan_rpc_grid", "rpc", "transform", "warp", "warp_affine",
}
assert set(cugeo.raster.__all__) == expected_root, (set(cugeo.raster.__all__), expected_root)
from cugeo.raster.windows import Window
from cugeo.raster.enums import Resampling
from cugeo.raster.crs import CRS
assert Window is cugeo.raster.windows.Window is cugeo.raster.lowlevel.Window
assert Resampling is cugeo.raster.enums.Resampling
assert CRS is cugeo.raster.crs.CRS is cugeo.raster.CRS is cugeo.proj.CRS
for namespace in (cugeo.raster, cugeo.raster.io):
    for name in ("Window", "Resampling"):
        assert not hasattr(namespace, name) and name not in namespace.__all__
assert cugeo.raster.TemporalComposite is cugeo.raster.lowlevel.Composite
assert cugeo.raster.OrthorectificationPlan is cugeo.raster.lowlevel.Orthorectify
assert not hasattr(cugeo.raster, "CudaWarp")
nvtiff_namespace = importlib.import_module("cugeo.raster.io.nvtiff")
nvtiff_abi = importlib.import_module("cugeo.raster.io._nvtiff_abi")
nvimagecodec_namespace = importlib.import_module("cugeo.raster.io.nvimagecodec")
jpeg2000_namespace = importlib.import_module("cugeo.raster.io.jpeg2000")
nvcomp_namespace = importlib.import_module("cugeo.raster.io.nvcomp")
gds_namespace = importlib.import_module("cugeo.raster.io.gds")
assert not hasattr(cugeo.raster, "NvTiffPrepared")
assert not hasattr(cugeo.raster, "NvTiffExecution")
assert not hasattr(cugeo.raster, "Jpeg2000Source")
assert {
    "Jpeg2000AffineExecution", "Jpeg2000AffinePrepared",
    "Jpeg2000BandMetadata", "Jpeg2000BatchReceipt", "PendingBatch", "Jpeg2000Execution",
    "Jpeg2000Info", "Jpeg2000Prepared",
    "Jpeg2000RejectedError", "Jpeg2000RejectionReason",
    "Jpeg2000RejectionReceipt", "Jpeg2000Source"
} == set(jpeg2000_namespace.__all__)
assert {
    "DeflateTiffIntegrityError", "DeflateTiffReader", "DeflateTiffPending",
    "DeflateTiffReceipt", "DeflateTiffRequest", "DeflateTiffResult",
    "DeflateTiffStatus",
} == set(nvcomp_namespace.__all__)
assert cugeo.raster.io.jpeg2000 is jpeg2000_namespace
assert cugeo.raster.io.gds is gds_namespace
assert {"GdsReadReceipt", "GdsReadResult", "read_tile_into"} == set(
    gds_namespace.__all__
)
with jpeg2000_namespace.Jpeg2000Source(
    os.environ["CUGEO_RASTER_TEST_FIXTURE"].replace(
        "sentinel2_bgr_10m_1001x1001.tif", "jpeg2000/raw_u8_c1.j2k"
    )
) as jpeg2000_source:
    assert jpeg2000_source.info.shape == (24, 32, 1)
    try:
        jpeg2000_source.prepare_device(
            context=1, stream=3, max_compressed_bytes=1 << 20
        )
    except jpeg2000_namespace.Jpeg2000RejectedError as error:
        assert error.receipt.first_rejection is (
            jpeg2000_namespace.Jpeg2000RejectionReason.BACKEND_UNAVAILABLE
        )
    else:
        raise AssertionError("default wheel unexpectedly enabled direct nvJPEG2000")
device_read_names = {
    "DeviceReadDestinationSpec", "DeviceReadExecution", "DeviceReadPlan",
    "DeviceReadPlanInfo", "DeviceReadPool", "DeviceReadPoolInfo",
    "DeviceReadPoolMember", "DeviceReadPoolPolicy", "DeviceReadPoolReceipt",
    "DeviceReadPrepareReceipt", "DeviceReadPrepared",
    "DeviceReadReceipt", "DeviceReadRequest", "DeviceReadRequestSpec",
    "DeviceReadResult", "DeviceReadStatus", "DeviceReadSubmissionError",
    "plan_device_reads",
}
assert device_read_names <= set(nvtiff_namespace.__all__)
assert not (device_read_names & set(cugeo.raster.__all__))
device_read_sizes = {
    "_BackendPolicyV1": 56,
    "_DestinationSpecV1": 104,
    "_RequestSpecV1": 200,
    "_RequestV1": 168,
    "_ResultV1": 120,
    "_PlanInfoV1": 120,
    "_PrepareOptionsV1": 64,
    "_PrepareReceiptV1": 616,
    "_PoolMemberV1": 64,
    "_PoolOptionsV1": 80,
    "_PoolInfoV1": 200,
    "_PoolReceiptV1": 96,
    "_ReceiptV1": 784,
}
for name, expected in device_read_sizes.items():
    assert ct.sizeof(getattr(nvtiff_abi, name)) == expected
assert cugeo.raster.Reducer is cugeo.raster.lowlevel.Reducer
assert cugeo.raster.lowlevel.copy_layout is _core.copy_layout
assert not hasattr(nvtiff_namespace, "PreparedBatch")
assert not hasattr(nvimagecodec_namespace, "PreparedBatch")
batch_names = {
    "ReadRequest",
    "ReadBackendPolicy",
    "ReadStatus",
    "ReadRequestStatus",
    "ReadBatchCompletion",
    "ReadBatchMemoryResource",
    "IoBackend",
    "IoStrategy",
    "ReadPolicy",
    "ReadBatchPlan",
    "ReadBatchPlanInfo",
    "ReadResult",
    "ReadBatchReceipt",
    "ReadBatch",
    "ReadBatchError",
    "ReadCancellation",
}
assert batch_names <= set(cugeo.raster.io.__all__)
for name in batch_names:
    assert getattr(cugeo.raster.io, name) is not None
assert cugeo.raster.diagnostics.LayoutCopyReceipt is not None
assert cugeo.raster.diagnostics.LayoutCopyResult is not None
assert cugeo.raster.diagnostics.DatasetReadReceipt is cugeo.raster.io.DatasetReadReceipt
assert cugeo.raster.lowlevel.copy_layout is not None
cuda_layout_names = {
    "CudaBipAllocation", "CudaBipAllocationInfo", "CudaLayoutCopy",
    "CudaLayoutCopyExecution", "CudaLayoutCopyReceipt", "CudaLayoutCopyResult",
}
assert cuda_layout_names <= set(cugeo.raster.cuda.__all__)
for name in cuda_layout_names:
    assert getattr(cugeo.raster.cuda, name) is not None
sample_minimum_names = {
    "SampleMinimumExecution", "SampleMinimumPrepared",
    "SampleMinimumReceipt", "SampleMinimumSpec",
}
assert sample_minimum_names <= set(cugeo.raster.cuda.__all__)
for name in sample_minimum_names:
    assert getattr(cugeo.raster.cuda, name) is not None
assert cugeo.raster.diagnostics.capabilities()["sample_minimum_cuda"] is False
assert cugeo.raster.io.ReadPolicy().max_workers == 0
assert cugeo.raster.io.ReadPolicy(max_workers=8).max_workers == 8
assert cugeo.raster.io.IoStrategy.BOUNDED_CHUNK_STAGING == 7
assert isinstance(cugeo.raster.lowlevel.RasterSource.plan_reads, object)
assert isinstance(cugeo.raster.io.ReadBatchPlan.layout, property)
assert isinstance(cugeo.raster.io.ReadBatchPlan.layouts, property)
assert tuple(inspect.signature(cugeo.raster.lowlevel.RasterSource.plan_reads).parameters) == (
    "self", "requests", "out", "out_dtype", "policy", "memory_budget_bytes",
    "backend", "allow_sub_batches", "max_workers",
)
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.plan_reads).parameters["out"].default is None
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.plan_reads).parameters["out_dtype"].default is None
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.plan_reads).parameters["out_dtype"].kind is inspect.Parameter.KEYWORD_ONLY
assert tuple(inspect.signature(cugeo.raster.lowlevel.RasterSource.read_many).parameters) == (
    "self", "requests", "out", "out_dtype", "policy", "memory_budget_bytes",
    "backend", "allow_sub_batches", "max_workers", "cancellation",
)
assert tuple(
    inspect.signature(cugeo.raster.lowlevel.RasterSource.read_many_into).parameters
) == (
    "self", "requests", "outputs", "policy", "memory_budget_bytes",
    "backend", "allow_sub_batches", "max_workers", "cancellation",
)
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.read_many).parameters["out"].default is None
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.read_many).parameters["out_dtype"].default is None
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.read_many).parameters["out_dtype"].kind is inspect.Parameter.KEYWORD_ONLY
assert inspect.signature(cugeo.raster.lowlevel.RasterSource.read_many_into).parameters["outputs"].default is inspect.Parameter.empty
expected_sizes = {
    "_ReadPolicyV1": 64,
    "_ReadRequestSpecV1": 160,
    "_ReadRequestV1": 208,
    "_ReadBatchPlanInfoV1": 368,
    "_ReadResultV1": 112,
    "_ReadBatchReceiptV1": 336,
}
for name, expected in expected_sizes.items():
    assert ct.sizeof(getattr(_core, name)) == expected
assert ct.sizeof(_core._LayoutCopyIoV1) == 192
assert ct.sizeof(_core._LayoutCopyReceiptV1) == 144
assert ct.sizeof(_layout_cuda._CudaOwnerV1) == 64
assert ct.sizeof(_layout_cuda._LayoutCudaOptionsV1) == 96
assert ct.sizeof(_layout_cuda._LayoutCudaIoV1) == 312
assert ct.sizeof(_layout_cuda._LayoutCudaReceiptV1) == 160
assert ct.sizeof(_layout_cuda._CudaBipAllocationOptionsV1) == 96
assert ct.sizeof(_layout_cuda._CudaBipAllocationInfoV1) == 160
assert _core._ReadPolicyV1.max_workers.offset == 16
assert _core._ReadPolicyV1.memory_budget_bytes.offset == 24
assert _core._ReadBatchPlanInfoV1.payload_arena_required_bytes.offset == 56
assert _core._ReadBatchPlanInfoV1.worker_stack_bytes.offset == 112
assert _core._ReadBatchPlanInfoV1.worker_queue_requested_bytes.offset == 120
assert _core._ReadBatchPlanInfoV1.total_retained_host_requested_bytes.offset == 136
assert _core._ReadBatchPlanInfoV1.reserved_memory0.offset == 172
assert _core._ReadBatchPlanInfoV1.has_read_amplification.offset == 320
assert _core._ReadBatchPlanInfoV1.read_amplification.offset == 328
assert _core._ReadBatchReceiptV1.worker_count.offset == 28
assert _core._ReadBatchReceiptV1.storage_read_time_ns.offset == 80
assert _core._ReadBatchReceiptV1.decode_endian_predictor_time_ns.offset == 88
assert _core._ReadBatchReceiptV1.scatter_conversion_time_ns.offset == 96
assert _core._ReadBatchReceiptV1.active_payload_high_water_bytes.offset == 184
assert _core._ReadBatchReceiptV1.execution_memory_resource.offset == 224
assert _core._ReadBatchReceiptV1.physical_storage_range_count.offset == 240
assert _core._ReadBatchReceiptV1.has_read_amplification.offset == 288
assert _core._ReadBatchReceiptV1.read_amplification.offset == 296
library = _core._lib()
_layout_cuda._library()
options = _layout_cuda._LayoutCudaOptionsV1()
options.abi_size = ct.sizeof(type(options))
options.cuda_context = 1
options.width = options.height = 2
options.source_bands = 3
options.dtype = 1
prepared = ct.c_void_p(1)
error = _core._error()
assert library.cugeo_raster_layout_cuda_prepare_v1(
    ct.byref(options), ct.byref(prepared), ct.byref(error)
) == 5
assert not prepared.value
assert len(library.cugeo_raster_dataset_plan_reads_v1.argtypes) == 6
assert len(library.cugeo_raster_dataset_read_many_v1.argtypes) == 9
assert library.cugeo_raster_read_batch_plan_release_v1.restype is None
assert library.cugeo_raster_read_batch_cancellation_release_v1.restype is None
source = np.arange(18, dtype=np.uint16).reshape(2, 3, 3)
warp = cugeo.raster.lowlevel.AffineWarp(
    source.shape,
    source.shape,
    source.dtype,
    cugeo.raster.Affine.identity(),
)
try:
    actual = warp.warp(source)
finally:
    warp.close()
np.testing.assert_array_equal(actual, source)
np.testing.assert_array_equal(
    cugeo.raster.warp_affine(source, cugeo.raster.Affine(1, 0, 0, 0, 1, 0)), source
)
with cugeo.raster.open(os.environ["CUGEO_RASTER_TEST_FIXTURE"]) as dataset:
    image = dataset.metadata.images[0]
    assert image.dtype is cugeo.raster.DType.UINT16
    assert dataset.crs.to_epsg() == 32631
    device_spec = nvtiff_namespace.DeviceReadRequestSpec(
        1,
        cugeo.raster.windows.Window(0, 0, 1, 1),
        nvtiff_namespace.DeviceReadDestinationSpec(
            width=1,
            height=1,
            bands=3,
            dtype="uint16",
            row_stride_bytes=6,
            pixel_stride_bytes=6,
            band_stride_bytes=2,
            extent_bytes=6,
        ),
    )
    try:
        nvtiff_namespace.plan_device_reads(dataset, [device_spec])
    except cugeo.raster.UnsupportedError:
        pass
    else:
        raise AssertionError(
            "default wheel unexpectedly enabled nvtiff device reads"
        )
    oracle = json.loads(pathlib.Path(os.environ["CUGEO_RASTER_TEST_ORACLE"]).read_text())
    assert hashlib.sha256(pathlib.Path(os.environ["CUGEO_RASTER_TEST_FIXTURE"]).read_bytes()).hexdigest() == oracle["fixture_sha256"]
    assert oracle["layout"] == "little-endian uint16 tight BIP"
    roi = next(item for item in oracle["windows"] if item["name"] == "odd_roi")
    window = cugeo.raster.windows.Window(*roi["window"])
    ordinary = np.empty((window.height, window.width, 3), dtype=np.uint16).transpose(2, 0, 1)
    ordinary_result, ordinary_receipt = dataset.read(
        window=window, out=ordinary, return_receipt=True
    )
    assert ordinary_result is ordinary
    assert ordinary.shape == (3, window.height, window.width)
    caller = np.empty((window.height, window.width, 3), dtype=np.uint16).transpose(2, 0, 1)
    assert dataset.read(window=window, out=caller) is caller
    selected = np.empty((window.height, window.width, 2), dtype=np.uint16).transpose(2, 0, 1)
    selected_result, read_receipt = dataset.read(
        indexes=(3, 1), window=window, out=selected, return_receipt=True
    )
    assert selected_result is selected
    assert selected.shape == (2, window.height, window.width)
    assert ordinary_receipt.output_residency == "host"
    assert ordinary_receipt.fallback is False
    assert read_receipt.source_bands == (3, 1)
    assert read_receipt.output_residency == "host"
    assert read_receipt.fallback is False
np.testing.assert_array_equal(ordinary, caller)
assert hashlib.sha256(ordinary.transpose(1, 2, 0).astype("<u2", copy=False).tobytes()).hexdigest() == roi["sha256"]
np.testing.assert_array_equal(selected, ordinary[[2, 0]])
assert cugeo.raster.lowlevel.RasterSource is _core.RasterSource
assert not hasattr(cugeo.raster, "RasterSource")
assert cugeo.raster.diagnostics.capabilities is _core.capabilities
layout_copy = cugeo.raster.lowlevel.copy_layout(source.transpose(2, 0, 1))
np.testing.assert_array_equal(layout_copy.array, source.transpose(2, 0, 1))
assert layout_copy.receipt.path == "host-bip-to-bsq-c3"
assert layout_copy.receipt.conversion_bytes == source.nbytes
assert layout_copy.receipt.copy_bytes == source.nbytes
assert layout_copy.receipt.allocation_count == 1
composite = cugeo.raster.TemporalComposite(
    (1, 2),
    bands=1,
    dtype=np.uint16,
    reducer=cugeo.raster.Reducer.first_valid(fill=0),
)
plan_dispatch = composite.dispatch_plan()
assert plan_dispatch["backend"] == "deferred"
assert plan_dispatch["phase"] == "plan"
assert plan_dispatch["last_source"] is None
assert plan_dispatch["destination"] is None
with composite.host_session() as session:
    session.accumulate(np.array([[3, 4]], dtype=np.uint16), scene_id=1)
    composite_result = session.finalize()
    composite_dispatch = session.receipt_v2()
np.testing.assert_array_equal(composite_result.data, [[3, 4]])
assert composite_dispatch["schema_version"] == 2
assert composite_dispatch["layout_conversion_bytes"] == 0
assert composite_dispatch["last_source"]["layout"] == "single-band-packed"
assert composite_dispatch["destination"]["layout"] == "single-band-packed"
print("installed default wheel identity warp, layout copy, composite receipts, and read_many ABI smoke passed")
PY
PYTHONPATH="$install_dir" CUGEO_RASTER_LIBRARY="$install_dir/cugeo/raster/libcugeo_raster.so" \
  python3 "$demo_dir/tiff_read.py" \
    "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif" \
    --window 10 20 4 3 --scorecard "$install_dir/tiff-scorecard.json" >/dev/null
set +e
PYTHONPATH="$install_dir" CUGEO_RASTER_LIBRARY="$install_dir/cugeo/raster/libcugeo_raster.so" \
  python3 "$demo_dir/sentinel2_jp2_affine.py" \
    "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif" \
    --scorecard "$install_dir/jp2-scorecard.json" >/dev/null
jp2_status=$?
PYTHONPATH="$install_dir" CUGEO_RASTER_LIBRARY="$install_dir/cugeo/raster/libcugeo_raster.so" \
  python3 "$demo_dir/rpc_dem_cupy.py" \
    "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif" \
    "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif" \
    --terrain-vertical-reference wgs84_ellipsoid \
    --shape 2 2 --transform 0 1 0 0 0 1 --crs 32631 \
    --scorecard "$install_dir/rpc-scorecard.json" >/dev/null
rpc_status=$?
set -e
[[ "$jp2_status" -eq 2 ]]
[[ "$rpc_status" -eq 2 ]]
python3 - "$install_dir/tiff-scorecard.json" \
  "$install_dir/jp2-scorecard.json" "$install_dir/rpc-scorecard.json" <<'PY'
import json
import pathlib
import sys

card = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
assert card["schema"] == "cugeo.raster.product-demo-scorecard/v1"
assert card["workflow"] == "tiff-read"
assert card["status"] == "completed"
assert card["execution"]["fallback"] == "none"
assert card["execution"]["destination_residency"] == "host"
assert card["output"]["shape"] == [3, 3, 4]
assert card["identity"]["build"]["revision"] is None
assert card["identity"]["build"]["native_library_sha256"] is not None
assert card["identity"]["build"]["cargo_lock_sha256"] is not None
assert card["identity"]["inputs"][0]["profile"]["format"] == "classic-tiff"
assert card["memory_bytes"]["total_peak_host"] is None
assert card["memory_bytes"]["total_peak_device"] is None
assert card["memory_bytes"]["planned_payload_arena_high_water"] is not None
assert card["timings_ns"]["total"] >= card["timings_ns"]["cold_execution"]
for path, workflow in zip(
    sys.argv[2:], ("sentinel2-jp2-affine", "rpc-dem-cupy"), strict=True
):
    unavailable = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    assert unavailable["workflow"] == workflow
    assert unavailable["status"] == "unavailable"
    assert unavailable["support"] == "unavailable"
    assert unavailable["execution"]["fallback"] == "none"
print("installed-wheel product demos passed")
PY
)

# Run the public Python golden program from the installed location.  Its only
# source-tree input is the explicit immutable fixture path.
cp examples/native.py "$install_dir/cugeo-raster-python-golden.py"
(
cd "$install_dir"
PYTHONPATH="$install_dir" CUGEO_RASTER_LIBRARY="$install_dir/cugeo/raster/libcugeo_raster.so" \
  python3 cugeo-raster-python-golden.py \
  "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"
)

installed_c_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-wheel-c.XXXXXX")
trap 'rm -rf "$wheel_dir" "$sdist_dir" "$install_dir" "$source_dir"; rm -f "$installed_c_binary"' EXIT
cp examples/native.c "$install_dir/cugeo-raster-c-golden.c"
(
cd "$install_dir"
cc -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion \
  -Wsign-conversion -Wshadow -Wstrict-prototypes -Wmissing-prototypes \
  -I"$install_dir/cugeo/raster/include" cugeo-raster-c-golden.c \
  -L"$install_dir/cugeo/raster" -Wl,-rpath,"$install_dir/cugeo/raster" \
  -lcugeo_raster -o "$installed_c_binary"
"$installed_c_binary" \
  "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"
)

cxx_compiler=${CXX:-c++}
"$cxx_compiler" -std=c++20 -pedantic-errors -Wall -Wextra -Werror \
  -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast \
  -I"$install_dir/cugeo/raster/include" tests/cpp/facade.cpp \
  -L"$install_dir/cugeo/raster" -lcugeo_raster \
  -Wl,-rpath,"$install_dir/cugeo/raster" \
  -o "$install_dir/cugeo-raster-cpp-installed"
"$install_dir/cugeo-raster-cpp-installed" \
  "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"

"$cxx_compiler" -std=c++20 -pedantic-errors -Wall -Wextra -Werror \
  -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast \
  -I"$install_dir/cugeo/raster/include" tests/cpp/async_facade.cpp \
  -L"$install_dir/cugeo/raster" -lcugeo_raster \
  -Wl,-rpath,"$install_dir/cugeo/raster" \
  -o "$install_dir/cugeo-raster-cpp-async-installed"
"$install_dir/cugeo-raster-cpp-async-installed"

# Compile the public golden example from an installed-location copy so neither
# quoted-include lookup nor link lookup can resolve a source-tree artifact.
cp examples/native.cpp "$install_dir/cugeo-raster-cpp-golden.cpp"
(
cd "$install_dir"
"$cxx_compiler" -std=c++20 -pedantic-errors -Wall -Wextra -Werror \
  -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast \
  -I"$install_dir/cugeo/raster/include" cugeo-raster-cpp-golden.cpp \
  -L"$install_dir/cugeo/raster" -lcugeo_raster \
  -Wl,-rpath,"$install_dir/cugeo/raster" \
  -o cugeo-raster-cpp-golden
./cugeo-raster-cpp-golden \
  "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"
)

# grep reads saved output, never a pipe: with pipefail, its early exit makes the
# writer's SIGPIPE fail or pass the pipeline by scheduling.
linked=$(ldd "$install_dir/cugeo/raster/libcugeo_raster.so")
if grep -q 'not found' <<<"$linked"; then
  echo "$linked" >&2
  echo "installed libcugeo_raster.so has unresolved dependencies" >&2
  exit 1
fi
if grep -Eqi 'gdal|libcuda|libcudart|nvimgcodec|nvjpeg2k|nvtiff|libnpp|librmm|rapids_logger|openjp' \
    <<<"$linked"; then
  echo "$linked" >&2
  echo "default wheel must not link optional production runtimes" >&2
  exit 1
fi
