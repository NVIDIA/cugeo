# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public enums and records of the ordinary dataset facade."""

from __future__ import annotations

from ..rpc import RPC, _RpcSnapshot
from collections.abc import Mapping

import enum
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cugeo.proj import CRS

from .. import _core
from .._affine import Affine
from .._resampling import Resampling

if TYPE_CHECKING:
    from .jpeg2000 import Jpeg2000BatchReceipt
    from .nvcomp import DeflateTiffReceipt


class DType(str, enum.Enum):
    UNKNOWN = "unknown"
    UINT8 = "uint8"
    UINT16 = "uint16"
    INT16 = "int16"
    INT32 = "int32"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    UNSUPPORTED = "unsupported"


class Layout(str, enum.Enum):
    """Logical array presentation; validated strides remain authoritative."""

    BIP = "bip"
    BIL = "bil"
    BSQ = "bsq"


class MaskFlags(enum.IntEnum):
    all_valid = 1
    per_dataset = 2
    alpha = 4
    nodata = 8


class OverviewPolicy(str, enum.Enum):
    """Source-resolution policy for ordinary decimated reads."""

    AUTO = "auto"
    BASE = "base"


class MetadataStatus(str, enum.Enum):
    ABSENT = "absent"
    PRESENT = "present"
    UNSUPPORTED = "unsupported"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class MetadataValue:
    """Presence and parser-support state for optional numeric or text metadata."""

    status: MetadataStatus
    value: float | str | None = None

    def __post_init__(self) -> None:
        if (self.status is MetadataStatus.PRESENT) != (self.value is not None):
            raise ValueError(
                "present metadata requires a value; other states forbid one"
            )

    @property
    def is_present(self) -> bool:
        return self.status is MetadataStatus.PRESENT


@dataclass(frozen=True, slots=True)
class MetadataItem:
    key: str | None
    value: str
    raw: str


@dataclass(frozen=True, slots=True)
class MetadataDomain:
    """Embedded domain; bidx=0 is dataset scope, positive indexes are bands."""

    bidx: int
    name: str
    kind: str
    origin: str
    status: MetadataStatus
    listed: bool
    items: tuple[MetadataItem, ...]


_ASCII_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(frozen=True, slots=True)
class MetadataCatalog:
    """Detached native facts, excluding PAM and synthetic domain discovery."""

    discovery: MetadataStatus
    domains: tuple[MetadataDomain, ...]
    descriptions: tuple[MetadataValue, ...]
    units: tuple[MetadataValue, ...]

    def domain(self, bidx: int = 0, name: str = "") -> MetadataDomain | None:
        index = operator.index(bidx)
        if not 0 <= index <= len(self.descriptions):
            raise ValueError("metadata band index is out of range")
        for domain in self.domains:
            if domain.bidx == index and domain.name.translate(_ASCII_UPPER) == name.translate(_ASCII_UPPER):
                return domain
        if self.discovery is not MetadataStatus.PRESENT:
            error = _core.UnsupportedError("native embedded metadata discovery is unavailable")
            error.code = 2
            raise error
        return None


@dataclass(frozen=True, slots=True)
class BandInfo:
    index: int
    dtype: DType
    bits_per_sample: int
    tiff_sample_format: int | None
    color_interpretation: str
    tiff_extra_sample: int | None
    nodata: float | None
    scale: float | None
    offset: float | None
    scale_status: MetadataStatus
    offset_status: MetadataStatus
    description: str | None
    unit: str | None
    description_status: MetadataStatus
    unit_status: MetadataStatus

    @property
    def scale_metadata(self) -> MetadataValue:
        return MetadataValue(self.scale_status, self.scale)

    @property
    def offset_metadata(self) -> MetadataValue:
        return MetadataValue(self.offset_status, self.offset)


@dataclass(frozen=True, slots=True)
class ImageInfo:
    index: int
    role: str
    width: int
    height: int
    bands: int
    dtype: DType
    ifd_offset: int | None
    compression: str
    tiff_compression: int | None
    photometric: str | None
    tiff_photometric: int | None
    planar_configuration: str | None
    tiff_planar_configuration: int | None
    orientation: int | None
    predictor: int | None
    tiled: bool | None
    host_read_supported: bool
    block_width: int | None
    block_height: int | None
    rows_per_strip: int | None
    chunk_count: int | None
    sub_ifd_count: int | None
    overview_count: int | None
    band_info: tuple[BandInfo, ...]
    catalog: MetadataCatalog

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.bands, self.height, self.width

    @property
    def indexes(self) -> tuple[int, ...]:
        return tuple(range(1, self.bands + 1))

    @property
    def storage_layout(self) -> Layout | None:
        """Typed physical sample organization reported by native TIFF metadata."""
        if self.planar_configuration == "contiguous":
            return Layout.BIP
        if self.planar_configuration == "separate":
            return Layout.BSQ
        return None


@dataclass(frozen=True, slots=True)
class _CrsFailure:
    kind: type[_core.CugeoRasterError]
    message: str
    code: int | None
    cause: BaseException | None = None

    def raise_error(self):
        failure = self.kind(self.message)
        failure.code = self.code
        failure.context = {"operation": "raster.crs"}
        raise failure from self.cause


def _capture_crs(query):
    from cugeo.proj import errors
    try:
        return query()
    except _core.CugeoRasterError as failure:
        return _CrsFailure(type(failure), str(failure), failure.code,
                           failure.__cause__ if failure.__cause__ is not None else failure)
    except errors.InvalidArgumentError as failure:
        from .._ffi.errors import CRSError
        return _CrsFailure(CRSError, str(failure), 1, failure)
    except (errors.InvalidCrsError, errors.UnsupportedError, errors.MissingResourceError, errors.ProjVersionRequiredError) as failure:
        return _CrsFailure(_core.UnsupportedError, str(failure), 2, failure)
    except errors.ProjError as failure:
        return _CrsFailure(_core.CugeoRasterError, str(failure), 4, failure)


def _metadata_crs(epsg):
    return None if epsg is None else _capture_crs(lambda: CRS.from_epsg(epsg))


def _crs_value(value):
    if isinstance(value, _CrsFailure):
        value.raise_error()
    return value


@dataclass(frozen=True, slots=True)
class Georeference:
    transform: Affine | None
    _crs: CRS | _CrsFailure | None
    pixel_interpretation: str | None
    geotiff_raster_type: int | None
    nodata: float | None
    has_rpc: bool
    _rpcs: _RpcSnapshot | None

    @property
    def rpcs(self) -> RPC | None:
        return None if self._rpcs is None else self._rpcs.value()

    @property
    def crs(self) -> CRS | None:
        return _crs_value(self._crs)


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    path: str
    container: str
    byte_order: str
    file_size_bytes: int
    images: tuple[ImageInfo, ...]
    georeference: Georeference
    driver: str


@dataclass(frozen=True, slots=True)
class DatasetReadReceipt:
    """Observable route, synchronization, transfer, and memory facts for one read.

    ``None`` means an unmeasured fact or one the selected backend does not expose;
    it never means zero. Byte counts reported as integers are exact unless
    ``memory_accounting`` explicitly says that the aggregate is an upper bound.
    ``output_bytes`` counts logical samples. ``caller_output_bytes`` and
    ``allocated_output_bytes`` report the addressed extent of supplied and
    allocated output, respectively. ``operation_allocation_count`` includes
    allocated output when the count is known.
    """

    route: str
    storage: str
    parser: str
    codec: str
    image_index: int
    source_window: tuple[float, float, float, float]
    source_bands: tuple[int, ...]
    output_shape: tuple[int, ...]
    output_layout: str
    output_residency: str
    resampling: str
    fallback: bool
    synchronized: bool
    wait_count: int
    storage_read_bytes: int | None
    decoded_bytes: int | None
    output_bytes: int
    caller_output_bytes: int
    allocated_output_bytes: int
    hidden_copy_bytes: int | None
    host_to_device_bytes: int | None
    device_to_host_bytes: int | None
    device_to_device_bytes: int | None
    transient_host_bytes: int | None
    retained_host_bytes: int | None
    device_scratch_capacity_bytes: int | None
    pinned_scratch_capacity_bytes: int | None
    device_scratch_high_water_bytes: int | None
    pinned_scratch_high_water_bytes: int | None
    foreign_device_capacity_bytes: int | None
    foreign_device_high_water_bytes: int | None
    foreign_pinned_capacity_bytes: int | None
    foreign_pinned_high_water_bytes: int | None
    operation_allocation_count: int | None
    intermediate_device_capacity_bytes: int
    intermediate_device_allocation_count: int
    decoded_pixel_host_round_trip_bytes: int
    device_allocator_calls_may_block_host: bool
    device_allocator_calls_may_synchronize_device: bool
    host_controller_wait_ns: int | None
    total_time_ns: int
    memory_accounting: str
    decoder_partitions_requested: int | str | None
    decoder_partitions_effective: int
    overview_policy: str
    source_resolution_level: int
    source_resolution_shape: tuple[int, int]
    resampling_executed: bool
    requested_window: tuple[float, float, float, float] | None = None
    effective_window: tuple[float, float, float, float] | None = None
    coverage_window: tuple[float, float, float, float] | None = None
    decode_window: tuple[int, int, int, int] | None = None
    destination_to_source: tuple[float, ...] | None = None
    sampling_destination_to_source: tuple[float, ...] | None = None
    executed_sampling: str | None = None


@dataclass(frozen=True, slots=True)
class ChipBatch:
    """CUDA chips retaining their output owner and native decode receipt."""

    data: Any
    windows: tuple[_core.Window, ...]
    receipt: "Jpeg2000BatchReceipt | DeflateTiffReceipt"


@dataclass(frozen=True, slots=True)
class RasterWriteProfile:
    """Immutable creation arguments admitted by the native writer at open."""

    driver: str
    width: int
    height: int
    count: int
    dtype: str | DType
    transform: Affine | None = None
    crs: CRS | None = None
    pixel_interpretation: str | None = None
    nodata: float | None = None
    colorinterp: Sequence[str] | None = None
    extra_samples: Sequence[int | None] | None = None
    scales: Sequence[float | None] | None = None
    offsets: Sequence[float | None] | None = None
    descriptions: Sequence[str | None] | None = None
    units: Sequence[str | None] | None = None
    metadata: Mapping[int, Mapping[str, Mapping[str, str] | str]] | None = None
    rpcs: RPC | Mapping[str, str] | None = None
    compression: str = "auto"
    block_shape: tuple[int, int] | None = None
    rows_per_strip: int | None = None
    bigtiff: str | None = None
    overview_factors: Sequence[int] = ()
    overview_resampling: Resampling | None = None

    def __post_init__(self) -> None:
        from ._writer import _canonical_write_driver
        object.__setattr__(self, "driver", _canonical_write_driver(self.driver))
        if self.transform is not None:
            from .._affine import require_affine
            require_affine(self.transform)
        if self.overview_resampling is not None:
            from .._resampling import normalize
            object.__setattr__(self, "overview_resampling", normalize(self.overview_resampling))
        for name in ("colorinterp", "extra_samples", "scales", "offsets", "descriptions", "units",
                     "block_shape", "overview_factors"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, (str, bytes)):
                    raise TypeError(f"{name} must be a sequence")
                object.__setattr__(self, name, tuple(value))

        if self.rpcs is not None:
            from ..rpc import _snapshot
            object.__setattr__(self, "rpcs", _snapshot(self.rpcs))
        if self.metadata is not None:
            from types import MappingProxyType
            object.__setattr__(self, "metadata", MappingProxyType({
                scope: MappingProxyType({name: value if isinstance(value, str) else MappingProxyType(dict(value))
                                         for name, value in domains.items()})
                for scope, domains in self.metadata.items()
            }))


@dataclass(frozen=True, slots=True)
class DatasetWriteBudget:
    """Native admission and disk facts; reservations are distinct from RSS."""

    resource_capacity_bytes: int
    resource_record_capacity: int
    admission_control_known_bytes: int
    admission_peak_bytes: int
    codec_workspace_reservation_peak_bytes: int
    codec_stack_record_peak_bytes: int
    backend_resource_control_peak_bytes: int
    backend_device_capacity_bytes: int
    backend_device_peak_bytes: int
    borrowed_host_backing_peak_bytes: int
    borrowed_device_backing_peak_bytes: int
    sample_disk_bytes: int
    sample_allocated_bytes: int
    mask_disk_bytes: int
    mask_allocated_bytes: int
    mask_resource_control_peak_bytes: int
    mask_device_capacity_bytes: int
    mask_pinned_capacity_bytes: int
    output_disk_bytes: int | None
    output_allocated_bytes: int | None
    encoded_spool_bytes: int | None
    encoded_spool_allocated_bytes: int | None


@dataclass(frozen=True, slots=True)
class DatasetWriteReceipt:
    path: str
    driver: str
    backend: str
    container: str
    compression: str
    block_layout: str
    logical_bytes: int
    encoded_payload_bytes: int
    metadata_bytes: int
    file_bytes: int
    chunk_count: int
    mask_payload_bytes: int
    mask_chunk_count: int
    mask_device_to_host_bytes: int
    mask_completion_host_waits: int
    mask_resource_host_waits: int
    peak_host_staging_bytes: int
    layout_conversion_bytes: int
    host_to_device_bytes: int
    device_to_host_bytes: int
    device_to_device_bytes: int
    overview_count: int
    overview_resampling: str | None
    reopened: bool
    atomically_published: bool
    codec_setup_ns: int
    codec_encode_ns: int
    codec_finalize_ns: int
    encoded_write_ns: int
    codec_cleanup_ns: int
    staging_parse_ns: int
    container_assembly_ns: int
    file_sync_ns: int
    verification_ns: int
    publication_ns: int
    budget: DatasetWriteBudget


for _public_class in (
    DType,
    Layout,
    OverviewPolicy,
    MaskFlags,
    MetadataStatus,
    MetadataValue,
    CRS,
    BandInfo,
    ImageInfo,
    Georeference,
    DatasetInfo,
    DatasetReadReceipt,
    ChipBatch,
    RasterWriteProfile,
    DatasetWriteBudget,
    DatasetWriteReceipt,
):
    _public_class.__module__ = "cugeo.raster.io"
del _public_class
