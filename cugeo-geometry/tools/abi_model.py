# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model tools/abi_mirrors.py builds from one header parse, and the header sets it mirrors.

`GenerationError` is the generator's one refusal: a header, library or table it cannot mirror
exactly; `abi_mirrors.py` exits 2 on it. `Api` holds one header set's structs, opaque handles,
callbacks, entry points and constants in declaration order; a field's type is a `Prim` (its Rust
primitive), `Pointer`, `Array`, `Record`, `Opaque`, `FnTypedef` or `FnProto`, and offsets, sizes and
alignments are in bytes. The data model is LP64 (`LP64`, `POINTER_SIZE`, `PRIMITIVE_SIZES`).
`FIXED_WIDTH` gives the Rust type of each fixed-width and size typedef, `CARRIER_WIDTHS` the typedefs
an enumeration's carrier may name and `INTEGER_RANGES` the inclusive range of each Rust integer type.
`HeaderSet`, `RustMirror`, `Probe` and `StatusEnum` configure a set; `SETS` holds `CUGEO_GEOMETRY_CUDA`,
`CUGEO_GEOMETRY_CUDF` and `FRAGMENT`. Header and crate paths are relative to the project root; an output is
named by its path in the build directory the generator writes to.
"""
from __future__ import annotations

from dataclasses import dataclass, field


class GenerationError(Exception):
    """A header the generator cannot mirror exactly; the run fails."""


POINTER_SIZE = 8
LP64 = {"int": 4, "long": 8, "long long": 8, "void *": POINTER_SIZE}
PRIMITIVE_SIZES = {
    "c_char": 1, "bool": 1, "u8": 1, "i8": 1, "u16": 2, "i16": 2, "u32": 4, "i32": 4, "f32": 4,
    "u64": 8, "i64": 8, "f64": 8, "usize": POINTER_SIZE, "isize": POINTER_SIZE,
}
FIXED_WIDTH = {
    "int8_t": "i8", "int16_t": "i16", "int32_t": "i32", "int64_t": "i64",
    "uint8_t": "u8", "uint16_t": "u16", "uint32_t": "u32", "uint64_t": "u64",
    "intptr_t": "isize", "uintptr_t": "usize", "size_t": "usize", "ptrdiff_t": "isize",
}
CARRIER_WIDTHS = ("int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t")
INTEGER_RANGES = {
    "u8": (0, 2**8 - 1), "i8": (-2**7, 2**7 - 1), "u16": (0, 2**16 - 1), "i16": (-2**15, 2**15 - 1),
    "u32": (0, 2**32 - 1), "i32": (-2**31, 2**31 - 1), "u64": (0, 2**64 - 1), "i64": (-2**63, 2**63 - 1),
    "usize": (0, 2**64 - 1), "isize": (-2**63, 2**63 - 1),
}


@dataclass(frozen=True)
class Prim:
    name: str


@dataclass(frozen=True)
class Pointer:
    pointee: object
    const: bool


@dataclass(frozen=True)
class Array:
    element: object
    length: int
    length_name: str | None


@dataclass(frozen=True)
class Record:
    c_name: str


@dataclass(frozen=True)
class Opaque:
    c_name: str


@dataclass(frozen=True)
class FnTypedef:
    c_name: str


@dataclass(frozen=True)
class FnProto:
    result: object
    params: tuple
    names: tuple


VOID = Prim("void")


@dataclass
class Field:
    name: str
    ctype: object
    offset: int
    size: int


@dataclass
class Struct:
    c_name: str
    spelling: str
    size: int
    align: int
    fields: list[Field]

    def descriptor(self) -> bool:
        return bool(self.fields) and self.fields[0].name == "struct_size"


@dataclass
class Constant:
    name: str
    value: int
    rust: str
    group: int | None


@dataclass
class Api:
    """Everything one header set declares, in declaration order."""

    structs: list[Struct] = field(default_factory=list)
    opaques: list[str] = field(default_factory=list)
    callbacks: dict[str, FnProto] = field(default_factory=dict)
    functions: dict[str, FnProto] = field(default_factory=dict)
    constants: list[Constant] = field(default_factory=list)
    cuda_typedefs: dict[str, str] = field(default_factory=dict)
    anonymous: dict[str, Struct] = field(default_factory=dict)
    # The carrier typedef of each enumeration, by its Constant.group.
    enumerations: dict[int, str] = field(default_factory=dict)

    def enumerators(self, group: int) -> list[Constant]:
        """The enumerators of enumeration `group`, in declaration order."""
        return [constant for constant in self.constants if constant.group == group]


@dataclass(frozen=True)
class StatusEnum:
    """A Rust enum over the status constants, one variant per status."""

    name: str
    derives: tuple[str, ...]
    attributes: tuple[str, ...]


@dataclass(frozen=True)
class RustMirror:
    """How a header set's declarations are named and typed in its Rust mirror."""

    path: str
    type_prefix: str
    const_prefix: str
    words: dict[str, str]
    type_names: dict[str, str]
    handles: bool
    derives: dict[str, tuple[str, ...]]
    no_debug: frozenset[str]
    aliases: dict[str, tuple[str, ...]]
    param_names: bool
    statuses: str | None = None
    status_table: str | None = None
    status_enum: StatusEnum | None = None


@dataclass(frozen=True)
class Probe:
    """The layout test of a header set: its probe, its Rust test, the crate the test belongs to and the compilers
    it runs."""

    source: str
    test: str
    crate: str
    rust_use: tuple[str, ...]
    prelude: str
    variants: tuple[tuple[str, tuple[str, ...]], ...]
    include_dirs: tuple[str, ...]
    include_env: str | None = None
    struct_init: str | None = None
    rust_names: dict[str, str] | None = None
    constants: dict[str, str] | None = None
    encoded: frozenset[str] = frozenset()


@dataclass(frozen=True)
class HeaderSet:
    name: str
    entry: tuple[str, ...]
    include_dirs: tuple[str, ...]
    owned: tuple[str, ...]
    cuda_handles: str | None
    skip_macros: frozenset[str]
    rust: RustMirror | None
    probe: Probe
    pins: str | None
    pins_prelude: str = ""
    # The C++ header naming each enumeration's declared values, or None.
    enumerations: str | None = None

    @property
    def functions(self) -> frozenset[str]:
        if self.rust is None:
            return frozenset()
        return frozenset(name for names in self.rust.aliases.values() for name in names)


C99 = ("cc", ("-std=c99", "-pedantic-errors"))
C11 = ("cc", ("-std=c11", "-pedantic-errors"))
CXX17 = ("c++", ("-x", "c++", "-std=c++17", "-pedantic-errors"))
CXX20 = ("c++", ("-x", "c++", "-std=c++20", "-pedantic-errors"))

CUGEO_GEOMETRY_CUDA = HeaderSet(
    name="cugeo-geometry-cuda",
    entry=("cugeo/geometry/cuda/api.h", "cugeo/geometry/cuda/cuda_interop.h"),
    include_dirs=("backends/cuda/include",),
    owned=("backends/cuda/include/cugeo/geometry/cuda",),
    cuda_handles="typedef struct CUctx_st *CUcontext;\ntypedef struct CUstream_st *CUstream;\n",
    skip_macros=frozenset({"CUGEO_GEOMETRY_CUDA_API", "CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST"}),
    rust=RustMirror(
        path="cugeo_geometry_cuda_raw.rs",
        type_prefix="cugeo_geometry_cuda_",
        const_prefix="CUGEO_GEOMETRY_CUDA_",
        words={"dwithin": "DWithin"},
        type_names={},
        handles=True,
        derives={"GeometryIdentity": ("PartialEq", "Eq"), "PointRegionPath": ("PartialEq", "Eq")},
        no_debug=frozenset(),
        aliases={
            "ContractDigestFn": ("cugeo_geometry_cuda_contract_digest",),
            "BuildInfoFn": ("cugeo_geometry_cuda_build_info",),
            "CapabilitiesFn": ("cugeo_geometry_cuda_capabilities",),
            "ContextCreate": ("cugeo_geometry_cuda_context_create",),
            "Release": ("cugeo_geometry_cuda_context_release", "cugeo_geometry_cuda_geometry_release", "cugeo_geometry_cuda_index_release",
                        "cugeo_geometry_cuda_result_release", "cugeo_geometry_cuda_job_release", "cugeo_geometry_cuda_pair_cursor_release"),
            "GetMemoryInfo": ("cugeo_geometry_cuda_context_get_memory_info",),
            "Upload": ("cugeo_geometry_cuda_geometry_upload",),
            "GatherGeometryDevice": ("cugeo_geometry_cuda_geometry_gather_device",),
            "GeometryToGeographyDevice": ("cugeo_geometry_cuda_geometry_to_geography_device",),
            "ConstructGeometryDevice": ("cugeo_geometry_cuda_geometry_construct_device",),
            "MakeLineDevice": ("cugeo_geometry_cuda_geometry_make_line_device",),
            "CollectGeometryGroupsDevice": ("cugeo_geometry_cuda_geometry_collect_groups_device",),
            "CollectionExtractDevice": ("cugeo_geometry_cuda_geometry_collection_extract_device",),
            "ImportArrowDevice": ("cugeo_geometry_cuda_geometry_import_arrow_device",),
            "DecodeWkbHost": ("cugeo_geometry_cuda_geometry_decode_wkb_host",),
            "DecodeFilegdbDevice": ("cugeo_geometry_cuda_geometry_decode_filegdb_device",),
            "GetGeometryInfo": ("cugeo_geometry_cuda_geometry_get_info",),
            "Prepare": ("cugeo_geometry_cuda_index_prepare",),
            "Pairs": ("cugeo_geometry_cuda_evaluate_pairs",),
            "GetInfo": ("cugeo_geometry_cuda_result_get_info",),
            "EvaluateSelectedRelateDevice": ("cugeo_geometry_cuda_evaluate_selected_relate_device",),
            "CopyRelations": ("cugeo_geometry_cuda_result_copy_relations_host",),
            "ExportRelateArrowDevice": ("cugeo_geometry_cuda_result_export_relate_arrow_device",),
            "CopyBooleans": ("cugeo_geometry_cuda_result_copy_booleans_host",),
            "CopyCounts": ("cugeo_geometry_cuda_result_copy_counts_host",),
            "PairsSubmit": ("cugeo_geometry_cuda_evaluate_pairs_submit",),
            "JobQuery": ("cugeo_geometry_cuda_job_query",),
            "JobWait": ("cugeo_geometry_cuda_job_wait",),
            "JobCancel": ("cugeo_geometry_cuda_job_cancel",),
            "JobResult": ("cugeo_geometry_cuda_job_get_result",),
            "JobStats": ("cugeo_geometry_cuda_job_get_stats",),
            "CudaIdentity": ("cugeo_geometry_cuda_context_cuda_identity",),
            "BorrowResult": ("cugeo_geometry_cuda_result_borrow_device",),
            "LeaseRelease": ("cugeo_geometry_cuda_device_lease_release",),
            "PointRegion": ("cugeo_geometry_cuda_evaluate_point_region",),
            "IndexGetInfo": ("cugeo_geometry_cuda_index_get_info",),
            "ExecutePrepared": ("cugeo_geometry_cuda_execute_prepared",),
            "EvaluatePairing": ("cugeo_geometry_cuda_evaluate_pairing",),
            "EvaluatePairingDevice": ("cugeo_geometry_cuda_evaluate_pairing_device",),
            "EvaluateRegionPairsDevice": ("cugeo_geometry_cuda_evaluate_region_pairs_device",),
            "EvaluateSelectedRegionPairsDevice": ("cugeo_geometry_cuda_evaluate_selected_region_pairs_device",),
            "CopySelection": ("cugeo_geometry_cuda_result_copy_selection_host",),
            "CopyPairs": ("cugeo_geometry_cuda_result_copy_pairs_host",),
            "CursorCreate": ("cugeo_geometry_cuda_pair_cursor_create",),
            "CursorNext": ("cugeo_geometry_cuda_pair_cursor_next",),
            "CursorCancel": ("cugeo_geometry_cuda_pair_cursor_cancel",),
            "CursorInfo": ("cugeo_geometry_cuda_pair_cursor_get_info",),
            "PreparedSubmit": ("cugeo_geometry_cuda_execute_prepared_submit",),
            "BorrowRowResult": ("cugeo_geometry_cuda_result_borrow_rows_device",),
            "DWithinPairs": ("cugeo_geometry_cuda_evaluate_dwithin_pairs",),
            "DWithinPairsSubmit": ("cugeo_geometry_cuda_evaluate_dwithin_pairs_submit",),
            "ReducePointRegionsSubmit": ("cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit",),
            "CopyPointRegionReductions": ("cugeo_geometry_cuda_result_copy_point_region_reductions_host",),
            "GetDeviceFreeMemory": ("cugeo_geometry_cuda_device_free_memory_get",),
            "GetHostMemory": ("cugeo_geometry_cuda_host_memory_get",),
        },
        param_names=False,
    ),
    probe=Probe(
        source="cugeo_geometry_cuda_layout_probe.c",
        test="cugeo_geometry_cuda_layout.rs",
        crate="backends/cuda/bindings/rust",
        rust_use=("use cugeo_geometry_cuda::raw::*;",),
        prelude='#include "cugeo/geometry/cuda/api.h"\n#include "cugeo/geometry/cuda/cuda_interop.h"\n',
        variants=(C11,),
        include_dirs=("backends/cuda/include",),
        include_env="CUGEO_GEOMETRY_CUDA_TEST_INCLUDE",
        struct_init="CUGEO_GEOMETRY_CUDA_STRUCT_INIT",
    ),
    pins=None,
)

CUGEO_GEOMETRY_CUDF = HeaderSet(
    name="cugeo-geometry-cudf",
    entry=("cugeo/geometry/cudf/api.h",),
    include_dirs=("backends/cudf/include",),
    owned=("backends/cudf/include/cugeo/geometry/cudf/api.h",),
    cuda_handles=None,
    skip_macros=frozenset({"CUGEO_GEOMETRY_CUDF_API", "CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST"}),
    rust=RustMirror(
        path="cugeo_geometry_cudf_api.rs",
        type_prefix="",
        const_prefix="",
        words={"cugeo": "Cugeo", "flatgeobuf": "FlatGeobuf", "geoparquet": "GeoParquet"},
        type_names={"cugeo_geometry_cudf_table_chunk_next_fn": "CugeoGeometryCudfTableChunkNext",
                    "cugeo_geometry_cudf_table_chunk_rewind_fn": "CugeoGeometryCudfTableChunkRewind"},
        handles=False,
        derives={"CugeoGeometryCudfIdentity": ("PartialEq", "Eq"), "CugeoGeometryCudfDigest256": ("PartialEq", "Eq"),
                 "CugeoGeometryCudfResultContractIdentity": ("PartialEq", "Eq"),
                 "CugeoGeometryCudfGeoParquetWriteInfo": ("PartialEq", "Eq"),
                 "CugeoGeometryCudfParquetRowRange": ("PartialEq", "Eq")},
        no_debug=frozenset({"CugeoGeometryCudfDiagnostic", "CugeoGeometryCudfExternalOwnerDesc"}),
        aliases={"CugeoGeometryCudfSpatialContractDigest": ("cugeo_geometry_cudf_spatial_contract_digest",),
                 "CugeoGeometryCudfGetBuildIdentity": ("cugeo_geometry_cudf_get_build_identity",),
                 "CugeoGeometryCudfTableGatherGeometry": ("cugeo_geometry_cudf_table_gather_geometry",),
                 "CugeoGeometryCudfTableValidateGeometryOccurrences": ("cugeo_geometry_cudf_table_validate_geometry_occurrences",),
                 "CugeoGeometryCudfTableGeometrySource": ("cugeo_geometry_cudf_table_geometry_source",),
                 "CugeoGeometryCudfTableExportGeometryArrow": ("cugeo_geometry_cudf_table_export_geometry_arrow",),
                 "CugeoGeometryCudfTableFactorizeGeometry": ("cugeo_geometry_cudf_table_factorize_geometry",)},
        param_names=True,
        statuses="CUGEO_GEOMETRY_CUDF_SUCCESS",
        status_table="CUGEO_GEOMETRY_CUDF_STATUSES",
        status_enum=StatusEnum("CugeoGeometryCudfStatusCode", ("Clone", "Copy", "Debug", "PartialEq", "Eq", "Serialize"),
                               ('#[serde(rename_all = "snake_case")]',)),
    ),
    probe=Probe(
        source="cugeo_geometry_cudf_layout_probe.c",
        test="cugeo_geometry_cudf_layout.rs",
        crate="crates/execution",
        rust_use=("use cugeo_geometry_execution::data::c_abi::*;",),
        prelude=('#ifdef CUGEO_GEOMETRY_CUDF_INCLUDE_CUGEO_GEOMETRY_CUDA_FIRST\n#include "cugeo/geometry/cuda/api.h"\n'
                 '#include "cugeo/geometry/cudf/api.h"\n#else\n#include "cugeo/geometry/cudf/api.h"\n'
                 '#include "cugeo/geometry/cuda/api.h"\n#endif\n'),
        variants=(C99, CXX17, CXX20, ("cc", C99[1] + ("-DCUGEO_GEOMETRY_CUDF_INCLUDE_CUGEO_GEOMETRY_CUDA_FIRST",)),
                  ("c++", CXX20[1] + ("-DCUGEO_GEOMETRY_CUDF_INCLUDE_CUGEO_GEOMETRY_CUDA_FIRST",))),
        include_dirs=("backends/cudf/include", "backends/cuda/include"),
        struct_init="CUGEO_GEOMETRY_CUDF_STRUCT_INIT",
    ),
    pins="cugeo_geometry_cudf_layout_pins.c",
    enumerations="cugeo_geometry_cudf_enumerations.hpp",
)

FRAGMENT = HeaderSet(
    name="fragment",
    entry=("cugeo/geometry/fragment.h", "cugeo/geometry/function.h"),
    include_dirs=("crates/execution-c/include",),
    owned=("crates/execution-c/include/cugeo/geometry",),
    cuda_handles=None,
    skip_macros=frozenset(),
    rust=None,
    probe=Probe(
        source="fragment_layout_probe.c",
        test="fragment_layout.rs",
        crate="crates/execution-c",
        rust_use=("use cugeo_geometry_execution_c::{abi, fragment, function};",),
        prelude="#include <cugeo/geometry/fragment.h>\n#include <cugeo/geometry/function.h>\n",
        variants=(C11, CXX17),
        include_dirs=("crates/execution-c/include",),
        rust_names={
            "CuGeoGeometryFragmentDiagnostic": "abi::Diagnostic",
            "CuGeoGeometryFragmentField": "abi::Field",
            "CuGeoGeometryFragmentInput": "fragment::Input",
            "CuGeoGeometryProjection": "fragment::Projection",
            "CuGeoGeometryFragmentRequest": "fragment::Request",
            "CuGeoGeometryFragmentRecipe": "fragment::Recipe",
            "CuGeoGeometryFunctionRequest": "function::Request",
            "CuGeoGeometryFunctionRecipe": "function::Recipe",
        },
        constants={
            "CUGEO_GEOMETRY_FRAGMENT_SUCCESS": "abi::SUCCESS",
            "CUGEO_GEOMETRY_FRAGMENT_INVALID_ARGUMENT": "abi::INVALID_ARGUMENT",
            "CUGEO_GEOMETRY_FRAGMENT_UNSUPPORTED_MEANING": "abi::UNSUPPORTED_MEANING",
            "CUGEO_GEOMETRY_FRAGMENT_MISSING_CAPABILITY": "abi::MISSING_CAPABILITY",
            "CUGEO_GEOMETRY_FRAGMENT_RESOURCE_LIMIT": "abi::RESOURCE_LIMIT",
            "CUGEO_GEOMETRY_FRAGMENT_INTERNAL": "abi::INTERNAL",
            "CUGEO_GEOMETRY_FRAGMENT_LAYER_NONE": "abi::LAYER_NONE",
            "CUGEO_GEOMETRY_FRAGMENT_LAYER_REQUEST": "abi::LAYER_REQUEST",
            "CUGEO_GEOMETRY_FRAGMENT_LAYER_BINDER": "abi::LAYER_BINDER",
            "CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT": "abi::LAYER_SELECT",
            "CUGEO_GEOMETRY_PROFILE_POSTGIS": "abi::profile_code(cugeo_geometry_execution::fragment::Profile::Postgis)",
            "CUGEO_GEOMETRY_PROFILE_PRESTO": "abi::profile_code(cugeo_geometry_execution::fragment::Profile::Presto)",
        },
        encoded=frozenset({"CUGEO_GEOMETRY_FIELD_", "CUGEO_GEOMETRY_FAMILY_", "CUGEO_GEOMETRY_ASSURANCE_",
                           "CUGEO_GEOMETRY_PREDICATE_", "CUGEO_GEOMETRY_JOIN_",
                           "CUGEO_GEOMETRY_FUNCTION_", "CUGEO_GEOMETRY_RADIUS_"}),
    ),
    pins="fragment_layout_pins.c",
)

SETS = (CUGEO_GEOMETRY_CUDA, CUGEO_GEOMETRY_CUDF, FRAGMENT)
