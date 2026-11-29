// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// One execution input per Read that binds `table`, in the table's Read
/// order, each borrowing the table.
pub(super) fn execution_inputs(
    table: &NativeGroupedTable,
) -> impl Iterator<Item = CugeoGeometryCudfExecutionInput> + '_ {
    table
        .read_ids
        .iter()
        .map(|read_id| CugeoGeometryCudfExecutionInput {
            input_id: bytes(&table.input_id),
            read_id: *read_id,
            table: table.raw,
            table_version: table.table_version,
            table_owner: table.table_owner,
            geometry_occurrences: table
                .geometry_occurrences
                .as_ref()
                .map_or(ptr::null(), |map| &map.descriptor),
            ..CugeoGeometryCudfExecutionInput::new()
        })
}

pub(super) fn memory_envelope(domain: u32, bytes: u64) -> CugeoGeometryCudfMemoryEnvelope {
    CugeoGeometryCudfMemoryEnvelope {
        domain,
        bytes,
        ..CugeoGeometryCudfMemoryEnvelope::new()
    }
}

/// The CRS definition PROJ reads for each stored SRID of the pinned
/// spatial_ref_sys capture (`cugeo_geometry_plan::srid_catalog`), in ascending SRID
/// order: "auth_name:auth_srid", or empty when either is NULL. None when the
/// catalog does not load, which leaves ST_Transform not executable.
fn crs_definition_strings() -> Option<&'static [(i32, String)]> {
    static DEFINITIONS: OnceLock<Option<Vec<(i32, String)>>> = OnceLock::new();
    DEFINITIONS
        .get_or_init(|| {
            let catalog = cugeo_geometry_plan::srid_catalog::catalog().ok()?;
            Some(
                catalog
                    .rows()
                    .iter()
                    .map(|row| {
                        let definition = match (&row.auth_name, row.auth_srid) {
                            (Some(name), Some(code)) => format!("{name}:{code}"),
                            _ => String::new(),
                        };
                        (row.srid, definition)
                    })
                    .collect(),
            )
        })
        .as_deref()
}

/// `cugeo_geometry_cudf_context_desc.crs_definitions` records borrowing process-lifetime
/// strings; empty when the catalog does not load.
pub(super) fn crs_definitions() -> Vec<CugeoGeometryCudfCrsDefinition> {
    crs_definition_strings()
        .unwrap_or_default()
        .iter()
        .map(|(srid, definition)| CugeoGeometryCudfCrsDefinition {
            srid: *srid,
            reserved0: 0,
            definition: bytes(definition.as_bytes()),
        })
        .collect()
}

pub(super) fn bytes(value: &[u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: pointer_or_null(value),
        size: value.len() as u64,
    }
}

pub(super) fn pointer_or_null<T>(values: &[T]) -> *const T {
    if values.is_empty() {
        ptr::null()
    } else {
        values.as_ptr()
    }
}

pub(super) fn pointer_or_null_mut<T>(values: &mut [T]) -> *mut T {
    if values.is_empty() {
        ptr::null_mut()
    } else {
        values.as_mut_ptr()
    }
}

pub(super) fn validate_bootstrap_config(
    config: &NativeGroupedRuntimeConfig,
) -> Result<(), NativeGroupedRequestError> {
    let resources = config.resources;
    if resources.input_device_bytes == 0
        || resources.spatial_device_bytes == 0
        || resources.relational_device_bytes == 0
        || resources.export_device_bytes == 0
        || resources.composite_device_bytes == 0
        || resources.pinned_host_bytes == 0
    {
        return Err(NativeGroupedRequestError::contract(
            "validate runtime bootstrap",
            "every context resource envelope must be nonzero",
        ));
    }
    Ok(())
}

/// Read the spatial SDK identity from the loaded image's build identity: the
/// `cuda-provider` and `cuda-profile` records a native build appends.
/// Loaders reach it through `validated_build_identity`, which bounds the
/// record spans first.
pub(super) fn read_spatial_identity(
    build: &CugeoGeometryCudfBuildIdentityInfo,
) -> Result<NativeSpatialIdentity, String> {
    if build.component_count != CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS
        || build.components.is_null()
    {
        return Err(format!(
            "the image reports {} build components; a native image reports {CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS} \
             including its spatial SDK identity",
            build.component_count
        ));
    }
    // SAFETY: the image owns `component_count` static records for its lifetime.
    let components =
        unsafe { std::slice::from_raw_parts(build.components, build.component_count as usize) };
    let record = |kind: u32, name: &[u8]| {
        let component = &components[(kind - 1) as usize];
        // SAFETY: build component spans reference static image storage.
        let text = |bytes: CugeoGeometryCudfBytes| unsafe {
            if bytes.data.is_null() {
                &[][..]
            } else {
                std::slice::from_raw_parts(bytes.data, bytes.size as usize)
            }
        };
        if component.component_kind != kind
            || text(component.name) != name
            || text(component.version).is_empty()
            || component.identity.bytes == [0; 32]
        {
            return Err(format!(
                "build identity record {kind} is not a nonempty {} record",
                String::from_utf8_lossy(name)
            ));
        }
        Ok((text(component.version).to_vec(), component.identity))
    };
    let (provider, component_digest) =
        record(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER, b"cuda-provider")?;
    let (profile, qualification_digest) =
        record(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE, b"cuda-profile")?;
    Ok(NativeSpatialIdentity {
        provider,
        profile,
        qualification_digest,
        component_digest,
    })
}

/// Rewrites every "invalid WKB row N" of a decoder diagnostic to name the
/// dataset row `dataset_row(N)`, so a chunked or filtered read reports the
/// same row as a complete read. Rows that cannot be mapped stay unchanged.
pub(super) fn dataset_row_diagnostic(
    detail: &str,
    dataset_row: impl Fn(u64) -> Option<u64>,
) -> String {
    const MARKER: &str = "invalid WKB row ";
    let mut output = String::with_capacity(detail.len() + 8);
    let mut rest = detail;
    while let Some(found) = rest.find(MARKER) {
        let (before, after) = rest.split_at(found + MARKER.len());
        output.push_str(before);
        let digits = after.len() - after.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        match after[..digits].parse::<u64>().ok().and_then(&dataset_row) {
            Some(row) => output.push_str(&row.to_string()),
            None => output.push_str(&after[..digits]),
        }
        rest = &after[digits..];
    }
    output.push_str(rest);
    output
}

/// WKB family names by `CUGEO_GEOMETRY_CUDA_FAMILY_*` bit (bit `i` is WKB type `i + 1`).
const WKB_FAMILY_NAMES: [&str; 7] = [
    "Point",
    "LineString",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
    "GeometryCollection",
];

/// `0x4 (Polygon)`, `0x5 (Point|Polygon)`: a family mask and its names.
fn family_set(mask: u32) -> String {
    format!("{mask:#x} ({})", family_names(mask))
}

/// Observed rows outside a column's declared GeoParquet families
/// (native status `CUGEO_GEOMETRY_CUDF_DATA_CONTRACT`).
pub(super) fn data_contract_detail(
    relation: &str,
    column: &str,
    declared: u32,
    observed: u32,
    row: Option<u64>,
) -> String {
    let row = row.map_or_else(|| "unknown".to_owned(), |row| row.to_string());
    format!(
        "DataContract{{column: {relation}.{column}, declared: {}, observed: {}, row: {row}}}",
        family_set(declared),
        family_set(observed)
    )
}

/// Operations that consume validity or evaluate rows over every family
/// (MultiPoint and MultiLineString included). ST_Distance and ST_DWithin
/// measure pairs of any family (stage contract "Distance and DWithin of any
/// family"); a stage that indexes the column still refuses those rows itself.
const EVERY_FAMILY_CONSUMERS: &[&str] = &[
    "core:is_null",
    "core:count_valid",
    "spatial:publish",
    "spatial:collect",
    "spatial:to_geography",
    "spatial:distance",
    "spatial:dwithin",
    "spatial:area",
    "spatial:length",
    "spatial:perimeter",
    "spatial:collection_extract",
    "spatial:unary_union",
    "spatial:centroid",
    "spatial:envelope",
    "spatial:convex_hull",
    "spatial:boundary",
    "spatial:buffer",
    "spatial:npoints",
    "spatial:geometry_type",
    "spatial:st_geometry_type",
    "spatial:as_text",
    "spatial:as_ewkt",
    "spatial:xmin",
    "spatial:ymin",
    "spatial:xmax",
    "spatial:ymax",
    "spatial:is_empty",
    "spatial:srid",
    "spatial:as_binary",
    "spatial:as_ewkb",
    // A geometry ORDER BY key (CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY).
    "spatial:order_key",
];

/// The first decode-only family (MultiPoint, MultiLineString,
/// GeometryCollection) of a successfully decoded column and its diagnostic:
/// only the consumers in [`EVERY_FAMILY_CONSUMERS`] read them, and such a
/// consumer refuses a demanded row it cannot evaluate itself. `None` when
/// every observed family executes, or when `consumer` (the `|`-joined
/// operations reading the column) names only such consumers.
pub(super) fn decode_only_family_detail(
    observed: u32,
    consumer: Option<&str>,
) -> Option<(&'static str, String)> {
    let every_family = consumer.is_some_and(|consumer| {
        consumer
            .split('|')
            .all(|operation| EVERY_FAMILY_CONSUMERS.contains(&operation))
    });
    let decode_only = observed
        & (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT
            | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING
            | CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION);
    (decode_only != 0 && !every_family).then(|| {
        let family = WKB_FAMILY_NAMES[decode_only.trailing_zeros() as usize];
        (
            family,
            format!(
                "decode-only family: unsupported geometry family {family} (family mask {observed:#x})"
            ),
        )
    })
}

/// The refusal of GeometryType over a column decoded as planar XY whose
/// records include XYM ones (`observed_axes`: the decode report's union of
/// the records' dimensions): GeometryType names an XYM geometry with an "M"
/// suffix, which the projected rows do not carry. Every other consumer
/// reads XY only (ST_GeometryType has no such suffix).
pub(super) fn projected_m_detail(observed_axes: u32, consumer: Option<&str>) -> Option<String> {
    const XYM: u32 = 1 << 2;
    let names_m = consumer.is_some_and(|consumer| {
        consumer
            .split('|')
            .any(|operation| operation == "spatial:geometry_type")
    });
    (observed_axes & XYM != 0 && names_m).then(|| {
        "GeometryType of an XYM record is not computed: the column is decoded as planar XY"
            .to_owned()
    })
}

/// Reports Z/M loss after planar decode when an output preserves axes or
/// ST_Collect needs the original dimensions to validate its inputs.
pub(super) fn projected_axes_detail(observed_axes: u32, keeps_axes: bool) -> Option<String> {
    const XY: u32 = 1 << 0;
    (observed_axes & !XY != 0 && keeps_axes).then(|| {
        "a result geometry, a geometry ORDER BY key, WKB output or an ST_Collect member would \
         keep the Z or M ordinates of its records, but the column is decoded as planar XY"
            .to_owned()
    })
}

/// The observed family and (decoder) row of a family-coded decode failure,
/// from the decode report: the lowest failing row's family when it was not
/// requested (or is a GeometryCollection). `None` for any other failure (a
/// dimensional or EWKB type encoding names no family).
pub(super) fn decode_failure_families(
    report: &CugeoGeometryCudaCudaWkbDecodeReport,
) -> Option<(u32, u64)> {
    let family = report.first_failure_family;
    let coded = report.first_failure_status
        == u32::from(CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED)
        || report.first_failure_status
            == u32::from(CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION);
    (report.row_statuses_final != 0
        && coded
        && report.failed_rows != 0
        && (1..=7).contains(&family))
    .then(|| (1 << (family - 1), report.first_failure_row))
}

/// The family a layout-kind refusal shows when the decoder reports no
/// row's family (FlatGeobuf, Shapefile and CSV text decodes), as a
/// speculation for the replan: a Point decode refused a row of a region
/// family (the column's declared executable region families, else its
/// declared non-Point families, else the executable region families); a
/// region decode refused a Point row (unless the column declares no Point).
/// `None` for any other kind or when nothing remains to try.
pub(super) fn speculated_refused_family(kind: u32, declared: u32) -> Option<u32> {
    const EXECUTABLE_REGIONS: u32 = CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
        | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    let declared = if declared == 0 { u32::MAX } else { declared };
    let family = match kind {
        CUGEO_GEOMETRY_CUDA_POINT => {
            let executable = declared & EXECUTABLE_REGIONS;
            if executable != 0 {
                executable
            } else {
                declared & !CUGEO_GEOMETRY_CUDA_FAMILY_POINT
            }
        }
        CUGEO_GEOMETRY_CUDA_REGION => declared & CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
        _ => 0,
    };
    (family != 0).then_some(family)
}

/// The replan evidence of a layout-kind refusal from a decoder that reports
/// no row's family: [`speculated_refused_family`] for `column` of
/// `projection`'s relation.
pub(super) fn refuted_family(
    projection: &GroupedInputProjection,
    column: &str,
    kind: u32,
    declared: u32,
) -> Option<crate::file_query::RefutedFamily> {
    speculated_refused_family(kind, declared).map(|family| crate::file_query::RefutedFamily {
        axes_mask: 0,
        input: projection.relation().as_str().to_owned(),
        column: column.to_owned(),
        family,
    })
}

/// The lowest (decoder) row of a successful decode whose family the column
/// does not declare, when the report determines it: the lowest Point row when
/// Point is undeclared, the lowest region row when no observed region family
/// is declared, the lower of the two when both apply. `None` when the
/// violation is among region rows of partly declared families (the report
/// does not separate region families).
pub(super) fn undeclared_family_row(
    report: &CugeoGeometryCudaCudaWkbDecodeReport,
    declared: u32,
) -> Option<u64> {
    let observed = report.family_mask;
    let regions = observed & !CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
    let point = (observed & !declared & CUGEO_GEOMETRY_CUDA_FAMILY_POINT != 0)
        .then_some(report.first_point_row);
    let region = (regions != 0 && regions & declared == 0).then_some(report.first_region_row);
    point
        .into_iter()
        .chain(region)
        .filter(|row| *row != u64::MAX)
        .min()
}

/// `Point`, `Polygon|MultiPolygon`: the WKB family names of a mask.
pub(super) fn family_names(mask: u32) -> String {
    WKB_FAMILY_NAMES
        .iter()
        .enumerate()
        .filter(|(bit, _)| mask & (1 << bit) != 0)
        .map(|(_, name)| *name)
        .collect::<Vec<_>>()
        .join("|")
}

/// Names a decode the requested layout cannot execute (native status
/// `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`: a well-formed row of another family, such as a
/// Polygon where the plan requires Point operands): the consuming spatial
/// operator (the decode when no stage program names one),
/// the column, the observed family and the dataset row, then the decode and
/// the decoder's diagnostic.
pub(super) fn decode_not_executable_detail(
    detail: &str,
    relation: &str,
    column: &str,
    consumer: Option<&str>,
    kind: u32,
    family: &str,
    row: Option<u64>,
) -> String {
    let row = row.map_or_else(|| "unknown".to_owned(), |row| row.to_string());
    let layout = match kind {
        CUGEO_GEOMETRY_CUDA_POINT => "Point",
        CUGEO_GEOMETRY_CUDA_REGION => "Region",
        CUGEO_GEOMETRY_CUDA_WKB => "WKB",
        _ => "Any",
    };
    let decode = format!("decode {layout} geometry");
    let op = consumer.unwrap_or(&decode);
    format!(
        "NotExecutable{{op: {op}, column: {relation}.{column}, family: {family}, row: {row}}}: {decode}: {detail}"
    )
}

pub(super) fn check_status(
    operation: &'static str,
    status: i32,
    diagnostic: &CugeoGeometryCudfDiagnostic,
) -> Result<(), NativeGroupedRequestError> {
    if status == CUGEO_GEOMETRY_CUDF_SUCCESS {
        Ok(())
    } else {
        Err(NativeGroupedRequestError::native(
            operation, status, diagnostic,
        ))
    }
}

pub(super) fn operation_status(status: i32, diagnostic: &CugeoGeometryCudfDiagnostic) -> i32 {
    if diagnostic.status == CUGEO_GEOMETRY_CUDF_SUCCESS || diagnostic.status == status {
        status
    } else {
        diagnostic.status
    }
}

pub(super) fn null_success(operation: &'static str) -> NativeGroupedRequestError {
    NativeGroupedRequestError::contract(operation, "native success returned a null handle")
}

pub(super) fn new_diagnostic() -> CugeoGeometryCudfDiagnostic {
    CugeoGeometryCudfDiagnostic {
        status: CUGEO_GEOMETRY_CUDF_SUCCESS,
        message: [0; CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize],
        ..CugeoGeometryCudfDiagnostic::new()
    }
}

pub(super) fn build_identity_info() -> CugeoGeometryCudfBuildIdentityInfo {
    CugeoGeometryCudfBuildIdentityInfo {
        component_count: 0,
        components: ptr::null(),
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfBuildIdentityInfo::new()
    }
}

pub(super) fn context_info() -> CugeoGeometryCudfContextInfo {
    CugeoGeometryCudfContextInfo {
        device_ordinal: -1,
        pinned_host_policy: 0,
        process_id: 0,
        maximum_rows: 0,
        input_device_bytes: 0,
        spatial_device_bytes: 0,
        relational_device_bytes: 0,
        export_device_bytes: 0,
        composite_device_bytes: 0,
        pinned_host_bytes: 0,
        device_memory_limit_bytes: 0,
        cuda_context: 0,
        execution_stream: 0,
        context_identity: CugeoGeometryCudfIdentity::ZERO,
        spatial_qualification_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfContextInfo::new()
    }
}

pub(super) fn table_info() -> CugeoGeometryCudfTableInfo {
    CugeoGeometryCudfTableInfo {
        row_count: 0,
        column_count: 0,
        metadata_count: 0,
        owned_device_bytes: 0,
        table_version: CugeoGeometryCudfIdentity::ZERO,
        table_owner: CugeoGeometryCudfIdentity::ZERO,
        row_domain_version: CugeoGeometryCudfIdentity::ZERO,
        row_domain_owner: CugeoGeometryCudfIdentity::ZERO,
        ..CugeoGeometryCudfTableInfo::new()
    }
}

pub(super) fn flatgeobuf_source_info() -> CugeoGeometryCudfFlatGeobufSourceInfo {
    CugeoGeometryCudfFlatGeobufSourceInfo {
        features_count: 0,
        column_count: 0,
        geometry_type: 0,
        index_node_size: 0,
        srid: 0,
        flags: 0,
        path: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        crs: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        ..CugeoGeometryCudfFlatGeobufSourceInfo::new()
    }
}

/// A local file format native execution does not route through this path
/// (GeoJSON has a native reader but no execution route yet), or a
/// non-Parquet source reaching the Parquet reader: refused, never read as
/// Parquet.
pub(super) fn unrouted_source(
    path: &Path,
    format: crate::source::LocalFileFormat,
) -> NativeGroupedRequestError {
    NativeGroupedRequestError::capability_gap(
        "open local file source",
        format!(
            "{} is a {format} source; native execution does not read it through the Parquet path",
            path.display()
        ),
    )
}

/// The path of a file source; a registered table, which has none, is a
/// contract violation of `operation`.
pub(super) fn source_path<'a>(
    source: &'a crate::source::BoundParquetSource,
    operation: &'static str,
) -> Result<&'a Path, NativeGroupedRequestError> {
    source.path().ok_or_else(|| {
        NativeGroupedRequestError::contract(operation, "a registered table has no file path")
    })
}

pub(super) fn parquet_source_info() -> CugeoGeometryCudfParquetSourceInfo {
    CugeoGeometryCudfParquetSourceInfo {
        row_count: 0,
        column_count: 0,
        metadata_count: 0,
        path: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        geoparquet_metadata: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        ..CugeoGeometryCudfParquetSourceInfo::new()
    }
}

pub(super) fn shapefile_source_info() -> CugeoGeometryCudfShapefileSourceInfo {
    CugeoGeometryCudfShapefileSourceInfo {
        record_count: 0,
        column_count: 0,
        shape_type: 0,
        codepage: 0,
        dbf_version: 0,
        dbf_language_driver: 0,
        path: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        codepage_name: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        ..CugeoGeometryCudfShapefileSourceInfo::new()
    }
}

pub(super) fn parquet_column_info() -> CugeoGeometryCudfParquetColumnInfo {
    CugeoGeometryCudfParquetColumnInfo {
        ordinal: 0,
        source_type: 0,
        logical_type: 0,
        nullable: 0,
        is_geometry: 0,
        geometry_family_mask: 0,
        geometry_axes: 0,
        geometry_srid: 0,
        statistics_family_mask: 0,
        statistics_axes_mask: 0,
        statistics_coverage: 0,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        name: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        geometry_encoding: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        geometry_crs: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        bbox_prunable: 0,
        geometry_edges: 0,
        geometry_crs_state: 0,
        ..CugeoGeometryCudfParquetColumnInfo::new()
    }
}

pub(super) fn table_column_info() -> CugeoGeometryCudfTableColumnInfo {
    CugeoGeometryCudfTableColumnInfo {
        ordinal: 0,
        field_id: 0,
        source_type: 0,
        logical_type: 0,
        nullable: 0,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        name: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        ..CugeoGeometryCudfTableColumnInfo::new()
    }
}

pub(super) fn table_cuda_column_view() -> CugeoGeometryCudfTableCudaColumnView {
    CugeoGeometryCudfTableCudaColumnView {
        ordinal: 0,
        source_type: 0,
        logical_type: 0,
        nullable: 0,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        name: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        row_count: 0,
        values: ptr::null(),
        values_bytes: 0,
        offsets: ptr::null(),
        offsets_bytes: 0,
        chars: ptr::null(),
        chars_bytes: 0,
        validity: CugeoGeometryCudfValidityDesc {
            encoding: 0,
            data: ptr::null(),
            byte_length: 0,
            bit_offset: 0,
            ..CugeoGeometryCudfValidityDesc::new()
        },
        cuda: CugeoGeometryCudfCudaAccess {
            device_ordinal: -1,
            producer_kind: 0,
            cuda_context: 0,
            producer_handle: 0,
            context_identity: CugeoGeometryCudfIdentity::ZERO,
            producer_identity: CugeoGeometryCudfIdentity::ZERO,
            ..CugeoGeometryCudfCudaAccess::new()
        },
        offset_width: 0,
        view_flags: 0,
        ..CugeoGeometryCudfTableCudaColumnView::new()
    }
}

pub(super) fn program_info() -> CugeoGeometryCudfProgramInfo {
    CugeoGeometryCudfProgramInfo {
        contract_digest: [0; 64],
        operation_count: 0,
        reference_count: 0,
        program_identity: CugeoGeometryCudfIdentity::ZERO,
        physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        result_contract_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        bound_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        normalized_record_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfProgramInfo::new()
    }
}

pub(super) fn result_info() -> CugeoGeometryCudfResultInfo {
    CugeoGeometryCudfResultInfo {
        shape: 0,
        residency: 0,
        row_count: 0,
        column_count: 0,
        contract: CugeoGeometryCudfResultContractIdentity {
            algorithm: 0,
            result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        },
        result_version: CugeoGeometryCudfIdentity::ZERO,
        result_owner: CugeoGeometryCudfIdentity::ZERO,
        row_domain_version: CugeoGeometryCudfIdentity::ZERO,
        row_domain_owner: CugeoGeometryCudfIdentity::ZERO,
        retained_device_bytes: 0,
        retained_host_bytes: 0,
        ..CugeoGeometryCudfResultInfo::new()
    }
}

static NEXT_REQUEST_NAMESPACE: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_request_namespace() -> u64 {
    let sequence = NEXT_REQUEST_NAMESPACE.fetch_add(1, Ordering::Relaxed);
    let namespace = (u64::from(std::process::id()) << 32) ^ sequence;
    if namespace == 0 {
        1
    } else {
        namespace
    }
}
