// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Projected table import, ordinary column mapping, source-native geometry
//! facts, Parquet type discovery and decoded geometry family checks.

use super::*;
use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;

pub(super) fn native_geoparquet_family(encoding: &[u8]) -> Option<Family> {
    match encoding {
        b"point" => Some(Family::Point),
        b"linestring" => Some(Family::LineString),
        b"polygon" => Some(Family::Polygon),
        b"multipoint" => Some(Family::MultiPoint),
        b"multilinestring" => Some(Family::MultiLineString),
        b"multipolygon" => Some(Family::MultiPolygon),
        _ => None,
    }
}

/// The canonical geometry type of native source `column`. Its CRS is
/// Unknown, held per value, only when its rows carry their own labels
/// (`geometry_record_labels`: declared EWKB or an observed nonzero record
/// SRID); otherwise SRID 0 is Absent whatever CRS state the source declares,
/// and another SRID is its opaque PostGIS label.
///
/// # Errors
/// A contract error for inconsistent native facts.
pub(super) fn native_geometry_type(
    column: &CugeoGeometryCudfParquetColumnInfo,
    families: std::collections::BTreeSet<Family>,
    axes: std::collections::BTreeSet<cugeo_geometry_plan::Axes>,
) -> Result<ValueType, NativeGroupedRequestError> {
    if column.is_geometry != 1
        || !matches!(
            column.logical_type,
            CUGEO_GEOMETRY_CUDF_TYPE_BINARY | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
        )
        || !(column.source_type == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_BINARY
            || (matches!(
                column.source_type,
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_LIST
                    | crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT
            ) && native_geoparquet_family(&borrowed_bytes(column.geometry_encoding)?)
                .is_some()))
        || cugeo_geometry_plan::functions::postgis_srid(column.geometry_srid)
            != column.geometry_srid
        || column.geometry_record_labels > 1
        || (column.geometry_record_labels == 1
            && column.geometry_crs_state
                != crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL)
        || families.is_empty()
        || axes.is_empty()
    {
        return Err(NativeGroupedRequestError::contract(
            "discover native geometry source",
            "native geometry facts are inconsistent",
        ));
    }
    let mut geometry = cugeo_geometry_plan::GeometryType::planar(families);
    geometry.axes = axes;
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .expect("canonical CRS property")
        .value = if column.geometry_record_labels == 1 {
        PropertyState::Unknown
    } else if column.geometry_srid == 0 {
        PropertyState::Absent
    } else {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: column.geometry_srid.to_string(),
        })))
    };
    Ok(ValueType {
        data: if column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY {
            DataType::Geography(geometry)
        } else {
            DataType::Geometry(geometry)
        },
        nullable: column.nullable == 1,
    })
}

pub(super) fn validate_geometry_source(
    program: &NativeGroupedProgram,
    projection: &GroupedInputProjection,
    geometry: &crate::grouped_request::GroupedGeometryProjection,
    field: &Field,
) -> Result<(), NativeGroupedRequestError> {
    let native = geometry.encoding() == crate::planning::GeometrySourceEncoding::NativeGeometry;
    let metadata =
        crate::data::c_abi::logical_type_metadata(&field.value_type).map_err(|error| {
            NativeGroupedRequestError::contract("bind source geometry", error.to_string())
        })?;
    let logical_type = if native {
        metadata.logical_type
    } else {
        CUGEO_GEOMETRY_CUDF_TYPE_BINARY
    };
    let source = program.field(projection.reads(), geometry.field(), logical_type)?;
    let valid_type = if native {
        matches!(
            field.value_type.data,
            DataType::Geometry(_) | DataType::Geography(_)
        )
    } else {
        field.value_type.data == DataType::Binary
    };
    let digest = metadata.type_digest;
    if !valid_type
        || source.name != field.name.as_bytes()
        || source.nullable != u32::from(field.value_type.nullable)
        || source.type_digest != digest
    {
        return Err(NativeGroupedRequestError::contract(
            "bind source geometry",
            "compiled geometry source binding differs from the exact source field",
        ));
    }
    Ok(())
}

pub(super) fn import_projected_table(
    table_import: TableImport,
    provider_spatial_table_import: ProviderSpatialTableImport,
    context: *mut CugeoGeometryCudfContext,
    table: &CugeoGeometryCudfTableDesc,
    provider: Option<&CugeoGeometryCudfProviderSpatialTableDesc>,
    diagnostic: &mut CugeoGeometryCudfDiagnostic,
) -> Result<*mut CugeoGeometryCudfTable, NativeGroupedRequestError> {
    let mut raw = ptr::null_mut();
    let (operation, status) = if let Some(provider) = provider {
        // SAFETY: every caller descriptor and source buffer is live for the
        // synchronous snapshot import. Geometry and owner references remain
        // live until the call returns and are then independently retained by
        // the imported table when successful.
        let status =
            unsafe { provider_spatial_table_import(context, provider, &mut raw, diagnostic) };
        ("cugeo_geometry_cudf_table_import_provider_spatial", status)
    } else {
        // SAFETY: the base table descriptor and every borrowed scanner buffer
        // remain live for the complete synchronous snapshot import. The
        // imported table independently retains each storage owner.
        let status = unsafe { table_import(context, table, &mut raw, diagnostic) };
        ("cugeo_geometry_cudf_table_import", status)
    };
    check_status(operation, status, diagnostic)?;
    if raw.is_null() {
        return Err(null_success(operation));
    }
    Ok(raw)
}

pub(super) fn borrowed_bytes(
    value: CugeoGeometryCudfBytes,
) -> Result<Vec<u8>, NativeGroupedRequestError> {
    let size = usize::try_from(value.size).map_err(|_| {
        NativeGroupedRequestError::contract("read native metadata", "byte span is not addressable")
    })?;
    if size == 0 {
        return Ok(Vec::new());
    }
    if value.data.is_null() {
        return Err(NativeGroupedRequestError::contract(
            "read native metadata",
            "nonempty byte span has a null pointer",
        ));
    }
    // SAFETY: public accessors return handle-borrowed spans which remain live
    // through this immediate copy, and the validated size is host-addressable.
    Ok(unsafe { std::slice::from_raw_parts(value.data, size) }.to_vec())
}

/// The native logical type and physical layout of one projected ordinary
/// (non-geometry) column: fixed-width values, or Int32 or Int64 offsets plus
/// bytes for text and binary. A type without a native column (an opaque
/// Parquet source type such as a list, struct or unsigned integer) is refused
/// with its column and type named.
pub(super) fn ordinary_column_mapping(
    projection: &GroupedInputProjection,
    field: &Field,
) -> Result<(u32, u32), NativeGroupedRequestError> {
    let layout = match &field.value_type.data {
        DataType::Boolean
        | DataType::Int32
        | DataType::Int64
        | DataType::Float64
        | DataType::Date
        | DataType::Decimal { .. }
        | DataType::Timestamp { .. }
        | DataType::Duration { .. } => CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        DataType::Text { .. } => CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
        DataType::Binary => CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL,
        other => {
            return Err(NativeGroupedRequestError::capability_gap(
                "map projected Parquet field",
                format!(
                    "column {}.{} is {}, which has no native column representation",
                    projection.relation().as_str(),
                    field.name,
                    data_type_label(other),
                ),
            ))
        }
    };
    let metadata =
        crate::data::c_abi::logical_type_metadata(&field.value_type).map_err(|error| {
            NativeGroupedRequestError::contract("map projected Parquet field", error.to_string())
        })?;
    Ok((metadata.logical_type, layout))
}

/// Refuses `projection` when a column it imports (every field except a
/// geometry decoded without its WKB) has no native column representation,
/// with [`ordinary_column_mapping`]'s capability gap. Callers run it before
/// any native scan call, so every such column is refused in Rust, whatever
/// the scan would do with its source type.
pub(super) fn require_ordinary_columns(
    projection: &GroupedInputProjection,
) -> Result<(), NativeGroupedRequestError> {
    for field in projection.fields() {
        let decoded_only = projection
            .geometries()
            .iter()
            .any(|geometry| geometry.field() == field.id && !geometry.keeps_wkb());
        if !decoded_only {
            ordinary_column_mapping(projection, field)?;
        }
    }
    Ok(())
}

fn data_type_label(value: &DataType) -> String {
    let DataType::Opaque {
        namespace, name, ..
    } = value
    else {
        return format!("of type {value:?}");
    };
    let source = name
        .strip_prefix("source-type-")
        .and_then(|code| code.parse::<u32>().ok())
        .and_then(|code| {
            Some(match code {
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_INT8 => "a Parquet INT8",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_INT16 => "a Parquet INT16",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_UINT8 => "a Parquet UINT8",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_UINT16 => "a Parquet UINT16",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_UINT32 => "a Parquet UINT32",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_UINT64 => "a Parquet UINT64",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32 => "a Parquet FLOAT32",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DATE32 => "a Parquet DATE32",
                CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP => {
                    "a UTC-adjusted Parquet TIMESTAMP (timestamp with time zone)"
                }
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_INT96 => {
                    "a Parquet INT96 timestamp, whose writers differ on whether it is a UTC instant or a local time"
                }
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL => {
                    "a Parquet DECIMAL beyond precision 38 or a BYTE_ARRAY DECIMAL in an encoding other than PLAIN"
                }
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_LIST => "a Parquet LIST",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT => "a Parquet STRUCT",
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_OTHER => "an unrecognized Parquet type",
                _ => return None,
            })
        });
    match source {
        Some(source) if namespace == "parquet" => source.to_owned(),
        _ => format!("{namespace}:{name}"),
    }
}

pub(super) fn opaque_source_type(source_type: u32, nullable: bool) -> ValueType {
    ValueType {
        data: DataType::Opaque {
            namespace: "parquet".into(),
            name: format!("source-type-{source_type}"),
            version: 1,
        },
        nullable,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn discovered_value_type(
    source_type: u32,
    logical_type: u32,
    nullable: bool,
    decimal_precision: i32,
    decimal_scale: i32,
    time_unit: u32,
    timestamp_adjusted_to_utc: u32,
    type_digest: CugeoGeometryCudfDigest256,
) -> Option<ValueType> {
    // A decimal outside the canonical range is reported as an opaque column.
    let decimal = source_type == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL
        && logical_type != crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
    if decimal {
        let valid = (1..=38).contains(&decimal_precision)
            && (0..=decimal_precision).contains(&decimal_scale);
        if !valid
            || logical_type != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
            || time_unit != CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
            || timestamp_adjusted_to_utc != CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE
        {
            return None;
        }
        let value = ValueType::decimal(
            u8::try_from(decimal_precision).ok()?,
            u8::try_from(decimal_scale).ok()?,
            nullable,
        );
        return (crate::data::c_abi::value_type_digest(&value).ok()? == type_digest)
            .then_some(value);
    }
    if decimal_precision != 0 || decimal_scale != 0 {
        return None;
    }
    let value = match logical_type {
        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN => Some(ValueType::boolean(nullable)),
        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_INT32 => Some(ValueType::int32(nullable)),
        CUGEO_GEOMETRY_CUDF_TYPE_INT64 => Some(ValueType::int64(nullable)),
        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 => Some(ValueType::float64(nullable)),
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT => Some(ValueType::text(nullable)),
        CUGEO_GEOMETRY_CUDF_TYPE_BINARY => Some(ValueType::binary(nullable)),
        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
            if source_type == CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP
                && timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE =>
        {
            let unit = match time_unit {
                CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND => TimeUnit::Millisecond,
                CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND => TimeUnit::Microsecond,
                _ => return None,
            };
            Some(ValueType::timestamp(unit, nullable))
        }
        CUGEO_GEOMETRY_CUDF_TYPE_DURATION
            if timestamp_adjusted_to_utc
                == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE =>
        {
            let unit = match time_unit {
                CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND => TimeUnit::Millisecond,
                CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND => TimeUnit::Microsecond,
                _ => return None,
            };
            Some(ValueType::duration(unit, nullable))
        }
        CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
            if time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
                && timestamp_adjusted_to_utc
                    == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE =>
        {
            Some(ValueType::numeric(nullable))
        }
        CUGEO_GEOMETRY_CUDF_TYPE_DATE
            if source_type == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DATE32
                && time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
                && timestamp_adjusted_to_utc
                    == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE =>
        {
            Some(ValueType::date(nullable))
        }
        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE => {
            Some(opaque_source_type(source_type, nullable))
        }
        _ => None,
    }?;
    if matches!(value.data, DataType::Opaque { .. }) {
        return (type_digest.bytes != [0; 32]).then_some(value);
    }
    let no_time = !matches!(
        value.data,
        DataType::Timestamp { .. } | DataType::Duration { .. }
    );
    if no_time
        && (time_unit != CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
            || timestamp_adjusted_to_utc != CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE)
    {
        return None;
    }
    (crate::data::c_abi::value_type_digest(&value).ok()? == type_digest).then_some(value)
}

pub(super) fn geometry_srid_mode(value: &ValueType) -> u8 {
    let DataType::Geometry(geometry) = &value.data else {
        return cugeo_geometry_cuda::raw::SRID_UNIFORM;
    };
    if geometry
        .properties
        .iter()
        .any(|property| property.id == "spatial:crs" && property.value == PropertyState::Unknown)
    {
        cugeo_geometry_cuda::raw::SRID_PER_VALUE
    } else {
        cugeo_geometry_cuda::raw::SRID_UNIFORM
    }
}

pub(super) fn geometry_label_mode_matches(
    value: &ValueType,
    identity: &CugeoGeometryCudaGeometryIdentity,
) -> bool {
    match identity.srid_mode {
        cugeo_geometry_cuda::raw::SRID_UNIFORM => true,
        cugeo_geometry_cuda::raw::SRID_PER_VALUE => {
            identity.srid == 0
                && geometry_srid_mode(value) == cugeo_geometry_cuda::raw::SRID_PER_VALUE
        }
        _ => false,
    }
}

pub(super) fn geometry_srid(value: &ValueType) -> Result<i32, NativeGroupedRequestError> {
    let (DataType::Geometry(geometry) | DataType::Geography(geometry)) = &value.data else {
        return Err(NativeGroupedRequestError::contract(
            "decode projected WKB",
            "projected geometry target is not Geometry",
        ));
    };
    let Some(property) = geometry
        .properties
        .iter()
        .find(|property| property.id == "spatial:crs")
    else {
        return Ok(0);
    };
    match &property.value {
        PropertyState::Absent | PropertyState::Unknown | PropertyState::Uniform(None) => Ok(0),
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque { producer, identity })))
            if producer == "postgis:srid" =>
        {
            identity.parse::<i32>().map_err(|_| {
                NativeGroupedRequestError::contract(
                    "decode projected WKB",
                    "PostGIS SRID identity is outside the native i32 domain",
                )
            })
        }
        PropertyState::PerValue(_) => Err(NativeGroupedRequestError::capability_gap(
            "decode projected WKB",
            "encoded WKB with per-value CRS has no projected decode path",
        )),
        _ => Err(NativeGroupedRequestError::contract(
            "decode projected WKB",
            "native WKB decode requires an unknown or PostGIS integer SRID",
        )),
    }
}

/// The SRID a WKB decode of a projected geometry applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodeSrid {
    /// The declared SRID: a record without an EWKB SRID inherits it, and a
    /// record of another SRID fails the decode.
    Declared(i32),
    /// The records label the column (`CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID`), for a target
    /// whose CRS is Unknown, such as PostGIS's one-argument `ST_GeomFromWKB`:
    /// a record has its EWKB SRID, or 0 without one, and the decoded geometry
    /// carries the records' one SRID.
    Records,
}

impl DecodeSrid {
    /// The SRID of the decode request's identity.
    pub(super) fn identity(self) -> i32 {
        match self {
            Self::Declared(srid) => srid,
            Self::Records => 0,
        }
    }
}

/// The SRID policy of a WKB decode of `value`: [`DecodeSrid::Records`] when
/// its CRS is Unknown, the declared [`geometry_srid`] otherwise.
pub(super) fn decode_srid(value: &ValueType) -> Result<DecodeSrid, NativeGroupedRequestError> {
    let unknown = matches!(&value.data, DataType::Geometry(geometry) | DataType::Geography(geometry) if geometry
        .properties
        .iter()
        .any(|property| property.id == "spatial:crs" && property.value == PropertyState::Unknown));
    if unknown {
        return Ok(DecodeSrid::Records);
    }
    geometry_srid(value).map(DecodeSrid::Declared)
}

/// `CUGEO_GEOMETRY_CUDA_ANY` is decode-request only; the
/// decoded handle reports POINT or REGION from the observed families, or WKB
/// when a row is a GeometryCollection.
pub(super) const CUGEO_GEOMETRY_CUDA_ANY: u32 = 3;

/// Family checks of one decoded geometry column against its role and its own
/// declared GeoParquet mask. `present` is the union of the present rows'
/// families (NULL rows have none, so it is 0 for an all-NULL column);
/// `observed` is the geometry's family mask, which reports the layout's
/// default family when no row is present. `Ok(false)` is a generic contract
/// mismatch.
pub(super) fn check_decoded_family(
    relation: &str,
    column: &str,
    role: crate::grouped_request::GroupedInputRole,
    declared: u32,
    present: u32,
    observed: u32,
) -> Result<bool, NativeGroupedRequestError> {
    // The decoded rows must stay within the declared families
    // of the decoded column (only stage-route projections carry them). Only
    // present rows are checked: a NULL row, or the default family of a column
    // without present rows, never violates a declaration.
    if declared != 0 && present & !declared != 0 {
        return Err(NativeGroupedRequestError {
            operation: "cugeo_geometry_cuda_geometry_get_info",
            status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT),
            observed_family_refusal: false,
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected: false,
            detail: data_contract_detail(relation, column, declared, present, None),
        });
    }
    // Every non-Point family but GeometryCollection has the region layout; a
    // column holding a GeometryCollection keeps WKB storage. MultiPoint,
    // MultiLineString and GeometryCollection reach here only when their
    // consumers execute them (decode_only_family_detail refuses them
    // otherwise).
    const REGION_LAYOUT: u32 = CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
        | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT
        | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING
        | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    let regions = observed != 0 && observed & !REGION_LAYOUT == 0;
    Ok(match role {
        crate::grouped_request::GroupedInputRole::Points => {
            observed == CUGEO_GEOMETRY_CUDA_FAMILY_POINT
        }
        crate::grouped_request::GroupedInputRole::Regions => regions,
        // The decode reports the observed families and lays out Point rows,
        // or region rows (a column mixing Points with region families holds
        // its Points as region-layout rows); the consuming stage validates
        // the families it needs.
        crate::grouped_request::GroupedInputRole::Any => {
            let mixed = observed & CUGEO_GEOMETRY_CUDA_FAMILY_POINT != 0
                && observed & !CUGEO_GEOMETRY_CUDA_FAMILY_POINT != 0
                && observed & !(CUGEO_GEOMETRY_CUDA_FAMILY_POINT | REGION_LAYOUT) == 0;
            observed == CUGEO_GEOMETRY_CUDA_FAMILY_POINT
                || regions
                || mixed
                || observed & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION != 0
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_decoded_geometry(
    projection: &GroupedInputProjection,
    geometry: &crate::grouped_request::GroupedGeometryProjection,
    expected_kind: u32,
    expected_rows: u64,
    expected_version: CugeoGeometryCudfIdentity,
    expected_srid: i32,
    present_families: u32,
    info: &CugeoGeometryCudaGeometryInfo,
) -> Result<(), NativeGroupedRequestError> {
    let column = projection
        .fields()
        .iter()
        .find(|field| field.id == geometry.field())
        .map_or("", |field| field.name.as_str());
    let family_supported = expected_rows == 0
        || check_decoded_family(
            projection.relation().as_str(),
            column,
            geometry.role(),
            geometry.declared_family_mask(),
            present_families,
            info.family_mask,
        )?;
    let identity = info.identity;
    let kind_matches = if expected_kind == CUGEO_GEOMETRY_CUDA_ANY {
        (info.kind == CUGEO_GEOMETRY_CUDA_WKB)
            == (info.family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION != 0)
            && matches!(
                info.kind,
                CUGEO_GEOMETRY_CUDA_POINT | CUGEO_GEOMETRY_CUDA_REGION | CUGEO_GEOMETRY_CUDA_WKB
            )
    } else {
        info.kind == expected_kind
    };
    if !kind_matches
        || info.rows != expected_rows
        || (expected_rows != 0
            && info.axes_mask != CUGEO_GEOMETRY_CUDA_AXES_MASK_XY
            && !geometry.preserves_geography_axes())
        || !family_supported
        || identity.hi != expected_version.hi
        || identity.lo != expected_version.lo
        || identity.assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING
        || identity.srid != expected_srid
        || !geometry_label_mode_matches(geometry.value_type(), &identity)
    {
        return Err(NativeGroupedRequestError::contract(
            "cugeo_geometry_cuda_geometry_get_info",
            format!(
                "decoded geometry for {} differs from the projected WKB contract: kind={}/{} family_mask={:#x} role={:?} axes={:#x}/{:#x} rows={}/{} srid={}/{} identity=({:#x},{:#x})/({:#x},{:#x}) assurance={}",
                projection.relation().as_str(),
                info.kind,
                expected_kind,
                info.family_mask,
                geometry.role(),
                info.axes_mask,
                CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
                info.rows,
                expected_rows,
                identity.srid,
                expected_srid,
                identity.hi,
                identity.lo,
                expected_version.hi,
                expected_version.lo,
                identity.assurance,
            ),
        ));
    }
    Ok(())
}

pub(super) fn specialized_geometry_type(
    projection: &crate::grouped_request::GroupedGeometryProjection,
    family_mask: u32,
    axes_mask: u32,
) -> Result<ValueType, NativeGroupedRequestError> {
    let mut axes: std::collections::BTreeSet<_> = [
        (
            CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
            cugeo_geometry_plan::Axes::XY,
        ),
        (
            cugeo_geometry_cuda::raw::AXES_MASK_XYZ,
            cugeo_geometry_plan::Axes::XYZ,
        ),
        (
            cugeo_geometry_cuda::raw::AXES_MASK_XYM,
            cugeo_geometry_plan::Axes::XYM,
        ),
        (
            cugeo_geometry_cuda::raw::AXES_MASK_XYZM,
            cugeo_geometry_plan::Axes::XYZM,
        ),
    ]
    .into_iter()
    .filter_map(|(mask, axes)| (axes_mask & mask != 0).then_some(axes))
    .collect();
    if axes.is_empty()
        || axes_mask & !15 != 0
        || (axes_mask != CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && !projection.preserves_geography_axes())
    {
        return Err(NativeGroupedRequestError::contract(
            "specialize decoded geometry",
            "the imported geometry is not validated XY",
        ));
    }
    if axes.len() > 1 {
        axes = [
            cugeo_geometry_plan::Axes::XY,
            cugeo_geometry_plan::Axes::XYZ,
            cugeo_geometry_plan::Axes::XYM,
            cugeo_geometry_plan::Axes::XYZM,
        ]
        .into();
    }
    // No observed row refutes a native source's declared families. A single
    // declared family also survives the decoder's all-NULL layout default.
    if projection.encoding() == crate::planning::GeometrySourceEncoding::NativeGeometry
        && matches!(&projection.value_type().data,
                    DataType::Geometry(geometry) | DataType::Geography(geometry) if geometry.families.len() == 1 || family_mask == 0)
    {
        let mut value_type = projection.value_type().clone();
        let (DataType::Geometry(geometry) | DataType::Geography(geometry)) = &mut value_type.data
        else {
            unreachable!("the single-family source is Geometry")
        };
        geometry.axes = axes;
        return Ok(value_type);
    }
    let mut families = Vec::new();
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_POINT != 0 {
        families.push(Family::Point);
    }
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING != 0 {
        families.push(Family::LineString);
    }
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON != 0 {
        families.push(Family::Polygon);
    }
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT != 0 {
        families.push(Family::MultiPoint);
    }
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING != 0 {
        families.push(Family::MultiLineString);
    }
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON != 0 {
        families.push(Family::MultiPolygon);
    }
    if family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION != 0 {
        families.push(Family::GeometryCollection);
    }
    if families.is_empty()
        || family_mask
            & !(CUGEO_GEOMETRY_CUDA_FAMILY_POINT
                | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
                | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
                | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT
                | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING
                | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON
                | CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION)
            != 0
    {
        return Err(NativeGroupedRequestError::contract(
            "specialize decoded geometry",
            "decoded family mask cannot be represented by the supported WKB geometry families",
        ));
    }
    let mut value_type = projection.value_type().clone();
    let (DataType::Geometry(geometry) | DataType::Geography(geometry)) = &mut value_type.data
    else {
        return Err(NativeGroupedRequestError::contract(
            "specialize decoded geometry",
            "projection target is not Geometry",
        ));
    };
    geometry.families = families.into_iter().collect();
    geometry.axes = axes;
    Ok(value_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Geography whose CRS its records decide, such as a cast of
    /// one-argument `ST_GeomFromWKB`, decodes its records' SRIDs as a
    /// Geometry does; a declared CRS stays the decode's label.
    #[test]
    fn records_label_unknown_crs_geometry_and_geography() {
        let srid_4326 = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "4326".into(),
        })));
        for geography in [false, true] {
            let value = |crs: PropertyState| {
                let geometry =
                    cugeo_geometry_plan::GeometryType::planar(Family::all()).with_crs(crs);
                ValueType {
                    data: if geography {
                        DataType::Geography(geometry)
                    } else {
                        DataType::Geometry(geometry)
                    },
                    nullable: true,
                }
            };
            assert_eq!(
                decode_srid(&value(PropertyState::Unknown)).unwrap(),
                DecodeSrid::Records
            );
            assert_eq!(
                decode_srid(&value(srid_4326.clone())).unwrap(),
                DecodeSrid::Declared(4326)
            );
            assert_eq!(
                decode_srid(&value(PropertyState::Absent)).unwrap(),
                DecodeSrid::Declared(0)
            );
        }
    }

    #[test]
    fn decoded_axes_refine_capability_without_changing_source_facts() {
        for families in [[Family::Point].into(), Family::all()] {
            let mut geometry = cugeo_geometry_plan::GeometryType::planar(families);
            geometry.axes = [
                cugeo_geometry_plan::Axes::XY,
                cugeo_geometry_plan::Axes::XYZ,
            ]
            .into();
            geometry.properties[0].value =
                PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: "4326".into(),
                })));
            let declared = ValueType {
                data: DataType::Geometry(geometry),
                nullable: true,
            };
            let projection = crate::grouped_request::GroupedGeometryProjection::new(
                FieldId(7),
                crate::planning::GeometrySourceEncoding::NativeGeometry,
                declared.clone(),
                crate::grouped_request::GroupedInputRole::Any,
            );
            let mut expected = declared.clone();
            let DataType::Geometry(geometry) = &mut expected.data else {
                unreachable!()
            };
            geometry.families = [Family::Point].into();
            geometry.axes = [cugeo_geometry_plan::Axes::XY].into();
            assert_eq!(
                specialized_geometry_type(
                    &projection,
                    CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
                    CUGEO_GEOMETRY_CUDA_AXES_MASK_XY
                )
                .unwrap(),
                expected
            );
            assert_eq!(projection.value_type(), &declared);
            assert!(specialized_geometry_type(
                &projection,
                CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
                cugeo_geometry_cuda::raw::AXES_MASK_XYZ
            )
            .is_err());
        }
    }

    /// The two Parquet timestamp storages without a native column
    /// representation are named by what they are, not by a shared guess.
    #[test]
    fn unreadable_parquet_timestamps_have_their_own_labels() {
        let label = |source_type| data_type_label(&opaque_source_type(source_type, true).data);
        assert_eq!(
            label(CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP),
            "a UTC-adjusted Parquet TIMESTAMP (timestamp with time zone)"
        );
        assert_eq!(
            label(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_INT96),
            "a Parquet INT96 timestamp, whose writers differ on whether it is a UTC instant or a local time"
        );
    }
}
