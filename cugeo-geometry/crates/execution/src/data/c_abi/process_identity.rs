// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// The `CUGEO_GEOMETRY_CUDF_FAMILY_*` mask of a geometry type's families; 0 for none.
pub(crate) fn family_mask<'f>(families: impl IntoIterator<Item = &'f Family>) -> u32 {
    families.into_iter().fold(0, |mask, family| {
        mask | match family {
            Family::Point => CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            Family::LineString => CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
            Family::Polygon => CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            Family::MultiPoint => CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
            Family::MultiLineString => CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            Family::MultiPolygon => CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
            Family::GeometryCollection => CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
        }
    })
}

pub(crate) fn geometry_facts(value: &ValueType) -> Option<(u32, i32, u64)> {
    let (DataType::Geometry(geometry) | DataType::Geography(geometry)) = &value.data else {
        return None;
    };
    let unknown = geometry
        .properties
        .iter()
        .any(|p| p.id == "spatial:crs" && p.value == PropertyState::Unknown);
    use crate::planning::physical::contract::ResultSrid;
    let srid = match crate::planning::physical::contract::result_geometry_srid(geometry)? {
        ResultSrid::Declared(srid) => srid,
        ResultSrid::FromRows => 0,
    };
    if srid == 0
        && !unknown
        && !geometry
            .properties
            .iter()
            .any(|p| p.id == "spatial:crs" && p.value == PropertyState::Absent)
    {
        return None;
    }
    let mut canonical =
        cugeo_geometry_plan::GeometryType::planar(geometry.families.iter().copied());
    canonical.axes = geometry.axes.clone();
    canonical.may_be_empty = geometry.may_be_empty;
    canonical.properties[0].value = geometry
        .properties
        .iter()
        .find(|p| p.id == "spatial:crs")?
        .value
        .clone();
    if &canonical != geometry {
        return None;
    }
    let axes_mask = geometry.axes.iter().fold(0_u64, |mask, axes| {
        mask | match axes {
            cugeo_geometry_plan::Axes::XY => 1,
            cugeo_geometry_plan::Axes::XYZ => 2,
            cugeo_geometry_plan::Axes::XYM => 4,
            cugeo_geometry_plan::Axes::XYZM => 8,
        }
    });
    if axes_mask == 0 {
        return None;
    }
    let mask = family_mask(&geometry.families);
    (mask != 0).then_some((
        mask,
        srid,
        u64::from(geometry.may_be_empty)
            | (u64::from(unknown) << 1)
            | (axes_mask << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT),
    ))
}

pub(super) fn geometry_record_valid(
    record: &CugeoGeometryCudfSemanticRecord,
    digest: CugeoGeometryCudfDigest256,
) -> bool {
    let mask = record.geometry_family_mask;
    if mask == 0 {
        return record.geometry_srid == 0 && record.geometry_flags == 0;
    }
    if !matches!(
        record.kind,
        CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT | CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT
    ) || !matches!(
        record.arguments[1] as u32,
        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
    ) || mask & !127 != 0
        || record.geometry_srid < 0
        || record.geometry_flags
            > ((u64::from(CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_MASK)
                << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT)
                | 3)
        || record.geometry_flags >> CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT == 0
        || (record.geometry_flags & 2 != 0 && record.geometry_srid != 0)
    {
        return false;
    }
    let mut geometry = cugeo_geometry_plan::GeometryType::planar(
        [
            (CUGEO_GEOMETRY_CUDF_FAMILY_POINT, Family::Point),
            (CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, Family::LineString),
            (CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, Family::Polygon),
            (CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, Family::MultiPoint),
            (
                CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
                Family::MultiLineString,
            ),
            (
                CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
                Family::MultiPolygon,
            ),
            (
                CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
                Family::GeometryCollection,
            ),
        ]
        .into_iter()
        .filter_map(|(bit, family)| (mask & bit != 0).then_some(family)),
    );
    let axes_mask = record.geometry_flags >> CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT;
    geometry.axes = [
        (1, cugeo_geometry_plan::Axes::XY),
        (2, cugeo_geometry_plan::Axes::XYZ),
        (4, cugeo_geometry_plan::Axes::XYM),
        (8, cugeo_geometry_plan::Axes::XYZM),
    ]
    .into_iter()
    .filter_map(|(bit, axes)| (axes_mask & bit != 0).then_some(axes))
    .collect();
    geometry.may_be_empty = record.geometry_flags & 1 != 0;
    geometry.properties[0].value = if record.geometry_flags & 2 != 0 {
        PropertyState::Unknown
    } else if record.geometry_srid == 0 {
        PropertyState::Absent
    } else {
        PropertyState::Uniform(Some(cugeo_geometry_plan::PropertyValue::Crs(
            cugeo_geometry_plan::Crs::Opaque {
                producer: "postgis:srid".into(),
                identity: record.geometry_srid.to_string(),
            },
        )))
    };
    value_type_digest(&ValueType {
        data: if record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
            DataType::Geography(geometry)
        } else {
            DataType::Geometry(geometry)
        },
        nullable: record.arguments[2] != 0,
    })
    .is_ok_and(|expected| expected == digest)
}

static PROCESS_NAMESPACE_SEED: OnceLock<u64> = OnceLock::new();

fn process_namespace() -> u64 {
    let seed = *PROCESS_NAMESPACE_SEED.get_or_init(|| {
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos() as u64);
        let address = ptr::addr_of!(PROCESS_NAMESPACE_SEED) as usize as u64;
        time.rotate_left(17) ^ address.rotate_left(7)
    });
    let pid = u64::from(std::process::id());
    let namespace = seed ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23);
    if namespace == 0 {
        1
    } else {
        namespace
    }
}

fn map_process_identity(local_id: u64) -> Result<CugeoGeometryCudfIdentity, CAbiError> {
    if local_id == 0 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidIdentity,
            "process-local identity",
        ));
    }
    Ok(CugeoGeometryCudfIdentity::new(
        process_namespace(),
        local_id,
    ))
}

/// Map an opaque Rust identity into a same-process C equality token.
///
/// The process namespace is recomputed with the current process ID so a child
/// created by `fork` cannot reuse its parent's namespace.
///
/// # Errors
/// Returns `InvalidIdentity` if the local identity is zero.
pub fn identity_from_owner(
    identity: OwnerIdentity,
) -> Result<CugeoGeometryCudfIdentity, CAbiError> {
    map_process_identity(identity.process_local_value())
}

/// # Errors
/// Returns `InvalidIdentity` if the local identity is zero.
pub fn identity_from_version(
    identity: DataVersion,
) -> Result<CugeoGeometryCudfIdentity, CAbiError> {
    map_process_identity(identity.process_local_value())
}

/// # Errors
/// Returns `InvalidIdentity` if the local identity is zero.
pub fn identity_from_context(
    identity: ContextIdentity,
) -> Result<CugeoGeometryCudfIdentity, CAbiError> {
    map_process_identity(identity.process_local_value())
}

/// # Errors
/// Returns `InvalidIdentity` if the local identity is zero.
pub fn identity_from_synchronization(
    identity: SynchronizationToken,
) -> Result<CugeoGeometryCudfIdentity, CAbiError> {
    map_process_identity(identity.process_local_value())
}

/// # Errors
/// Returns `InternalFailure` if the result contract cannot be serialized for hashing.
pub fn result_contract_digest(
    contract: &ResultContract,
) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
    serialized_digest("spatial-execution/result-contract", contract).map_err(|_| {
        CAbiError::new(
            CugeoGeometryCudfStatusCode::InternalFailure,
            "result contract digest",
        )
    })
}

pub(super) fn serialized_digest<T: Serialize>(
    domain: &'static str,
    value: &T,
) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
    #[derive(Serialize)]
    struct Envelope<'a, T> {
        domain: &'static str,
        value: &'a T,
    }
    let bytes = serde_json::to_vec(&Envelope { domain, value }).map_err(|_| {
        CAbiError::new(
            CugeoGeometryCudfStatusCode::InternalFailure,
            "typed record digest",
        )
    })?;
    Ok(CugeoGeometryCudfDigest256 {
        bytes: Sha256::digest(bytes).into(),
    })
}

#[cfg_attr(not(feature = "cudf-request"), allow(dead_code))]
pub(crate) fn value_type_digest(
    value: &ValueType,
) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
    serialized_digest("spatial-execution/value-type", value)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_logical_type_contract(
    logical_type: u32,
    decimal_precision: i32,
    decimal_scale: i32,
    time_unit: u32,
    timestamp_adjusted_to_utc: u32,
    type_digest: CugeoGeometryCudfDigest256,
    nullable: u32,
    allow_empty: bool,
    subject: &'static str,
) -> Result<(), CAbiError> {
    if logical_type == 0 {
        if allow_empty
            && decimal_precision == 0
            && decimal_scale == 0
            && time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
            && timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE
            && type_digest.bytes == [0; 32]
            && nullable == 0
        {
            return Ok(());
        }
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            subject,
        ));
    }
    validate_bool(nullable, subject)?;
    validate_digest(type_digest, subject)?;
    let no_decimal = decimal_precision == 0 && decimal_scale == 0;
    let no_time = time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
        && timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
    let value_type = match logical_type {
        CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN if no_decimal && no_time => {
            ValueType::boolean(nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_INT32 if no_decimal && no_time => ValueType::int32(nullable == 1),
        CUGEO_GEOMETRY_CUDF_TYPE_INT64 if no_decimal && no_time => ValueType::int64(nullable == 1),
        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 if no_decimal && no_time => {
            ValueType::float64(nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT if no_decimal && no_time => ValueType::text(nullable == 1),
        CUGEO_GEOMETRY_CUDF_TYPE_BINARY if no_decimal && no_time => {
            ValueType::binary(nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
            if (1..=38).contains(&decimal_precision)
                && (0..=decimal_precision).contains(&decimal_scale)
                && no_time =>
        {
            ValueType::decimal(decimal_precision as u8, decimal_scale as u8, nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC if no_decimal && no_time => {
            ValueType::numeric(nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
            if no_decimal
                && timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE =>
        {
            ValueType::timestamp(abi_time_unit(time_unit, subject)?, nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_DURATION
            if no_decimal
                && timestamp_adjusted_to_utc
                    == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE =>
        {
            ValueType::duration(abi_time_unit(time_unit, subject)?, nullable == 1)
        }
        CUGEO_GEOMETRY_CUDF_TYPE_DATE if no_decimal && no_time => ValueType::date(nullable == 1),
        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
        | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
        | CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE
            if no_decimal && no_time =>
        {
            // Their exact typmod/namespace identity remains authoritative in
            // type_digest; the fixed ABI parameters intentionally stay empty.
            return Ok(());
        }
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                subject,
            ))
        }
    };
    if value_type_digest(&value_type)? != type_digest {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            subject,
        ));
    }
    Ok(())
}

fn abi_time_unit(
    value: u32,
    subject: &'static str,
) -> Result<cugeo_geometry_plan::TimeUnit, CAbiError> {
    match value {
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND => Ok(cugeo_geometry_plan::TimeUnit::Millisecond),
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND => Ok(cugeo_geometry_plan::TimeUnit::Microsecond),
        _ => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            subject,
        )),
    }
}

pub(super) fn logical_type_layout_valid(logical_type: u32, layout: u32) -> bool {
    match logical_type {
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC => {
            layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
        }
        _ if matches!(
            layout,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
                | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
                | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
        ) =>
        {
            matches!(
                logical_type,
                CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
            )
        }
        _ => (CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL..=CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT)
            .contains(&layout),
    }
}

/// Whether `geometry_type` is an ISO WKB type code a GEOMETRY_GEOARROW field
/// or column may declare: family 1..6 plus 0, 1000, 2000 or 3000.
pub(super) fn geoarrow_type_valid(geometry_type: u32) -> bool {
    (1..=6).contains(&(geometry_type % 1000)) && geometry_type / 1000 <= 3
}

/// Whether a field or column of `layout` may carry `geometry_type`: 0 or a
/// valid GeoArrow type for GEOMETRY_GEOARROW, a MultiLineString or
/// MultiPolygon type for GEOMETRY_GEOARROW_OR_WKB, 0 for every other layout.
pub(super) fn layout_geometry_type_valid(layout: u32, geometry_type: u32) -> bool {
    match layout {
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW => {
            geometry_type == 0 || geoarrow_type_valid(geometry_type)
        }
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB => {
            geoarrow_type_valid(geometry_type) && matches!(geometry_type % 1000, 5 | 6)
        }
        _ => geometry_type == 0,
    }
}

/// Whether `layout` is one that publishes no per-row SRID (GEOMETRY_WKB,
/// GEOMETRY_GEOARROW, GEOMETRY_GEOARROW_OR_WKB): the layouts whose field
/// carries its SRID.
pub(super) fn srid_free_layout(layout: u32) -> bool {
    matches!(
        layout,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
            | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
            | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
    )
}

/// Whether a field may carry a declared SRID, including uniform EWKB metadata,
/// or resolve it from rows on a layout without per-row SRIDs.
pub(super) fn layout_srid_valid(layout: u32, srid: i32, source: u32) -> bool {
    match source {
        CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS => srid == 0 && srid_free_layout(layout),
        CUGEO_GEOMETRY_CUDF_SRID_DECLARED => {
            srid == 0
                || (srid > 0
                    && (srid_free_layout(layout)
                        || layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_srids_follow_layout_and_source_contract() {
        for layout in [
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        ] {
            assert_eq!(
                layout_srid_valid(layout, 0, CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS),
                layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
            );
            assert!(!layout_srid_valid(
                layout,
                4326,
                CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS
            ));
            assert!(!layout_srid_valid(
                layout,
                -1,
                CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS
            ));
            assert!(layout_srid_valid(
                layout,
                0,
                CUGEO_GEOMETRY_CUDF_SRID_DECLARED
            ));
            assert!(layout_srid_valid(
                layout,
                4326,
                CUGEO_GEOMETRY_CUDF_SRID_DECLARED
            ));
            assert!(!layout_srid_valid(
                layout,
                -1,
                CUGEO_GEOMETRY_CUDF_SRID_DECLARED
            ));
            assert!(!layout_srid_valid(layout, 0, 2));
        }
    }

    #[test]
    fn a_geoarrow_or_wkb_field_carries_only_a_multi_linestring_or_polygon_type() {
        let or_wkb = |geometry_type| {
            layout_geometry_type_valid(
                CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
                geometry_type,
            )
        };
        for admitted in [5, 6, 1005, 2006, 3005, 3006] {
            assert!(or_wkb(admitted), "{admitted}");
        }
        for refused in [0, 1, 2, 3, 4, 1003, 3004, 7, 4005, 4006, 5000] {
            assert!(!or_wkb(refused), "{refused}");
        }
        assert!(layout_geometry_type_valid(
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
            0
        ));
        assert!(layout_geometry_type_valid(
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
            3
        ));
        assert!(!layout_geometry_type_valid(
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
            6
        ));
    }
}
