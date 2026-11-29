// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of execution and decode diagnostics: value-domain and observed-family refusals, carried decode rejections, dataset row numbering and declared-family checks.

use super::*;

fn native_error(status: i32, message: &str) -> NativeGroupedRequestError {
    let mut diagnostic = new_diagnostic();
    diagnostic.status = status;
    for (slot, byte) in diagnostic.message.iter_mut().zip(message.bytes()) {
        *slot = byte as _;
    }
    NativeGroupedRequestError::native("cugeo_geometry_cudf_program_execute", status, &diagnostic)
}

/// The native runtime retries only resource refusals in smaller partitions:
/// a value-domain error or a value limit is decided by the values and is
/// never treated as memory exhaustion; device and host exhaustion are.
#[test]
fn value_domain_errors_do_not_exhaust_resources() {
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
        CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
        CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
    };
    for (status, message) in [
        (
            CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
            "interval out of range",
        ),
        (
            CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
            "value out of range: overflow",
        ),
        (CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "division by zero"),
    ] {
        assert!(!NativeGroupedRequestRuntime::exhausts_resources(
            &native_error(status, message)
        ));
    }
    assert!(!NativeGroupedRequestRuntime::exhausts_resources(
        &native_error(
            CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
            "Float8 SUM/AVG group exceeds 2^42 values"
        )
    ));
    for status in [
        CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
    ] {
        assert!(NativeGroupedRequestRuntime::exhausts_resources(
            &native_error(status, "memory exhausted")
        ));
    }
}

/// Only the join stage's later-chunk family refusal is an observed-family
/// refusal among execution errors; its other refusals, such as the
/// stream contract, are not.
#[test]
fn only_a_join_side_family_refusal_is_an_observed_family_refusal() {
    use crate::data::c_abi::*;
    // api.h's status/reason contract permits recovery independently of display text.
    for message in [
        "stage 2 SPATIAL_JOIN: the Point operand's chunk decodes to family Polygon",
        "the region probe changed family",
        "geometry observation contradicted",
        "",
    ] {
        for status in [
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
        ] {
            for reported in [
                CUGEO_GEOMETRY_CUDF_SUCCESS,
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            ] {
                for reason in [
                    CUGEO_GEOMETRY_CUDF_REASON_NONE,
                    CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL,
                    CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED,
                    u32::MAX,
                ] {
                    let mut diagnostic = new_diagnostic();
                    diagnostic.status = reported;
                    diagnostic.reason = reason;
                    for (slot, byte) in diagnostic.message.iter_mut().zip(message.bytes()) {
                        *slot = byte as _;
                    }
                    let error = check_status("cugeo_geometry_cudf_execute", status, &diagnostic)
                        .unwrap_err();
                    assert_eq!(
                        NativeGroupedRequestRuntime::refuses_observed_family(&error),
                        status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
                            && reported == status
                            && reason == CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL,
                        "returned {status}, diagnostic {reported}, reason {reason}: {message}"
                    );
                }
            }
        }
    }
    let mut diagnostic = new_diagnostic();
    diagnostic.status = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE;
    diagnostic.reason = CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL;
    for invalid in ["size", "abi", "reserved"] {
        let mut invalid_diagnostic = diagnostic;
        match invalid {
            "size" => invalid_diagnostic.struct_size -= 1,
            "abi" => invalid_diagnostic.struct_size -= 1,
            _ => invalid_diagnostic.reserved[0] = 1,
        }
        let error = check_status(
            "cugeo_geometry_cudf_execute",
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            &invalid_diagnostic,
        )
        .unwrap_err();
        assert!(!NativeGroupedRequestRuntime::refuses_observed_family(
            &error
        ));
    }
}

/// Only a failure whose diagnostic repeats its status with
/// `CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED` raises an input's decode rejection,
/// whatever the message says, and it names the input decode whichever call
/// raised it; an invalid diagnostic raises none.
#[test]
fn only_a_carried_rejection_raises_an_input_rejection() {
    use crate::data::c_abi::*;
    for message in [
        "invalid WKB row 179: truncated record",
        "another decode",
        "",
    ] {
        for status in [
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
        ] {
            for reported in [
                CUGEO_GEOMETRY_CUDF_SUCCESS,
                CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            ] {
                for reason in [
                    CUGEO_GEOMETRY_CUDF_REASON_NONE,
                    CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL,
                    CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED,
                    u32::MAX,
                ] {
                    let mut diagnostic = new_diagnostic();
                    diagnostic.status = reported;
                    diagnostic.reason = reason;
                    for (slot, byte) in diagnostic.message.iter_mut().zip(message.bytes()) {
                        *slot = byte as _;
                    }
                    let error = check_status("cugeo_geometry_cudf_execute", status, &diagnostic)
                        .unwrap_err();
                    assert_eq!(
                        NativeGroupedRequestRuntime::raises_input_rejection(&error),
                        reported == status
                            && reason == CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED,
                        "returned {status}, diagnostic {reported}, reason {reason}: {message}"
                    );
                }
            }
        }
    }
    let mut diagnostic = new_diagnostic();
    diagnostic.status = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
    diagnostic.reason = CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED;
    for (slot, byte) in diagnostic.message.iter_mut().zip(b"invalid WKB row 100: x") {
        *slot = *byte as _;
    }
    for operation in [
        "cugeo_geometry_cudf_execute",
        "cugeo_geometry_cudf_execute_streamed",
    ] {
        let error =
            check_status(operation, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, &diagnostic).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("input decode failed with cugeo-geometry-cudf status {CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH}: invalid WKB row 100: x")
        );
    }
    for invalid in ["size", "reserved"] {
        let mut invalid_diagnostic = diagnostic;
        match invalid {
            "size" => invalid_diagnostic.struct_size -= 1,
            _ => invalid_diagnostic.reserved[0] = 1,
        }
        let error = check_status(
            "cugeo_geometry_cudf_execute",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            &invalid_diagnostic,
        )
        .unwrap_err();
        assert!(!NativeGroupedRequestRuntime::raises_input_rejection(&error));
    }
}

#[test]
fn decoder_rows_are_reported_as_dataset_rows() {
    let chunk = |row: u64| 96_u64.checked_add(row);
    assert_eq!(
        dataset_row_diagnostic("invalid WKB row 4: byte order", chunk),
        "invalid WKB row 100: byte order"
    );
    assert_eq!(
        dataset_row_diagnostic("decode: invalid WKB row 0: truncated", chunk),
        "decode: invalid WKB row 96: truncated"
    );
    // Unmappable or absent rows are left alone.
    assert_eq!(
        dataset_row_diagnostic("invalid WKB row 7: x", |_| None),
        "invalid WKB row 7: x"
    );
    assert_eq!(
        dataset_row_diagnostic("invalid WKB row : x", chunk),
        "invalid WKB row : x"
    );
    assert_eq!(dataset_row_diagnostic("no row here", chunk), "no row here");
    assert_eq!(
        decode_not_executable_detail(
            "invalid WKB row 250: unsupported geometry family Polygon",
            "trip",
            "t_pickuploc",
            Some("spatial:distance"),
            CUGEO_GEOMETRY_CUDA_POINT,
            "Polygon",
            Some(250)
        ),
        "NotExecutable{op: spatial:distance, column: trip.t_pickuploc, family: Polygon, row: 250}: decode Point geometry: invalid WKB row 250: unsupported geometry family Polygon"
    );
    assert_eq!(
        decode_only_family_detail(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, None),
        None
    );
    // GeometryType needs an XYM record's dimension, which the planar XY
    // decode drops; ST_GeometryType and XYZ/XYZM records do not.
    assert!(projected_m_detail(0b0101, Some("spatial:geometry_type")).is_some());
    assert!(projected_m_detail(0b1011, Some("spatial:geometry_type")).is_none());
    assert!(projected_m_detail(0b0101, Some("spatial:st_geometry_type")).is_none());
    // A result geometry keeps Z and M; a column only measured does not.
    assert!(projected_axes_detail(0b0011, true).is_some());
    assert!(projected_axes_detail(0b1001, true).is_some());
    assert!(projected_axes_detail(0b0001, true).is_none());
    assert!(projected_axes_detail(0b0011, false).is_none());
    // The per-row functions execute every family; any other reader refuses.
    let multi_point = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT;
    assert_eq!(
        decode_only_family_detail(multi_point, Some("spatial:centroid|spatial:npoints")),
        None
    );
    assert_eq!(
        decode_only_family_detail(
            multi_point | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
            Some("spatial:convex_hull")
        ),
        None
    );
    assert!(
        decode_only_family_detail(multi_point, Some("spatial:centroid|spatial:intersects"))
            .is_some()
    );
    // ST_Distance and ST_DWithin measure pairs of every family.
    assert_eq!(
        decode_only_family_detail(0x7f, Some("spatial:to_geography")),
        None
    );
    assert_eq!(
        decode_only_family_detail(
            multi_point | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
            Some("spatial:dwithin|spatial:distance")
        ),
        None
    );
    assert!(
        decode_only_family_detail(multi_point, Some("spatial:distance|spatial:within")).is_some()
    );
    let (family, multi) = decode_only_family_detail(
        CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
        None,
    )
    .unwrap();
    assert_eq!(
        decode_not_executable_detail(&multi, "zone", "z_boundary", None, CUGEO_GEOMETRY_CUDA_REGION, family, None),
        "NotExecutable{op: decode Region geometry, column: zone.z_boundary, family: MultiLineString, row: unknown}: decode Region geometry: decode-only family: unsupported geometry family MultiLineString (family mask 0x14)"
    );
    // A GeometryCollection reaches the per-row functions, which refuse a
    // demanded row they cannot evaluate; any other reader refuses the column.
    let collections =
        CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION;
    assert_eq!(
        decode_only_family_detail(collections, Some("spatial:st_geometry_type|spatial:area")),
        None
    );
    let (family, collection) = decode_only_family_detail(
        collections,
        Some("spatial:st_geometry_type|spatial:intersects"),
    )
    .unwrap();
    assert_eq!(
        (family, collection.as_str()),
        (
            "GeometryCollection",
            "decode-only family: unsupported geometry family GeometryCollection (family mask 0x44)"
        )
    );
    assert!(decode_not_executable_detail(
        "invalid WKB row 4: unsupported geometry family GeometryCollection",
        "zone",
        "z_boundary",
        None,
        CUGEO_GEOMETRY_CUDA_ANY,
        "GeometryCollection",
        Some(4)
    )
    .starts_with("NotExecutable{op: decode Any geometry, column: zone.z_boundary, family: GeometryCollection, row: 4}"));
    let filtered = [3_u64, 17, 250];
    assert_eq!(
        dataset_row_diagnostic("invalid WKB row 2: family", |row| {
            filtered.get(row as usize).copied()
        }),
        "invalid WKB row 250: family"
    );
}

#[test]
fn declared_family_violations_are_data_contracts() {
    // Family-coded decode failures from the decode report: one rejected
    // row's family and row.
    let rejected = |status: u8, family: u32, row: u64| CugeoGeometryCudaCudaWkbDecodeReport {
        row_statuses_final: 1,
        first_failure_status: u32::from(status),
        failed_rows: 1,
        first_failure_row: row,
        first_failure_family: family,
        ..Default::default()
    };
    assert_eq!(
        decode_failure_families(&rejected(
            CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED,
            3,
            250
        )),
        Some((CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, 250))
    );
    assert_eq!(
        decode_failure_families(&rejected(
            CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION,
            7,
            3
        )),
        Some((1 << 6, 3))
    );
    // A successful mixed CUGEO_GEOMETRY_CUDA_ANY decode names the lowest row of a family
    // class the column does not declare.
    let mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT
        | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    let mixed = CugeoGeometryCudaCudaWkbDecodeReport {
        row_statuses_final: 1,
        family_mask: mask,
        first_point_row: 9,
        first_region_row: 4,
        ..Default::default()
    };
    assert_eq!(undeclared_family_row(&mixed, 0x24), Some(9));
    assert_eq!(
        undeclared_family_row(&mixed, CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
        Some(4)
    );
    // No observed region family is declared: every region row violates.
    assert_eq!(
        undeclared_family_row(&mixed, CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING),
        Some(4)
    );
    // Only some observed region families declared: the report cannot name
    // a region row, but an undeclared Point row is known to violate.
    assert_eq!(
        undeclared_family_row(
            &mixed,
            CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        ),
        None
    );
    assert_eq!(
        undeclared_family_row(&mixed, CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
        Some(9)
    );
    assert_eq!(decode_failure_families(&mixed), None);
    // Failures that name no family never become DataContract.
    for status in [
        cugeo_geometry_cuda::raw::WKB_ROW_UNSUPPORTED_DIMENSION,
        cugeo_geometry_cuda::raw::WKB_ROW_TRUNCATED,
        cugeo_geometry_cuda::raw::WKB_ROW_UNSUPPORTED_FAMILY,
    ] {
        assert_eq!(decode_failure_families(&rejected(status, 0, 7)), None);
    }
    assert_eq!(
        decode_failure_families(&CugeoGeometryCudaCudaWkbDecodeReport::default()),
        None
    );
    assert_eq!(
        data_contract_detail("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, Some(250)),
        "DataContract{column: trip.t_pickuploc, declared: 0x1 (Point), observed: 0x4 (Polygon), row: 250}"
    );
    assert_eq!(
        data_contract_detail("zone", "z_boundary", 0x24, 0x21, None),
        "DataContract{column: zone.z_boundary, declared: 0x24 (Polygon|MultiPolygon), observed: 0x21 (Point|MultiPolygon), row: unknown}"
    );
    // After a successful decode the declared mask is checked too; an
    // undeclared column keeps its role check (NotExecutable/contract).
    use crate::grouped_request::GroupedInputRole;
    let error = check_decoded_family("zone", "z_boundary", GroupedInputRole::Any, 0x24, 0x1, 0x1)
        .unwrap_err();
    assert_eq!(
        error.status(),
        Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT)
    );
    assert!(
        check_decoded_family("zone", "z_boundary", GroupedInputRole::Any, 0, 0x1, 0x1).unwrap()
    );
    // Points beside region families decode into the region layout.
    assert!(
        check_decoded_family("zone", "z_boundary", GroupedInputRole::Any, 0, 0x5, 0x5).unwrap()
    );
    assert!(
        check_decoded_family("zone", "z_boundary", GroupedInputRole::Any, 0, 0x27, 0x27).unwrap()
    );
    // MultiPoint has the region layout and a GeometryCollection keeps WKB
    // storage (decode_only_family_detail decides whether their consumers
    // execute them); neither is a region role's layout.
    assert!(
        check_decoded_family("zone", "z_boundary", GroupedInputRole::Any, 0, 0x9, 0x9).unwrap()
    );
    assert!(
        check_decoded_family("zone", "z_boundary", GroupedInputRole::Any, 0, 0x41, 0x41).unwrap()
    );
    assert!(!check_decoded_family(
        "zone",
        "z_boundary",
        GroupedInputRole::Regions,
        0,
        0x44,
        0x44
    )
    .unwrap());
    assert!(
        !check_decoded_family("zone", "z_boundary", GroupedInputRole::Regions, 0, 0x5, 0x5)
            .unwrap()
    );
    // Only present rows are checked against the declaration: a
    // LineString-declared region column whose rows are all NULL reports
    // the region layout's Polygon default, which is not a violation.
    assert!(check_decoded_family(
        "lines",
        "geom",
        GroupedInputRole::Regions,
        CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING,
        0,
        CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
    )
    .unwrap());
    let error = check_decoded_family(
        "lines",
        "geom",
        GroupedInputRole::Regions,
        CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING,
        CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON,
        CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON,
    )
    .unwrap_err();
    assert_eq!(
        error.status(),
        Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT)
    );
}

#[test]
fn decoded_geometry_is_checked_against_its_own_declared_families() {
    use crate::grouped_request::{GroupedGeometryProjection, GroupedInputRole};
    let wkb = |id: u32, name: &str| Field {
        id: FieldId(id),
        name: name.into(),
        value_type: ValueType::binary(true),
    };
    let geometry = |id: u32, mask: u32| {
        GroupedGeometryProjection::new(
            FieldId(id),
            GeometrySourceEncoding::Wkb,
            ValueType::geometry([Family::Point, Family::Polygon], true),
            GroupedInputRole::Any,
        )
        .with_declared_family_mask(mask)
    };
    // Two geometry columns with different declarations: a Point column
    // and a Polygon column of one resident input.
    let projection = GroupedInputProjection::with_geometries(
        crate::data::InputId::try_new("zone").unwrap(),
        vec![cugeo_geometry_plan::RelationId(1)],
        "zone-rows",
        vec![wkb(1, "centroid"), wkb(2, "boundary")],
        vec![
            geometry(1, CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
            geometry(2, CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
        ],
        vec![],
    );
    let version = CugeoGeometryCudfIdentity::new(7, 9);
    let info = |kind: u32, family_mask: u32| CugeoGeometryCudaGeometryInfo {
        kind,
        rows: 4,
        axes_mask: CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
        family_mask,
        identity: CugeoGeometryCudaGeometryIdentity {
            hi: version.hi,
            lo: version.lo,
            assurance_hi: 0,
            assurance_lo: 0,
            assurance: CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
            srid: 0,
            srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
        },
        ..Default::default()
    };
    let validate = |ordinal: usize, info: &CugeoGeometryCudaGeometryInfo| {
        validate_decoded_geometry(
            &projection,
            &projection.geometries()[ordinal],
            CUGEO_GEOMETRY_CUDA_ANY,
            4,
            version,
            0,
            info.family_mask,
            info,
        )
    };
    // Each column's observed family stays within its own declaration.
    validate(
        0,
        &info(CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
    )
    .unwrap();
    validate(
        1,
        &info(
            CUGEO_GEOMETRY_CUDA_REGION,
            CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON,
        ),
    )
    .unwrap();
    for mode in [2, u8::MAX] {
        let mut hostile = info(CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
        hostile.identity.srid_mode = mode;
        let error = validate(0, &hostile).unwrap_err();
        assert_eq!(error.operation(), "cugeo_geometry_cuda_geometry_get_info");
        assert_eq!(error.status(), None);
    }
    for expected in [
        CUGEO_GEOMETRY_CUDA_ANY,
        CUGEO_GEOMETRY_CUDA_POINT,
        CUGEO_GEOMETRY_CUDA_REGION,
    ] {
        let (ordinal, family) = if expected == CUGEO_GEOMETRY_CUDA_REGION {
            (1, CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON)
        } else {
            (0, CUGEO_GEOMETRY_CUDA_FAMILY_POINT)
        };
        let wrong = info(CUGEO_GEOMETRY_CUDA_WKB, family);
        let error = validate_decoded_geometry(
            &projection,
            &projection.geometries()[ordinal],
            expected,
            4,
            version,
            0,
            family,
            &wrong,
        )
        .unwrap_err();
        assert_eq!(error.operation(), "cugeo_geometry_cuda_geometry_get_info");
        assert_eq!(error.status(), None);
    }
    for (ordinal, kind, family) in [
        (
            0,
            CUGEO_GEOMETRY_CUDA_POINT,
            CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
        ),
        (
            1,
            CUGEO_GEOMETRY_CUDA_REGION,
            CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON,
        ),
    ] {
        validate_decoded_geometry(
            &projection,
            &projection.geometries()[ordinal],
            kind,
            4,
            version,
            0,
            family,
            &info(kind, family),
        )
        .unwrap();
    }
    // A Polygon row in the Point-declared column violates its contract.
    let error = validate(
        0,
        &info(
            CUGEO_GEOMETRY_CUDA_REGION,
            CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON,
        ),
    )
    .unwrap_err();
    assert_eq!(
        error.status(),
        Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT)
    );
    assert!(error.to_string().contains("zone.centroid"), "{error}");

    // An Any column mixing Point and Polygon rows decodes as region rows,
    // Points included; a MultiPoint row has no decoded layout.
    let undeclared = GroupedInputProjection::new(
        crate::data::InputId::try_new("zone").unwrap(),
        vec![cugeo_geometry_plan::RelationId(1)],
        "zone-rows",
        GroupedInputRole::Any,
        vec![wkb(2, "boundary")],
        FieldId(2),
        GeometrySourceEncoding::Wkb,
        ValueType::geometry([Family::Point, Family::Polygon], true),
        vec![],
    );
    let mixed = |mask| {
        validate_decoded_geometry(
            &undeclared,
            &undeclared.geometries()[0],
            CUGEO_GEOMETRY_CUDA_ANY,
            4,
            version,
            0,
            mask,
            &info(CUGEO_GEOMETRY_CUDA_REGION, mask),
        )
    };
    mixed(CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON).unwrap();
    mixed(
        CUGEO_GEOMETRY_CUDA_FAMILY_POINT
            | crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
    )
    .unwrap();
    let error = mixed(CUGEO_GEOMETRY_CUDA_FAMILY_POINT | (1 << 6)).unwrap_err();
    assert!(error.to_string().contains("family_mask=0x41"), "{error}");
}

/// A layout-kind refusal from a decoder that names no row's family speculates
/// the refused side: the declared executable region families (all of them
/// when nothing is declared) for a Point decode, Point for a region decode.
#[test]
fn refusals_without_a_row_family_speculate_the_refused_side() {
    let regions = CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
        | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    assert_eq!(
        speculated_refused_family(CUGEO_GEOMETRY_CUDA_POINT, 0),
        Some(regions)
    );
    assert_eq!(
        speculated_refused_family(CUGEO_GEOMETRY_CUDA_POINT, 0x3f),
        Some(regions)
    );
    assert_eq!(
        speculated_refused_family(
            CUGEO_GEOMETRY_CUDA_POINT,
            CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        ),
        Some(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON)
    );
    // Only decode-only region families declared: those are what was met.
    assert_eq!(
        speculated_refused_family(
            CUGEO_GEOMETRY_CUDA_POINT,
            CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT
        ),
        Some(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT)
    );
    assert_eq!(
        speculated_refused_family(CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT),
        None
    );
    assert_eq!(
        speculated_refused_family(CUGEO_GEOMETRY_CUDA_REGION, 0),
        Some(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)
    );
    assert_eq!(
        speculated_refused_family(CUGEO_GEOMETRY_CUDA_REGION, 0x3f),
        Some(CUGEO_GEOMETRY_CUDA_FAMILY_POINT)
    );
    assert_eq!(
        speculated_refused_family(
            CUGEO_GEOMETRY_CUDA_REGION,
            CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
        ),
        None
    );
    assert_eq!(speculated_refused_family(CUGEO_GEOMETRY_CUDA_ANY, 0), None);
}

/// A decode's malformed WKB record (`CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH`) in a Binary column
/// the query also reads other than through ST_GeomFromWKB is a missing
/// capability, `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` with SQLSTATE 0A000 naming the record,
/// as PostgreSQL decodes only the rows it evaluates; in a column every read of
/// which is ST_GeomFromWKB, admitted at decode, or in a Geometry-typed column,
/// and for any other status, the decode's failure stands
/// (contracts/geometry-inputs.md, "Rejected records").
#[test]
fn a_malformed_record_in_a_column_read_otherwise_is_a_missing_capability() {
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH,
        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
    };
    use crate::grouped_request::{GroupedGeometryProjection, GroupedInputRole};
    let binary = |id: u32, name: &str| Field {
        id: FieldId(id),
        name: name.into(),
        value_type: ValueType::binary(true),
    };
    let geometry = |id: u32, encoding| {
        GroupedGeometryProjection::new(
            FieldId(id),
            encoding,
            ValueType::geometry([Family::Point], true),
            GroupedInputRole::Any,
        )
    };
    let projection = GroupedInputProjection::with_geometries(
        crate::data::InputId::try_new("bad").unwrap(),
        vec![cugeo_geometry_plan::RelationId(1)],
        "bad-rows",
        vec![
            binary(1, "read_otherwise"),
            binary(2, "decoded_only"),
            Field {
                id: FieldId(3),
                name: "typed".into(),
                value_type: ValueType::geometry([Family::Point], true),
            },
        ],
        vec![
            geometry(1, GeometrySourceEncoding::Wkb),
            geometry(2, GeometrySourceEncoding::Wkb),
            geometry(3, GeometrySourceEncoding::NativeGeometry),
        ],
        vec![],
    )
    .with_geom_from_wkb_only(|column| column == "decoded_only");
    let [read_otherwise, decoded_only, typed] = projection.geometries() else {
        unreachable!()
    };
    let malformed = NativeGroupedRequestError::native_for_test(
        "cugeo_geometry_cudf_context_decode_wkb_device",
        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        "invalid WKB row 2: truncated record",
    );

    let refusal = malformed
        .unadmitted_malformed_record(&projection, read_otherwise)
        .expect("a malformed record in a column read otherwise is refused");
    assert_eq!(refusal.status(), Some(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE));
    assert_eq!(
        refusal.refusal_class(),
        Some(crate::failure::RefusalClass::MissingCapability)
    );
    assert_eq!(refusal.sqlstate(), Some("0A000"));
    assert!(
        refusal
            .to_string()
            .contains("invalid WKB row 2: truncated record"),
        "{refusal}"
    );

    assert!(projection.admits_malformed_rows(decoded_only));
    for geometry in [decoded_only, typed] {
        assert!(malformed
            .unadmitted_malformed_record(&projection, geometry)
            .is_none());
    }
    let other = NativeGroupedRequestError::native_for_test(
        "cugeo_geometry_cudf_context_decode_wkb_device",
        CUGEO_GEOMETRY_CUDF_SRID_MISMATCH,
        "SRID",
    );
    assert!(other
        .unadmitted_malformed_record(&projection, read_otherwise)
        .is_none());
}
