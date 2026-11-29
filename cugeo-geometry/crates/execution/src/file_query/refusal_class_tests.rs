// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::native_status_expectations;
use super::refusal_classes::{
    sql_code_sqlstate, LOWERING_CONTRACT_REFUSAL_CODE, LOWERING_LIMIT_REFUSAL_CODE,
    RESULT_ENCODING_MEANING_REFUSAL_CODE, RESULT_ENCODING_REFUSAL_CODE, SELECT_REFUSAL_CODE,
    SQL_CODES,
};
use super::scan_row_filter_tests::{q2_catalog, AnySource};
use super::{
    plan_file_query, FileQueryConfig, FileQueryError, FileQueryStage, NotExecutable, RejectionLayer,
};
use crate::data::c_abi::CugeoGeometryCudfDigest256;
use crate::data::c_abi::{
    cugeo_geometry_cudf_status_exhausts_host_memory, cugeo_geometry_cudf_status_exhausts_resources,
    cugeo_geometry_cudf_status_sqlstate, CUGEO_GEOMETRY_CUDF_STATUSES,
};
use crate::failure::RefusalClass;
use cugeo_geometry_sql::SqlCode;

/// The SQL frontend's `SqlCode::sqlstate` raises the SQLSTATE
/// `crates/execution/contracts/refusal-classes.toml` records for
/// every code; the table's exhaustive `of_sql_code` makes `SQL_CODES` every
/// variant.
// Tier: every merge.
#[test]
fn each_sql_code_raises_the_sqlstate_its_table_row_names() {
    let mut compared = 0;
    for &code in SQL_CODES {
        assert_eq!(code.sqlstate(), sql_code_sqlstate(code), "{code:?}");
        compared += 1;
    }
    assert!(compared > 0, "no SQL code was compared");
}

/// Coarse SQL-code classes without a deciding common cause: unsupported SQL,
/// unadmitted types and configured limits are refusals. A common cause overrides
/// this classification, including under `SqlCode::Binder`.
// Tier: every merge.
#[test]
fn each_sql_code_takes_its_refusal_class() {
    const EXPECTED: &[(SqlCode, Option<RefusalClass>)] = &[
        (SqlCode::Syntax, None),
        (SqlCode::Unsupported, Some(RefusalClass::UnsupportedMeaning)),
        (
            SqlCode::UnadmittedType,
            Some(RefusalClass::MissingCapability),
        ),
        (
            SqlCode::UnadmittedForm,
            Some(RefusalClass::MissingCapability),
        ),
        (SqlCode::MissingDeclaration, None),
        (SqlCode::InvalidName, None),
        (SqlCode::AmbiguousName, None),
        (SqlCode::TypeMismatch, None),
        (SqlCode::InvalidAggregate, None),
        (SqlCode::Namespace, None),
        (SqlCode::LimitExceeded, Some(RefusalClass::ResourceLimit)),
        (SqlCode::NumericValueOutOfRange, None),
        (SqlCode::DivisionByZero, None),
        (SqlCode::DatetimeValueOutOfRange, None),
        (SqlCode::InvalidTimeZoneDisplacementValue, None),
        (SqlCode::InvalidTextRepresentation, None),
        (SqlCode::InvalidBufferStyle, None),
        (SqlCode::InvalidMakeValidParameters, None),
        (SqlCode::NonFiniteDistance, None),
        (SqlCode::Binder, None),
        (
            SqlCode::UnadmittedFunction,
            Some(RefusalClass::MissingCapability),
        ),
        (SqlCode::AmbiguousFunction, None),
        (SqlCode::UndefinedFunction, None),
    ];
    assert_eq!(EXPECTED.len(), SQL_CODES.len());
    for &code in SQL_CODES {
        let rows: Vec<_> = EXPECTED.iter().filter(|(row, _)| *row == code).collect();
        assert_eq!(rows.len(), 1, "{code:?} has one expected class");
        assert_eq!(RefusalClass::of_sql_code(code), rows[0].1, "{code:?}");
    }
}

/// Select's refusal of a plan no stage program executes, written by hand:
/// valid meaning cuGeo has no implementation for here is a missing capability
/// of the planner layer, and its message starts with the reason code
/// `NotExecutable{<subject>}` that the table records.
// Tier: every merge.
#[test]
fn select_refusal_takes_its_class_and_reason_code() {
    assert_eq!(SELECT_REFUSAL_CODE, "NotExecutable");
    let error = FileQueryError::not_executable(&NotExecutable::new("JOIN", "no equality key"));
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert_eq!(error.layer(), RejectionLayer::Planner);
    assert_eq!(
        error.detail(),
        format!("{SELECT_REFUSAL_CODE}{{JOIN}}: no equality key")
    );
}

/// A physical lowering past a configured physical planning limit, written by
/// hand: a configured limit is a resource limit of the planner layer, and the
/// message starts with the reason code `LimitExceeded` that the table records.
// Tier: every merge.
#[test]
fn a_lowering_past_a_limit_takes_its_class_and_reason_code() {
    use crate::planning::physical::ir::PhysicalLimits;
    assert_eq!(LOWERING_LIMIT_REFUSAL_CODE, "LimitExceeded");
    let mut config = FileQueryConfig::new(q2_catalog());
    config.physical_limits =
        PhysicalLimits::try_new(1, 1, 10_000, 10_000, 10_000, 10_000, 1_000_000).unwrap();
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let error = plan_file_query("SELECT z_name FROM zone", &config, &AnySource, digest)
        .err()
        .expect("one stage past the limit of one is refused");
    assert_eq!(
        (error.refusal_class(), error.stage(), error.layer()),
        (
            Some(RefusalClass::ResourceLimit),
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner
        )
    );
    assert!(
        error
            .detail()
            .starts_with(&format!("{LOWERING_LIMIT_REFUSAL_CODE} for ")),
        "{}",
        error.detail()
    );
}

/// A physical lowering that derives no capability contract for a requirement,
/// written by hand: a window function over types no stage implementation
/// computes is valid meaning cuGeo has no implementation for here, a missing
/// capability of the planner layer, and the message starts with the reason
/// code `ContractDerivation` that the table records.
// Tier: every merge.
#[test]
fn a_lowering_without_a_contract_takes_its_class_and_reason_code() {
    assert_eq!(LOWERING_CONTRACT_REFUSAL_CODE, "ContractDerivation");
    let config = FileQueryConfig::new(numeric_catalog());
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let sql =
        "SELECT SUM(x) OVER (ORDER BY n RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) AS s FROM t";
    let error = plan_file_query(sql, &config, &AnySource, digest)
        .err()
        .expect("a RANGE offset over a NUMERIC key has no implementation");
    assert_eq!(
        (error.refusal_class(), error.stage(), error.layer()),
        (
            Some(RefusalClass::MissingCapability),
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner
        )
    );
    assert!(!error.exhausts_resources());
    assert!(
        error
            .detail()
            .starts_with(&format!("{LOWERING_CONTRACT_REFUSAL_CODE} for ")),
        "{}",
        error.detail()
    );
}

// Tier: every merge.
#[test]
fn a_result_encoding_refusal_takes_its_class_and_reason_code() {
    use crate::planning::physical::contract::ResultGeometryEncoding;
    use cugeo_geometry_plan::{Crs, Family, PropertyState, PropertyValue};
    assert_eq!(RESULT_ENCODING_REFUSAL_CODE, "ResultEncoding");
    assert_eq!(RESULT_ENCODING_MEANING_REFUSAL_CODE, "PerValueCrs");
    let authority = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
        authority: "EPSG".into(),
        code: "4326".into(),
        definition_version: "1".into(),
    })));
    let cases = [
        (
            vec![Family::Point, Family::Polygon],
            PropertyState::Absent,
            RefusalClass::MissingCapability,
            RESULT_ENCODING_REFUSAL_CODE,
        ),
        (
            vec![Family::Point],
            authority,
            RefusalClass::MissingCapability,
            RESULT_ENCODING_REFUSAL_CODE,
        ),
        (
            vec![Family::Point],
            PropertyState::PerValue(cugeo_geometry_plan::FieldId(2)),
            RefusalClass::UnsupportedMeaning,
            RESULT_ENCODING_MEANING_REFUSAL_CODE,
        ),
    ];
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    for (families, crs, class, code) in cases {
        let catalog = geometry_catalog(&families, crs.clone());
        let mut config = FileQueryConfig::new(catalog);
        config.result_geometry_encoding = ResultGeometryEncoding::GeoArrow;
        let error = plan_file_query("SELECT g, srid FROM t", &config, &AnySource, digest)
            .err()
            .unwrap_or_else(|| panic!("{families:?} {crs:?} is refused"));
        assert_eq!(
            (error.refusal_class(), error.stage(), error.layer()),
            (
                Some(class),
                FileQueryStage::PhysicalLowering,
                RejectionLayer::Planner
            ),
            "{families:?} {crs:?}: {}",
            error.detail()
        );
        assert!(
            error.detail().starts_with(&format!("{code}{{g}}: ")),
            "{}",
            error.detail()
        );
        for encoding in [ResultGeometryEncoding::Auto, ResultGeometryEncoding::Ewkb] {
            config.result_geometry_encoding = encoding;
            if let Err(error) =
                plan_file_query("SELECT g, srid FROM t", &config, &AnySource, digest)
            {
                panic!(
                    "{families:?} {crs:?} under {encoding:?}: {}",
                    error.detail()
                );
            }
        }
    }
}

/// A RESULT geometry field whose `spatial:crs` is per-value plans as EWKB,
/// which carries the SRID in every row, under every encoding but `geoarrow`,
/// whichever relational operators sit between the Read and the RESULT and
/// whether the field is the column itself or computed from it. Each
/// per-value source must stay in the result: a projection that drops it is
/// refused by the binder.
// Tier: every merge.
#[test]
fn a_per_value_crs_result_plans_as_ewkb_through_each_relational_shape() {
    use crate::planning::physical::contract::ResultGeometryEncoding;
    use crate::planning::physical::ir::ColumnarLayout;
    use cugeo_geometry_plan::{DataType, Family, PropertyState};
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let queries = [
        "SELECT g, srid FROM t",
        "SELECT srid, g FROM t",
        "SELECT g, srid AS renamed FROM t",
        "SELECT g, srid, srid AS copy FROM t",
        "SELECT g, srid FROM t WHERE srid > 1",
        "SELECT g, srid FROM t ORDER BY srid",
        "SELECT g, srid FROM t LIMIT 3",
        "SELECT g, srid FROM (SELECT g, srid FROM t) u",
        "SELECT ST_Buffer(g, 1.0) AS b, srid FROM t",
        "SELECT ST_Centroid(g) AS c, srid, ST_Area(g) FROM t",
        "SELECT g, srid, count(*) OVER (PARTITION BY srid) FROM t",
        "SELECT a.g, a.srid, b.srid AS other FROM t a JOIN t b ON a.srid = b.srid",
        "SELECT a.g, a.srid FROM t a LEFT JOIN t b ON a.srid = b.srid",
    ];
    let mut planned = 0;
    for sql in queries {
        for encoding in [
            ResultGeometryEncoding::Ewkb,
            ResultGeometryEncoding::Auto,
            ResultGeometryEncoding::IsoWkb,
        ] {
            let catalog = geometry_catalog(
                &[Family::Point],
                PropertyState::PerValue(cugeo_geometry_plan::FieldId(2)),
            );
            let mut config = FileQueryConfig::new(catalog);
            config.result_geometry_encoding = encoding;
            let plan = plan_file_query(sql, &config, &AnySource, digest)
                .unwrap_or_else(|error| panic!("{sql} under {encoding:?}: {}", error.detail()));
            let result = plan
                .physical()
                .graph()
                .stages()
                .last()
                .expect("a plan has a RESULT stage")
                .output();
            let geometries: Vec<_> = result
                .fields()
                .iter()
                .filter(|field| matches!(field.field().value_type.data, DataType::Geometry(_)))
                .collect();
            assert_eq!(geometries.len(), 1, "{sql} under {encoding:?}");
            assert_eq!(
                geometries[0].layout(),
                ColumnarLayout::GeometrySidecar,
                "{sql} under {encoding:?}"
            );
            planned += 1;
        }
    }
    assert_eq!(planned, queries.len() * 3);
}

/// A relation `t` with a geometry column `g` of `families` at XY and a CRS
/// of `crs`, and an Int32 column `srid` (field 2).
fn geometry_catalog(
    families: &[cugeo_geometry_plan::Family],
    crs: cugeo_geometry_plan::PropertyState,
) -> cugeo_geometry_sql::SqlCatalog {
    use cugeo_geometry_plan::{
        DataType, Field, FieldId, GeometryType, InputSchema, Shape, ValueType,
    };
    let mut geometry = GeometryType::planar(families.iter().copied());
    for property in &mut geometry.properties {
        if property.id == "spatial:crs" {
            property.value = crs.clone();
        }
    }
    let declaration = InputSchema {
        name: "t".into(),
        fields: vec![
            Field {
                id: FieldId(1),
                name: "g".into(),
                value_type: ValueType {
                    data: DataType::Geometry(geometry),
                    nullable: true,
                },
            },
            Field {
                id: FieldId(2),
                name: "srid".into(),
                value_type: ValueType::int32(true),
            },
        ],
        shape: Shape::Relation,
        row_domain: "t-rows".into(),
        active_geometry: None,
        host: None,
    };
    cugeo_geometry_sql::SqlCatalog {
        tables: vec![cugeo_geometry_sql::SqlTable {
            schema: "public".into(),
            name: "t".into(),
            source_types: cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .fields(&declaration.fields),
            declaration,
            plain_relation: true,
            geometry_typmods: Default::default(),
        }],
        ..cugeo_geometry_sql::SqlCatalog::default()
    }
}

/// Collecting a per-value CRS is a missing capability.
// Tier: every merge.
#[test]
fn collect_of_per_value_crs_is_a_missing_capability() {
    use crate::failure::Cause;
    use cugeo_geometry_plan::{DiagnosticCode, Family, FieldId, PropertyState};

    let catalog = geometry_catalog(&[Family::Point], PropertyState::PerValue(FieldId(2)));
    let error = super::compile(
        "SELECT ST_Collect(g) FROM t",
        &catalog,
        &cugeo_geometry_sql::SqlLimits::default(),
    )
    .unwrap_err();
    let Cause::Binder(diagnostic) = error.cause().expect("binder cause") else {
        panic!("expected binder cause")
    };
    assert_eq!(diagnostic.code, DiagnosticCode::UnsupportedConstruct);
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert_eq!(error.layer(), RejectionLayer::Frontend);
    assert_eq!(error.sqlstate(), Some("0A000"));
}

/// A projection that drops a per-value CRS carrier is a missing capability.
// Tier: every merge.
#[test]
fn dropped_per_value_crs_carrier_is_a_missing_capability() {
    use crate::failure::Cause;
    use cugeo_geometry_plan::{DiagnosticCode, Family, FieldId, PropertyState};

    let catalog = geometry_catalog(&[Family::Point], PropertyState::PerValue(FieldId(2)));
    let error = super::compile(
        "SELECT g FROM t",
        &catalog,
        &cugeo_geometry_sql::SqlLimits::default(),
    )
    .unwrap_err();
    let Cause::Binder(diagnostic) = error.cause().expect("binder cause") else {
        panic!("expected binder cause")
    };
    assert_eq!(diagnostic.code, DiagnosticCode::UnsupportedConstruct);
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert_eq!(error.layer(), RejectionLayer::Frontend);
    assert_eq!(error.sqlstate(), Some("0A000"));
}

/// A relation `t` with a NUMERIC column `n` and a Float64 column `x`.
fn numeric_catalog() -> cugeo_geometry_sql::SqlCatalog {
    use cugeo_geometry_plan::{Field, FieldId, InputSchema, Shape, ValueType};
    let declaration = InputSchema {
        name: "t".into(),
        fields: vec![
            Field {
                id: FieldId(1),
                name: "n".into(),
                value_type: ValueType::numeric(true),
            },
            Field {
                id: FieldId(2),
                name: "x".into(),
                value_type: ValueType::float64(true),
            },
        ],
        shape: Shape::Relation,
        row_domain: "t-rows".into(),
        active_geometry: None,
        host: None,
    };
    cugeo_geometry_sql::SqlCatalog {
        tables: vec![cugeo_geometry_sql::SqlTable {
            schema: "public".into(),
            name: "t".into(),
            source_types: cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .fields(&declaration.fields),
            declaration,
            plain_relation: true,
            geometry_typmods: Default::default(),
        }],
        ..cugeo_geometry_sql::SqlCatalog::default()
    }
}

/// The runtime's refusal, in Rust, of an input or route it has no native
/// execution route for, written by hand: a missing capability of the planner
/// layer, whose message starts with the reason code `CapabilityGap` that the
/// table records.
// Tier: every merge.
#[cfg(feature = "cudf-request")]
#[test]
fn a_driver_refusal_takes_its_class_and_reason_code() {
    use super::refusal_classes::DRIVER_REFUSAL_CODE;
    use crate::native_grouped_request::{NativeGroupedRequestError, NativeGroupedRequestRuntime};
    assert_eq!(DRIVER_REFUSAL_CODE, "CapabilityGap");
    let error = FileQueryError::runtime::<NativeGroupedRequestRuntime>(
        FileQueryStage::InputLoad,
        NativeGroupedRequestError::capability_gap("open local file source", "a GeoJSON source"),
    );
    assert_eq!(
        (error.refusal_class(), error.layer(), error.native_status()),
        (
            Some(RefusalClass::MissingCapability),
            RejectionLayer::Planner,
            None
        )
    );
    assert_eq!(
        error.detail(),
        format!("{DRIVER_REFUSAL_CODE}: open local file source failed: a GeoJSON source")
    );
}

/// A local file source of a format no reader reads, or with an option no
/// reader accepts, written by hand: each is a missing capability, and its
/// message starts with the reason code the table records.
// Tier: every merge.
#[cfg(feature = "cudf-request")]
#[test]
fn source_refusals_take_their_class_and_reason_code() {
    use super::refusal_classes::{SOURCE_FORMAT_REFUSAL_CODE, SOURCE_OPTION_REFUSAL_CODE};
    use crate::source::{FileSource, LocalFileCatalog};
    assert_eq!(
        (SOURCE_FORMAT_REFUSAL_CODE, SOURCE_OPTION_REFUSAL_CODE),
        ("UnsupportedFormat", "UnsupportedOption")
    );
    let source = |format: Option<&str>, option: Option<&str>| FileSource {
        path: "input".into(),
        format: format.map(str::to_owned),
        options: option
            .map(|name| (name.to_owned(), serde_json::Value::Null))
            .into_iter()
            .collect(),
    };
    for (described, code) in [
        (source(Some("orc"), None), SOURCE_FORMAT_REFUSAL_CODE),
        (source(None, Some("typo")), SOURCE_OPTION_REFUSAL_CODE),
    ] {
        let error = LocalFileCatalog::new()
            .insert_file_source("public", "input", described)
            .expect_err("the source is refused");
        assert_eq!(
            error.refusal_class(),
            Some(RefusalClass::MissingCapability),
            "{error}"
        );
        assert!(
            error.to_string().starts_with(&format!("{code}: ")),
            "{error}"
        );
    }
}

/// A GeoParquet write whose source geometry column the writer cannot carry,
/// written by hand: M ordinates are unsupported meaning, since GeoParquet 1.1
/// has no M axis; non-planar edges and a crs that is neither omitted, null nor
/// a PROJJSON object are missing capabilities of the writer. Each is refused in
/// the planner layer before any native call, with feature not supported, and
/// its message starts with the reason code the table records. A request naming
/// no source column is invalid, not a refusal.
// Tier: every merge.
#[test]
fn a_geoparquet_write_refusal_takes_its_class_code_and_sqlstate() {
    use super::refusal_classes::{
        GEOPARQUET_WRITE_CRS_REFUSAL_CODE, GEOPARQUET_WRITE_EDGES_REFUSAL_CODE,
        GEOPARQUET_WRITE_MEASURED_REFUSAL_CODE,
    };
    use crate::geoparquet_write::{
        GeoParquetAxes, GeoParquetEdges, GeoParquetSourceColumn, GeoParquetSourceCrs,
        GeoParquetWritePlan, GeoParquetWriteRequest,
    };
    assert_eq!(GEOPARQUET_WRITE_MEASURED_REFUSAL_CODE, "MeasuredAxes");
    assert_eq!(GEOPARQUET_WRITE_EDGES_REFUSAL_CODE, "NonPlanarEdges");
    assert_eq!(GEOPARQUET_WRITE_CRS_REFUSAL_CODE, "UnsupportedCrs");
    let planar_xy = GeoParquetSourceColumn {
        name: "geom".into(),
        binary: true,
        writable: true,
        geometry_encoding: Some("WKB".into()),
        geometry_axes: None,
        edges: None,
        crs: None,
        srid: 0,
    };
    let refused = |column: &GeoParquetSourceColumn, geometry: &str| {
        let request = GeoParquetWriteRequest::new("/in", "/out", geometry);
        let reason = GeoParquetWritePlan::plan(&request, std::slice::from_ref(column))
            .expect_err("the write is refused before it plans");
        FileQueryError::geoparquet_write_plan(&reason)
    };
    let cases = [
        (
            GeoParquetSourceColumn {
                geometry_axes: Some(GeoParquetAxes::Xym),
                ..planar_xy.clone()
            },
            RefusalClass::UnsupportedMeaning,
            GEOPARQUET_WRITE_MEASURED_REFUSAL_CODE,
        ),
        (
            GeoParquetSourceColumn {
                geometry_axes: Some(GeoParquetAxes::Xyzm),
                ..planar_xy.clone()
            },
            RefusalClass::UnsupportedMeaning,
            GEOPARQUET_WRITE_MEASURED_REFUSAL_CODE,
        ),
        (
            GeoParquetSourceColumn {
                edges: Some(GeoParquetEdges::Spherical),
                ..planar_xy.clone()
            },
            RefusalClass::MissingCapability,
            GEOPARQUET_WRITE_EDGES_REFUSAL_CODE,
        ),
        (
            GeoParquetSourceColumn {
                edges: Some(GeoParquetEdges::Other),
                ..planar_xy.clone()
            },
            RefusalClass::MissingCapability,
            GEOPARQUET_WRITE_EDGES_REFUSAL_CODE,
        ),
        (
            GeoParquetSourceColumn {
                crs: Some(GeoParquetSourceCrs::Other),
                ..planar_xy.clone()
            },
            RefusalClass::MissingCapability,
            GEOPARQUET_WRITE_CRS_REFUSAL_CODE,
        ),
    ];
    for (column, class, code) in &cases {
        let error = refused(column, "geom");
        assert_eq!(
            (
                error.stage(),
                error.layer(),
                error.refusal_class(),
                error.sqlstate(),
                error.native_status(),
            ),
            (
                FileQueryStage::PhysicalLowering,
                RejectionLayer::Planner,
                Some(*class),
                Some("0A000"),
                None,
            ),
            "{error}"
        );
        assert!(error.detail().starts_with(&format!("{code}: ")), "{error}");
        let invalid = refused(column, "missing");
        assert_eq!(
            (invalid.refusal_class(), invalid.sqlstate()),
            (None, None),
            "{invalid}"
        );
    }
}

/// Each refusal class's record name and SQLSTATE, written by hand:
/// PostgreSQL's feature not supported for both meaning and capability, program
/// limit exceeded for a configured limit and insufficient resources when a
/// smaller unit of work may fit.
// Tier: every merge.
#[test]
fn each_refusal_class_takes_its_name_and_sqlstate() {
    for (class, name, sqlstate, exhausted_sqlstate) in [
        (
            RefusalClass::UnsupportedMeaning,
            "unsupported_meaning",
            "0A000",
            "0A000",
        ),
        (
            RefusalClass::MissingCapability,
            "missing_capability",
            "0A000",
            "0A000",
        ),
        (
            RefusalClass::ResourceLimit,
            "resource_limit",
            "54000",
            "53000",
        ),
    ] {
        assert_eq!(class.as_str(), name);
        assert_eq!(class.sqlstate(false), sqlstate, "{name}");
        assert_eq!(class.sqlstate(true), exhausted_sqlstate, "{name}");
    }
}

/// Every native failure status takes the refusal class, SQLSTATE and
/// exhaustion of `tests/support/native_status_expectations.rs`; a status added
/// to `cugeo/geometry/cudf/api.h` fails until it has a row there.
// Tier: every merge.
#[test]
fn each_native_status_takes_its_expected_class_sqlstate_and_exhaustion() {
    let failures: Vec<_> = CUGEO_GEOMETRY_CUDF_STATUSES
        .iter()
        .filter(|&&(name, _)| name != "CUGEO_GEOMETRY_CUDF_SUCCESS")
        .collect();
    assert_eq!(failures.len(), native_status_expectations::EXPECTED.len());
    for &&(name, status) in &failures {
        let expected = native_status_expectations::expected(name);
        let class = RefusalClass::of_native_status(status);
        let sqlstate = cugeo_geometry_cudf_status_sqlstate(status).or_else(|| {
            class.map(|class| class.sqlstate(cugeo_geometry_cudf_status_exhausts_resources(status)))
        });
        assert_eq!(
            (
                class.map(RefusalClass::as_str),
                sqlstate,
                cugeo_geometry_cudf_status_exhausts_resources(status),
                cugeo_geometry_cudf_status_exhausts_host_memory(status),
            ),
            (
                expected.refusal,
                expected.sqlstate,
                expected.exhausts_resources,
                expected.exhausts_host_memory,
            ),
            "{name}"
        );
    }
}

/// The stage oracle's cases expected as the native status `status`, each
/// with the SQLSTATE PostgreSQL raised for it
/// (`backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc`).
fn stage_oracle_sqlstates(status: &str) -> Vec<(&'static str, &'static str)> {
    let stage =
        include_str!("../../../../backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc");
    // A case's own status precedes `ordered`; its later reference status must not match.
    let entries = [true, false].map(|ordered| format!(", \"{status}\", {ordered}, "));
    stage
        .lines()
        .filter(|line| {
            line.starts_with("  {\"") && entries.iter().any(|entry| line.contains(entry.as_str()))
        })
        .map(|line| {
            let name = line.split('"').nth(1).unwrap();
            let comment = format!("// {name}: SQLSTATE ");
            let recorded = stage
                .lines()
                .find_map(|other| other.strip_prefix(comment.as_str()))
                .unwrap_or_else(|| panic!("{name}: the stage oracle records no SQLSTATE"));
            (name, recorded)
        })
        .collect()
}

// SQLSTATE expectations come from the captured SRID and stage-oracle receipts.
// Tier: every merge.
#[test]
fn srid_errors_take_the_sqlstate_postgis_raises() {
    use crate::data::c_abi::{CUGEO_GEOMETRY_CUDF_MIXED_SRID, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH};
    let oracle =
        include_str!("../../../../tests/fixtures/srid_mismatch_oracle/srid_mismatch_oracle.inc");
    let decode = oracle
        .split("kOperandCases[]")
        .next()
        .expect("the SRID oracle has a decode corpus");
    let mut raised = 0;
    for line in decode.lines().filter(|line| line.starts_with("    {\"")) {
        let fields: Vec<&str> = line.split(", ").collect();
        let sqlstate = fields[3];
        if sqlstate != "nullptr" {
            assert_eq!(
                Some(sqlstate.trim_matches('"')),
                cugeo_geometry_cudf_status_sqlstate(CUGEO_GEOMETRY_CUDF_SRID_MISMATCH),
                "{line}"
            );
            raised += 1;
        }
    }
    assert!(raised > 0, "the SRID oracle holds no PostGIS error");

    let mixed = stage_oracle_sqlstates("CUGEO_GEOMETRY_CUDF_MIXED_SRID");
    assert!(
        !mixed.is_empty(),
        "the stage oracle holds no mixed-SRID case"
    );
    for (name, recorded) in mixed {
        assert_eq!(
            Some(recorded),
            cugeo_geometry_cudf_status_sqlstate(CUGEO_GEOMETRY_CUDF_MIXED_SRID),
            "{name}"
        );
    }
}

// Error SQLSTATEs come from the stage and geometry-functions captures.
// Tier: every merge.
#[test]
fn postgis_value_errors_take_the_sqlstate_postgis_raises() {
    use crate::data::c_abi::{
        cugeo_geometry_cudf_status_name, CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS,
        CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE,
    };
    let negative = stage_oracle_sqlstates("CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS");
    assert!(
        !negative.is_empty(),
        "the stage oracle holds no negative-radius case"
    );
    for (name, recorded) in negative {
        assert_eq!(
            Some(recorded),
            cugeo_geometry_cudf_status_sqlstate(CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS),
            "{name}"
        );
    }

    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/geometry-functions/manifest.json"
    ))
    .unwrap();
    let mut checked = [0; 2];
    for case in manifest["cases"].as_array().unwrap() {
        let error = &case["error"];
        for (count, status) in checked.iter_mut().zip([
            CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS,
            CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE,
        ]) {
            if error["code"].as_str() != cugeo_geometry_cudf_status_name(status) {
                continue;
            }
            assert_eq!(
                error["postgresql"]["sqlstate"].as_str(),
                cugeo_geometry_cudf_status_sqlstate(status),
                "{}",
                case["name"]
            );
            *count += 1;
        }
    }
    assert!(
        checked.iter().all(|&count| count > 0),
        "the geometry-functions fixture holds no case of a status: {checked:?}"
    );
}

// Tier: every merge. Column ordinates keep constructors out of constant folding.
#[test]
fn column_constructors_plan_past_physical_lowering() {
    let config = FileQueryConfig::new(numeric_catalog());
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    for sql in [
        "SELECT ST_MakePoint(x, x) FROM t",
        "SELECT ST_MakeEnvelope(x, x, x, x) FROM t",
    ] {
        if let Err(error) = plan_file_query(sql, &config, &AnySource, digest) {
            panic!("{sql}: {error}");
        }
    }
}

// Tier: every merge. A value signature limit is a planner resource refusal.
#[test]
fn a_signature_value_limit_is_a_public_resource_refusal() {
    let mut config = FileQueryConfig::new(numeric_catalog());
    config.capability_limits = crate::planning::physical::capability::CapabilityLimits::try_new(
        256, 16_384, 1, 1024, 1_000_000,
    )
    .unwrap();
    let error = plan_file_query(
        "SELECT x FROM t",
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .err()
    .expect("a field's input and output exceed a signature limit of one");
    assert_eq!(error.stage(), FileQueryStage::PhysicalLowering);
    assert_eq!(error.refusal_class(), Some(RefusalClass::ResourceLimit));
    assert!(!error.exhausts_resources());
}

// Tier: every merge. Arithmetic body errors are retained for runtime demand.
#[test]
fn constant_float8_body_errors_compile_for_runtime_demand() {
    for expression in [
        "1.7e308::float8 + 1.7e308::float8",
        "1e-300::float8 / 1e300::float8",
        "1::float8 / 0::float8",
    ] {
        for condition in ["", " WHERE FALSE"] {
            let sql = format!("SELECT {expression}{condition}");
            let outcome = cugeo_geometry_sql::compile(
                &sql,
                &cugeo_geometry_sql::SqlCatalog::default(),
                &cugeo_geometry_sql::SqlLimits::default(),
            );
            assert!(
                matches!(outcome, cugeo_geometry_sql::CompileOutcome::Compiled(_)),
                "{sql}: {outcome:?}"
            );
        }
    }
}

// Tier: every merge. The node budget is a configured compiler resource limit.
#[test]
fn a_configured_compiler_limit_is_a_resource_refusal() {
    let mut config = FileQueryConfig::new(cugeo_geometry_sql::SqlCatalog::default());
    config.sql_limits.compiler.nodes = 0;
    let error = plan_file_query(
        "SELECT 1",
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0; 32] },
    )
    .err()
    .expect("the plan exceeds the configured node budget");
    assert_eq!(error.sql_code(), Some(SqlCode::LimitExceeded));
    assert_eq!(error.refusal_class(), Some(RefusalClass::ResourceLimit));
    assert_eq!(error.stage(), FileQueryStage::SqlCompilation);
    assert_eq!(error.layer(), RejectionLayer::Frontend);
}

#[test]
fn sql_handoff_retains_the_complete_deciding_cause_and_coarse_context() {
    use crate::failure::{Cause, DecidingFields, Outcome};
    use cugeo_geometry_plan::{Axes, DataType, DiagnosticCode, ValueType};
    let mut catalog = q2_catalog();
    let field = &mut catalog.tables[0].declaration.fields[0];
    let mut geometry = ValueType::geometry([cugeo_geometry_plan::Family::Polygon], true);
    let DataType::Geometry(properties) = &mut geometry.data else {
        unreachable!()
    };
    properties.axes = [Axes::XYZ].into();
    field.value_type = geometry;
    let id = field.id;
    let name = field.name.clone();
    catalog.tables[0].source_types.insert(
        id,
        cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    );
    let sql = format!("SELECT ST_Area({name}) FROM {}", catalog.tables[0].name);
    let error =
        super::compile(&sql, &catalog, &cugeo_geometry_sql::SqlLimits::default()).unwrap_err();
    let Cause::Binder(diagnostic) = error.cause().unwrap() else {
        panic!("SQL lost binder cause")
    };
    assert_eq!(diagnostic.code, DiagnosticCode::UnsupportedSemanticProperty);
    assert_eq!(error.sql_code(), Some(SqlCode::Unsupported));
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert_eq!(error.layer(), RejectionLayer::Frontend);
    assert_eq!(error.sqlstate(), Some("0A000"));
    assert_eq!(error.binding_diagnostic(), Some(diagnostic));
    let schema = cugeo_geometry_plan::SchemaSnapshot {
        inputs: catalog
            .tables
            .iter()
            .map(|table| table.declaration.clone())
            .collect(),
        ..Default::default()
    };
    let limits = cugeo_geometry_plan::CompilerLimits::default();
    let mut builder = crate::engine::EngineBuilder::new(&schema, &catalog.semantics, &limits);
    let input = builder.read(&catalog.tables[0].declaration.name).unwrap();
    let handle = builder
        .source_field(&input, schema.inputs[0].fields[0].id)
        .unwrap();
    let expression = builder.field(&handle).unwrap();
    let area = builder
        .call(
            cugeo_geometry_plan::catalog::Operation::Area,
            &[&expression],
        )
        .unwrap();
    let root = builder.project(&input, &[("area", &area)]).unwrap();
    let cugeo_geometry_plan::BindingOutcome::Invalid { diagnostics } = builder.bind(&root).unwrap()
    else {
        panic!("XYZ area must retain its binder capability diagnostic")
    };
    let direct = Cause::from(diagnostics.into_iter().next().unwrap());
    assert_eq!(direct.code(), diagnostic.code.to_string());
    assert_eq!(direct.origin(), "binder");
    assert_eq!(
        direct.outcome(),
        Outcome::Refusal(RefusalClass::MissingCapability)
    );
    let fields = serde_json::to_value(DecidingFields::of(error.cause())).unwrap();
    assert_eq!(
        fields["deciding_source"]["adapter"],
        "spatial-sql/postgresql17"
    );
    assert_eq!(
        fields["deciding_source"]["location"],
        format!("byte:{}", sql.find("ST_Area").unwrap())
    );
    let record =
        crate::query_cli::CliFailure::Run(crate::query_cli::LocalFileQueryError::Failed(error))
            .record();
    for (key, value) in fields.as_object().unwrap() {
        assert_eq!(&record[key], value);
    }
}

// Tier: every merge.
#[test]
fn sql_under_another_registered_profile_is_an_unsupported_meaning() {
    use cugeo_geometry_plan::{catalog::Profile, SemanticEnvironment};
    let catalog = cugeo_geometry_sql::SqlCatalog {
        semantics: SemanticEnvironment::under(Profile::Presto),
        ..cugeo_geometry_sql::SqlCatalog::default()
    };
    for sql in [
        "SELECT ST_Area(NULL::geometry)",
        "SELECT lag(ST_Area(NULL::geometry), NULL) OVER ()",
    ] {
        let error =
            super::compile(sql, &catalog, &cugeo_geometry_sql::SqlLimits::default()).unwrap_err();
        assert_eq!(error.cause(), None, "{sql}");
        assert_eq!(error.sql_code(), Some(SqlCode::Unsupported), "{sql}");
        assert_eq!(
            error.refusal_class(),
            Some(RefusalClass::UnsupportedMeaning),
            "{sql}"
        );
        assert_eq!(error.layer(), RejectionLayer::Frontend, "{sql}");
    }
}

#[test]
fn sql_retains_real_scalar_causes_and_common_classification() {
    use crate::failure::Cause;
    use cugeo_geometry_plan::arithmetic::{
        DecimalConstructionError as Decimal, OperandCoercionCode,
    };
    for (sql, expected_class) in [
        ("SELECT 1e38", Some(RefusalClass::UnsupportedMeaning)),
        ("SELECT true = 1", None),
    ] {
        let cugeo_geometry_sql::CompileOutcome::Invalid(diagnostic) = cugeo_geometry_sql::compile(
            sql,
            &cugeo_geometry_sql::SqlCatalog::default(),
            &cugeo_geometry_sql::SqlLimits::default(),
        ) else {
            panic!("{sql}: expected policy rejection")
        };
        assert!(diagnostic.binder.is_none(), "{sql}");
        let cause = if let Some(decimal) = diagnostic.decimal {
            assert_eq!(decimal, Decimal::PrecisionOrScaleOutOfBounds);
            Cause::from(decimal)
        } else {
            let error = diagnostic.coercion.as_deref().unwrap();
            assert_eq!(error.code, OperandCoercionCode::TypeMismatch);
            Cause::from(error.clone())
        };
        let error = FileQueryError::sql(diagnostic);
        assert_eq!(error.cause(), Some(&cause));
        assert_eq!(error.refusal_class(), expected_class);
        assert_eq!(error.stage(), FileQueryStage::SqlCompilation);
        assert_eq!(error.sqlstate(), expected_class.map(|_| "0A000"), "{sql}");
    }
    let cugeo_geometry_sql::CompileOutcome::Invalid(diagnostic) = cugeo_geometry_sql::compile(
        "SELECT true < false",
        &cugeo_geometry_sql::SqlCatalog::default(),
        &cugeo_geometry_sql::SqlLimits::default(),
    ) else {
        panic!("expected capability refusal")
    };
    assert_eq!(diagnostic.code, SqlCode::UnadmittedFunction);
    assert!(
        diagnostic.binder.is_none()
            && diagnostic.decimal.is_none()
            && diagnostic.coercion.is_none()
    );
    let error = FileQueryError::sql(diagnostic);
    assert_eq!(error.sql_code(), Some(SqlCode::UnadmittedFunction));
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert!(error.cause().is_none());
    assert_eq!(error.stage(), FileQueryStage::SqlCompilation);
    assert_eq!(error.sqlstate(), Some("0A000"));
}

/// Numeric text PostgreSQL rejects (`'x'`, 22P02) is invalid input, not a
/// refusal; numeric text outside the admitted literal subset (`'NaN'`, an
/// exponent past 1000) is an unsupported-meaning refusal. Neither carries a
/// constructor cause.
#[test]
fn sql_lexical_rejections_do_not_fabricate_constructor_causes() {
    for (sql, code, class, sqlstate) in [
        (
            "SELECT 'x'::numeric",
            SqlCode::InvalidTextRepresentation,
            None,
            Some("22P02"),
        ),
        (
            "SELECT 'NaN'::numeric",
            SqlCode::Unsupported,
            Some(RefusalClass::UnsupportedMeaning),
            Some("0A000"),
        ),
        (
            "SELECT 0e1001",
            SqlCode::Unsupported,
            Some(RefusalClass::UnsupportedMeaning),
            Some("0A000"),
        ),
    ] {
        let cugeo_geometry_sql::CompileOutcome::Invalid(diagnostic) = cugeo_geometry_sql::compile(
            sql,
            &cugeo_geometry_sql::SqlCatalog::default(),
            &cugeo_geometry_sql::SqlLimits::default(),
        ) else {
            panic!("{sql}: bounded SQL lexical rejection")
        };
        assert_eq!(diagnostic.code, code, "{sql}");
        assert!(
            diagnostic.binder.is_none()
                && diagnostic.decimal.is_none()
                && diagnostic.coercion.is_none(),
            "{sql}: {diagnostic:?}"
        );
        let error = FileQueryError::sql(diagnostic);
        assert!(error.cause().is_none());
        assert_eq!(error.refusal_class(), class, "{sql}");
        assert_eq!(error.sqlstate(), sqlstate, "{sql}");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn both_native_parameter_carriers_preserve_encoding_status() {
    use super::{FileQueryRuntime, ParameterBinding, ParameterValue, StreamedExecutionError};
    use crate::{
        data::c_abi::{
            CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
            CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        },
        native_grouped_request::{
            NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
        },
        source::LocalFileCatalog,
    };
    let library =
        std::path::PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live runner binds the source-matched public native image.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
    let mut files = LocalFileCatalog::new();
    files
        .insert_file(
            "qa",
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/qual-order/qa.parquet"),
        )
        .unwrap();
    let discovery = runtime
        .discover_local_file_catalog(
            super::sql_source_assignments(&files).unwrap(),
            Default::default(),
        )
        .unwrap();
    let (catalog, _) = super::install_sql_sources(&discovery, Default::default()).unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config
        .sql_catalog
        .parameter_types
        .insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int4"));
    let check = |error| {
        let error = FileQueryError::runtime::<NativeGroupedRequestRuntime>(
            FileQueryStage::Execution,
            error,
        );
        assert_eq!(error.stage(), FileQueryStage::Execution);
        assert_eq!(error.layer(), RejectionLayer::Native);
        assert_eq!(error.refusal_class(), None);
        assert_eq!(error.sqlstate(), None);
        error.native_status().expect("structured native status")
    };
    let mut observed = Vec::new();
    let mut expected = Vec::new();
    for nullable in [true, false] {
        config
            .sql_catalog
            .parameters
            .insert(1, cugeo_geometry_plan::ValueType::int32(nullable));
        let planned = plan_file_query(
            "SELECT id, $1, ST_X(ST_GeomFromWKB(geom)) FROM qa",
            &config,
            discovery.bound_catalog(),
            runtime.complete_backend_digest(),
        )
        .unwrap();
        let binding = &planned.inputs.delivered[0];
        let mut context = runtime.create_context(config.request_limits).unwrap();
        let mut program = runtime
            .compile_program(&mut context, planned.physical(), planned.descriptor())
            .unwrap();
        let valid = ParameterBinding {
            name: "1".into(),
            value_type: cugeo_geometry_plan::ValueType::int32(nullable),
            value: Some(ParameterValue::Int32(17)),
        };
        let wrong_null = ParameterBinding {
            value_type: cugeo_geometry_plan::ValueType::int32(!nullable),
            value: None,
            ..valid.clone()
        };
        let cases = [
            (
                "wrong variant",
                vec![ParameterBinding {
                    value: Some(ParameterValue::Int64(17)),
                    ..valid.clone()
                }],
                Some(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH),
            ),
            (
                "wrong metadata NULL",
                vec![wrong_null.clone()],
                Some(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH),
            ),
            (
                "duplicate NULL",
                vec![wrong_null.clone(), wrong_null],
                Some(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD),
            ),
            (
                "matching NULL",
                vec![ParameterBinding {
                    value: None,
                    ..valid.clone()
                }],
                (!nullable).then_some(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH),
            ),
            (
                "unused NULL",
                vec![
                    valid.clone(),
                    ParameterBinding {
                        name: "unused".into(),
                        value_type: cugeo_geometry_plan::ValueType::int32(false),
                        value: None,
                    },
                ],
                Some(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH),
            ),
            (
                "missing",
                vec![],
                Some(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH),
            ),
            (
                "duplicate",
                vec![valid.clone(), valid.clone()],
                Some(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD),
            ),
            ("valid", vec![valid], None),
        ];
        let table = runtime
            .load_projected(
                &mut context,
                &mut program,
                &binding.source,
                &binding.projection,
            )
            .unwrap()
            .into_table();
        let mut tables = [table];
        std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "1");
        let chunks = runtime
            .plan_streamed_scan(
                &mut context,
                &mut program,
                &binding.source,
                &binding.projection,
                &[],
            )
            .unwrap()
            .unwrap();
        assert!(
            chunks.len() > 1,
            "carrier control requires a real split scan"
        );
        for (name, parameters, want) in cases {
            for streamed in [false, true] {
                let outcome = if streamed {
                    let first = runtime
                        .load_projected_rows(
                            &mut context,
                            &mut program,
                            &binding.source,
                            &binding.projection,
                            chunks[0],
                        )
                        .unwrap()
                        .into_table();
                    runtime
                        .execute_streamed(
                            &mut context,
                            &mut program,
                            &parameters,
                            &mut [],
                            first,
                            &binding.source,
                            &binding.projection,
                            &chunks,
                        )
                        .map_err(|error| match error {
                            StreamedExecutionError::Execution(error) => error,
                            StreamedExecutionError::InputLoad(error) => {
                                panic!("valid scan setup failed: {error}")
                            }
                        })
                } else {
                    runtime.execute(&mut context, &mut program, &parameters, &mut tables)
                };
                let actual = match outcome {
                    Err(error) => Some(check(error)),
                    Ok(mut result) => {
                        if want.is_none() {
                            let host = runtime
                                .export_host(
                                    &mut result,
                                    &planned.physical().graph().result().fields,
                                )
                                .unwrap();
                            assert!(
                                host.row_count() > 0,
                                "valid parameter execution compared no rows"
                            );
                            let column = &host.columns()[1];
                            for row in 0..host.row_count() as usize {
                                let present = column.validity().is_none_or(|mask| mask[row] != 0);
                                match &parameters[0].value {
                                    None => assert!(!present),
                                    Some(ParameterValue::Int32(value)) => {
                                        assert!(present);
                                        let crate::data::HostColumnValues::Int32(values) =
                                            column.values()
                                        else {
                                            panic!("Int32 parameter result")
                                        };
                                        assert_eq!(values[row], *value);
                                    }
                                    _ => unreachable!(),
                                }
                            }
                        }
                        runtime.release_result(result);
                        None
                    }
                };
                let label = format!("nullable={nullable} {name} streamed={streamed}");
                eprintln!(
                    "direct_parameter_status {}",
                    serde_json::json!({"case": name, "nullable": nullable, "streamed": streamed, "actual": actual, "expected": want})
                );
                observed.push((label.clone(), actual));
                expected.push((label, want));
            }
        }
        for table in tables {
            runtime.release_table(table);
        }
        std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
        runtime.release_program(program);
        runtime.release_context(context);
    }
    assert_eq!(observed, expected);
}

/// A relation with no columns plans as `SELECT FROM t` does, with no result
/// field, whether the SQL writes `*` over it or not, and whether its rows come
/// from a table or from the unit relation of a statement with no FROM item.
// Tier: every merge.
#[test]
fn a_star_over_zero_columns_plans_with_no_result_field() {
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let planned = [
        "SELECT FROM t",
        "SELECT * FROM (SELECT FROM t) z",
        "SELECT z.* FROM (SELECT FROM t WHERE x > 1) z",
        "WITH c AS (SELECT FROM t) SELECT * FROM c",
        "SELECT * FROM (SELECT) z",
        "SELECT",
    ];
    for sql in planned {
        let config = FileQueryConfig::new(numeric_catalog());
        let plan = plan_file_query(sql, &config, &AnySource, digest)
            .unwrap_or_else(|error| panic!("{sql}: {}", error.detail()));
        let result = plan
            .physical()
            .graph()
            .stages()
            .last()
            .expect("a plan has a RESULT stage")
            .output();
        assert!(result.fields().is_empty(), "{sql}");
    }
}
