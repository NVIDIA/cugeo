// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::{
        validate_program_metadata, CugeoGeometryCudfDigest256, CugeoGeometryCudfOwnedProgramDesc,
        CugeoGeometryCudfProgramMetadata, CugeoGeometryCudfProgramOperation,
        CugeoGeometryCudfSemanticRecord, CugeoGeometryCudfStatusCode,
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        CUGEO_GEOMETRY_CUDF_OP_FIELD, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT,
        CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL,
        CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL, CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE,
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
    },
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity, NullContract, OperatorContract},
        contract::{derive_required_capabilities, ContractTarget},
        ir::PhysicalLimits,
        lower,
    },
};
use cugeo_geometry_plan::{CanonicalPlan, Family, TimeUnit, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const Q1: &str = include_str!("../fixtures/spatialbench-q1/q1.sql");
const Q3: &str = include_str!("../fixtures/spatialbench-q3/q3.sql");
const Q6: &str = include_str!("../fixtures/spatialbench-q6/q6.sql");
const RENAMED_Q1: &str = r#"
SELECT j.journey_id,
       ST_X(ST_GeomFromWKB(j.origin_wkb)) AS longitude,
       ST_Y(ST_GeomFromWKB(j.origin_wkb)) AS latitude,
       ST_Distance(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromText('POINT (7 8)')) AS separation
FROM journey j
WHERE ST_DWithin(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromText('POINT (7 8)'), 2.0)
ORDER BY separation ASC, j.journey_id ASC
LIMIT 7
"#;
const RENAMED_Q3: &str = r#"
SELECT DATE_TRUNC('month', j.started_at) AS month_bucket, COUNT(j.journey_id) AS journeys
FROM journey j
WHERE ST_DWithin(ST_GeomFromWKB(j.origin_wkb),
                 ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 0))'), 1.0)
GROUP BY month_bucket
ORDER BY month_bucket ASC
"#;
const RENAMED_Q6: &str = r#"
SELECT r.region_id
FROM region r
WHERE ST_Intersects(ST_GeomFromText('POLYGON((0 0, 3 0, 3 3, 0 0))'),
                    ST_GeomFromWKB(r.area_wkb))
"#;

fn source(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new(
        "public",
        name,
        format!("local:{name}"),
        format!("local:{name}:rows"),
        columns,
        source_types,
    )
}

fn trip() -> SqlRelationSchema {
    source(
        "trip",
        [
            SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
            SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
            SqlColumnSchema::new(
                "t_pickuptime",
                ValueType::timestamp(TimeUnit::Millisecond, false),
            ),
            SqlColumnSchema::new(
                "t_dropofftime",
                ValueType::timestamp(TimeUnit::Millisecond, false),
            ),
            SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
            SqlColumnSchema::new("t_fare", ValueType::decimal(15, 5, false)),
        ],
    )
}

fn zone() -> SqlRelationSchema {
    source(
        "zone",
        [
            SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
            SqlColumnSchema::new("z_name", ValueType::text(false)),
            SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
        ],
    )
}

fn compile_query(sql: &str, include_zone: bool) -> cugeo_geometry_sql::CompiledSql {
    let mut relations = vec![trip()];
    if include_zone {
        relations.push(zone());
    }
    compile_with_relations(sql, relations)
}

fn compile_with_relations(
    sql: &str,
    relations: impl IntoIterator<Item = SqlRelationSchema>,
) -> cugeo_geometry_sql::CompiledSql {
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    match compile(sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("catalog query must compile: {other:?}"),
    }
}

fn implementation_for(plan: &CanonicalPlan) -> ImplementationIdentity {
    let limits = CapabilityLimits::default();
    ImplementationIdentity::try_new(
        "catalog-fixture",
        "physical-contracts",
        1,
        "81".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "82".repeat(32))]),
        limits,
    )
    .unwrap()
}

fn lower_descriptor(
    sql: &str,
    include_zone: bool,
) -> (
    cugeo_geometry_sql::CompiledSql,
    CugeoGeometryCudfOwnedProgramDesc,
) {
    let compiled = compile_query(sql, include_zone);
    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).unwrap();
    physical.verify(&compiled.plan).unwrap();
    let descriptor = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &compiled.plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [0x83; 32] },
    )
    .unwrap();
    (compiled, descriptor)
}

fn lower_with_relations(
    sql: &str,
    relations: impl IntoIterator<Item = SqlRelationSchema>,
) -> (
    cugeo_geometry_sql::CompiledSql,
    CugeoGeometryCudfOwnedProgramDesc,
) {
    let compiled = compile_with_relations(sql, relations);
    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).unwrap();
    physical.verify(&compiled.plan).unwrap();
    let descriptor = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &compiled.plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [0x84; 32] },
    )
    .unwrap();
    (compiled, descriptor)
}

fn scalar_contracts(plan: &CanonicalPlan) -> Vec<(String, String, NullContract, Vec<ValueType>)> {
    let required = derive_required_capabilities(
        plan,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    required
        .requirements()
        .iter()
        .filter_map(|requirement| match requirement.contract().operation() {
            OperatorContract::ScalarCall {
                operation,
                overload,
                ..
            } => Some((
                operation.operation().id().to_owned(),
                overload.clone(),
                requirement.contract().nulls(),
                requirement
                    .contract()
                    .outputs()
                    .iter()
                    .map(|value| value.value_type().clone())
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

fn value_type_digest(value: &ValueType) -> (CugeoGeometryCudfDigest256, Vec<u8>) {
    #[derive(Serialize)]
    struct Envelope<'a> {
        domain: &'static str,
        value: &'a ValueType,
    }

    let mut hash = Sha256::new();
    serde_json::to_writer(
        &mut hash,
        &Envelope {
            domain: "spatial-execution/value-type",
            value,
        },
    )
    .unwrap();
    let bytes: [u8; 32] = hash.finalize().into();
    (
        CugeoGeometryCudfDigest256 { bytes },
        bytes
            .iter()
            .flat_map(|byte| format!("{byte:02x}").into_bytes())
            .collect(),
    )
}

fn validate_mutated(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    operations: &[CugeoGeometryCudfProgramOperation],
    names: &[&[u8]],
    semantics: &[CugeoGeometryCudfSemanticRecord],
    semantic_text0: &[&[u8]],
) -> Result<(), cugeo_geometry_execution::data::c_abi::CAbiError> {
    let mut descriptor = owned.descriptor();
    descriptor.operations = operations.as_ptr();
    descriptor.semantics = semantics.as_ptr();
    validate_program_metadata(
        &descriptor,
        CugeoGeometryCudfProgramMetadata {
            stages: owned.stages(),
            stage_inputs: owned.stage_inputs(),
            boundaries: owned.boundaries(),
            fields: owned.fields(),
            field_names: &owned.field_name_bytes(),
            operations,
            references: owned.references(),
            semantic_names: names,
            semantic_details: &owned.operation_detail_bytes(),
            semantics,
            semantic_text0,
            semantic_text1: &owned.semantic_text1_bytes(),
            demands: owned.demands(),
        },
    )
}

#[test]
fn q1_q3_q6_lower_with_exact_strict_scalar_contracts() {
    let (q1, q1_desc) = lower_descriptor(Q1, false);
    let q1_contracts = scalar_contracts(&q1.plan);
    for (name, overload, output) in [
        (
            "spatial:distance",
            "geometry_geometry",
            ValueType::float64(true),
        ),
        ("spatial:x", "point_geometry", ValueType::float64(true)),
        ("spatial:y", "point_geometry", ValueType::float64(true)),
    ] {
        assert!(q1_contracts.iter().any(|contract| {
            contract.0 == name
                && contract.1 == overload
                && contract.2 == NullContract::CanonicalStrict
                && contract.3 == [output.clone()]
        }));
    }

    let (q3, q3_desc) = lower_descriptor(Q3, false);
    assert!(scalar_contracts(&q3.plan).iter().any(|contract| {
        contract.0 == "core:date_trunc"
            && contract.1 == "text_timestamp"
            && contract.2 == NullContract::CanonicalStrict
            && contract.3 == [ValueType::timestamp(TimeUnit::Microsecond, false)]
    }));

    // The generated physical descriptor intentionally keeps Field operations
    // semantically empty. Native admission must derive the timestamp contract
    // from the validated scalar-call value input, which whole-program
    // validation has tied to the source-field declaration.
    let date_trunc = q3_desc
        .operation_name_bytes()
        .iter()
        .position(|name| *name == b"core:date_trunc")
        .unwrap();
    let call = &q3_desc.operations()[date_trunc];
    let references = &q3_desc.references()
        [call.reference_offset as usize..(call.reference_offset + call.reference_count) as usize];
    assert_eq!(references.len(), 2);
    let timestamp_field = q3_desc
        .operations()
        .iter()
        .find(|operation| operation.subject_id == references[1].id)
        .unwrap();
    assert_eq!(timestamp_field.operation_kind, CUGEO_GEOMETRY_CUDF_OP_FIELD);
    assert_eq!(
        timestamp_field.semantic_kind,
        CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE
    );
    assert_eq!(timestamp_field.logical_type, 0);
    assert_eq!(
        timestamp_field.time_unit,
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE
    );
    assert_eq!(
        timestamp_field.timestamp_adjusted_to_utc,
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE
    );
    assert_eq!(timestamp_field.nullable, 0);

    let records = &q3_desc.semantics()
        [call.semantic_offset as usize..(call.semantic_offset + call.semantic_count) as usize];
    assert_eq!(records.len(), 4);
    let timestamp_input = &records[2];
    assert_eq!(timestamp_input.kind, CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT);
    assert_eq!(timestamp_input.arguments[0], 1);
    assert_eq!(
        timestamp_input.arguments[1],
        u64::from(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP)
    );
    assert_eq!(timestamp_input.arguments[3], 2); // CUDA residency
    assert_eq!(
        timestamp_input.arguments[4],
        u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH)
    );
    assert_eq!(
        timestamp_input.arguments[7],
        u64::from(CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND)
            | (u64::from(CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE) << 32)
    );
    let source_field = q3_desc
        .fields()
        .iter()
        .find(|field| {
            field.field_id == timestamp_field.input0 as u32
                && field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
                && field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
        })
        .expect("generated Q3 timestamp source field");
    assert_eq!(
        timestamp_input.arguments[2],
        u64::from(source_field.nullable)
    );
    assert_eq!(
        timestamp_input.arguments[7],
        u64::from(source_field.time_unit)
            | (u64::from(source_field.timestamp_adjusted_to_utc) << 32)
    );

    let (_, q6_desc) = lower_descriptor(Q6, true);
    let geometry_literals = [&q1_desc, &q3_desc, &q6_desc]
        .into_iter()
        .flat_map(|descriptor| {
            descriptor
                .operations()
                .iter()
                .zip(descriptor.operation_name_bytes())
                .zip(descriptor.operation_detail_bytes())
                .filter(|((operation, _), _)| {
                    operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
                        && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                })
                .map(|((operation, name), detail)| (operation, name, detail))
        })
        .collect::<Vec<_>>();
    assert_eq!(geometry_literals.len(), 4);
    assert!(geometry_literals.iter().any(|(_, name, detail)| {
        name.starts_with(b"POINT") && *detail == b"geometry_wkt_point_xy_srid_0"
    }));
    assert_eq!(
        geometry_literals
            .iter()
            .filter(|(_, name, detail)| {
                name.starts_with(b"POLYGON") && *detail == b"geometry_wkt_polygon_xy_srid_0"
            })
            .count(),
        2
    );
    assert!(geometry_literals.iter().all(|(operation, _, _)| {
        operation.nullable == 0 && operation.value_valid == 1 && operation.value_bits == 0
    }));

    let call_types = [&q1_desc, &q3_desc]
        .into_iter()
        .flat_map(|descriptor| descriptor.operations())
        .filter(|operation| operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL)
        .map(|operation| (operation.logical_type, operation.time_unit))
        .collect::<Vec<_>>();
    assert!(call_types
        .iter()
        .any(|(kind, _)| *kind == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64));
    assert!(call_types
        .iter()
        .any(|(kind, unit)| { *kind == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP && *unit != 0 }));
}

#[test]
fn renamed_catalog_queries_use_the_same_physical_contracts() {
    let journey = source(
        "journey",
        [
            SqlColumnSchema::new("journey_id", ValueType::int64(false)),
            SqlColumnSchema::new("origin_wkb", ValueType::binary(false)),
            SqlColumnSchema::new(
                "started_at",
                ValueType::timestamp(TimeUnit::Millisecond, false),
            ),
        ],
    );
    let region = source(
        "region",
        [
            SqlColumnSchema::new("region_id", ValueType::int64(false)),
            SqlColumnSchema::new("area_wkb", ValueType::binary(false)),
        ],
    );
    let (q1, q1_desc) = lower_with_relations(RENAMED_Q1, [journey.clone()]);
    let (q3, q3_desc) = lower_with_relations(RENAMED_Q3, [journey]);
    let (_, q6_desc) = lower_with_relations(RENAMED_Q6, [region]);
    let q1_contracts = scalar_contracts(&q1.plan);
    assert!(q1_contracts
        .iter()
        .any(|contract| contract.0 == "spatial:distance"));
    assert!(q1_contracts
        .iter()
        .any(|contract| contract.0 == "spatial:x"));
    assert!(q1_contracts
        .iter()
        .any(|contract| contract.0 == "spatial:y"));
    assert!(scalar_contracts(&q3.plan)
        .iter()
        .any(|contract| contract.0 == "core:date_trunc"));
    let literal_details = [&q1_desc, &q3_desc, &q6_desc]
        .into_iter()
        .flat_map(|descriptor| descriptor.operation_detail_bytes())
        .filter(|detail| detail.starts_with(b"geometry_wkt_"))
        .collect::<Vec<_>>();
    assert_eq!(literal_details.len(), 4);
    assert!(literal_details.contains(&b"geometry_wkt_point_xy_srid_0".as_slice()));
    assert!(literal_details.contains(&b"geometry_wkt_polygon_xy_srid_0".as_slice()));
}

#[test]
fn geometry_wkt_descriptor_rejects_family_srid_text_and_type_drift() {
    let (_, owned) = lower_descriptor(Q1, false);
    let index = owned
        .operations()
        .iter()
        .position(|operation| {
            operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
        })
        .unwrap();
    let baseline_names = owned.operation_name_bytes();
    let baseline_details = owned.operation_detail_bytes();
    let field_names = owned.field_name_bytes();
    let semantic_text0 = owned.semantic_text0_bytes();
    let semantic_text1 = owned.semantic_text1_bytes();

    let validate = |operations: &[_], names: &[&[u8]], details: &[&[u8]]| {
        let mut descriptor = owned.descriptor();
        descriptor.operations = operations.as_ptr();
        validate_program_metadata(
            &descriptor,
            CugeoGeometryCudfProgramMetadata {
                stages: owned.stages(),
                stage_inputs: owned.stage_inputs(),
                boundaries: owned.boundaries(),
                fields: owned.fields(),
                field_names: &field_names,
                operations,
                references: owned.references(),
                semantic_names: names,
                semantic_details: details,
                semantics: owned.semantics(),
                semantic_text0: &semantic_text0,
                semantic_text1: &semantic_text1,
                demands: owned.demands(),
            },
        )
    };

    let operations = owned.operations().to_vec();
    assert!(validate(&operations, &baseline_names, &baseline_details).is_ok());

    for hostile in [
        b"LINESTRING (0 0, 1 1)".as_slice(),
        b"SRID=4326;POINT (1 2)".as_slice(),
        b"POINT (NaN 1)".as_slice(),
        b"POINT (1e-9999 0)".as_slice(),
    ] {
        let mut operations = operations.clone();
        let mut names = baseline_names.clone();
        names[index] = hostile;
        operations[index].semantic_name.data = hostile.as_ptr();
        operations[index].semantic_name.size = hostile.len() as u64;
        assert_eq!(
            validate(&operations, &names, &baseline_details)
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::TypeMismatch
        );
    }

    let mut accepted_operations = operations.clone();
    let mut names = baseline_names.clone();
    names[index] = b"POINT (1e-323 0)";
    accepted_operations[index].semantic_name.data = names[index].as_ptr();
    accepted_operations[index].semantic_name.size = names[index].len() as u64;
    assert!(validate(&accepted_operations, &names, &baseline_details).is_ok());

    let mut operations = operations.clone();
    let mut details = baseline_details.clone();
    details[index] = b"geometry_wkt_polygon_xy_srid_0";
    operations[index].semantic_detail.data = details[index].as_ptr();
    operations[index].semantic_detail.size = details[index].len() as u64;
    assert_eq!(
        validate(&operations, &baseline_names, &details)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );

    let mut operations = owned.operations().to_vec();
    operations[index].type_digest.bytes[0] ^= 1;
    assert_eq!(
        validate(&operations, &baseline_names, &baseline_details)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );
}

#[test]
fn date_trunc_and_ordinate_producers_are_independently_authoritative() {
    let (_, q3) = lower_descriptor(Q3, false);
    let date_trunc = q3
        .operation_name_bytes()
        .iter()
        .position(|name| *name == b"core:date_trunc")
        .unwrap();
    let unit_occurrence = q3.references()[q3.operations()[date_trunc].reference_offset as usize].id;
    let unit = q3
        .operations()
        .iter()
        .position(|operation| operation.subject_id == unit_occurrence)
        .unwrap();
    assert_eq!(q3.operation_name_bytes()[unit], b"month");
    // The unit is a literal parameter: every canonical unit validates, and a
    // noncanonical spelling (resolved only by the SQL frontend) does not.
    let with_unit = |unit_name: &'static [u8]| {
        let mut operations = q3.operations().to_vec();
        let mut names = q3.operation_name_bytes();
        names[unit] = unit_name;
        operations[unit].semantic_name.data = names[unit].as_ptr();
        operations[unit].semantic_name.size = names[unit].len() as u64;
        validate_mutated(
            &q3,
            &operations,
            &names,
            q3.semantics(),
            &q3.semantic_text0_bytes(),
        )
    };
    for canonical in cugeo_geometry_plan::catalog::DATE_TRUNC_UNITS {
        with_unit(canonical.as_bytes()).unwrap();
    }
    for spelling in [b"YEAR".as_slice(), b"mon", b"epoch"] {
        assert_eq!(
            with_unit(spelling).unwrap_err().code(),
            CugeoGeometryCudfStatusCode::ProgramMismatch
        );
    }

    let point_query = "SELECT ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x FROM trip t LIMIT 1";
    let (_, point) = lower_descriptor(point_query, false);
    let x = point
        .operation_name_bytes()
        .iter()
        .position(|name| *name == b"spatial:x")
        .unwrap();
    let geometry_occurrence =
        point.references()[point.operations()[x].reference_offset as usize].id;
    let geometry = point
        .operations()
        .iter()
        .position(|operation| operation.subject_id == geometry_occurrence)
        .unwrap();
    assert_eq!(
        point.operation_name_bytes()[geometry],
        b"spatial:geom_from_wkb"
    );

    let (polygon_digest, polygon_text) = value_type_digest(&ValueType {
        data: cugeo_geometry_plan::DataType::Geometry(
            cugeo_geometry_plan::GeometryType::planar([Family::Polygon])
                .with_crs(cugeo_geometry_plan::PropertyState::Unknown),
        ),
        nullable: false,
    });
    let mut operations = point.operations().to_vec();
    operations[geometry].type_digest = polygon_digest;
    let mut semantics = point.semantics().to_vec();
    let mut semantic_text0 = point.semantic_text0_bytes();
    let producer_start = operations[geometry].semantic_offset as usize;
    let producer_inputs = (semantics[producer_start].arguments[7] >> 32) as usize;
    let producer_output = producer_start + 1 + producer_inputs;
    assert_eq!(
        semantics[producer_output].kind,
        CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT
    );
    let x_input = operations[x].semantic_offset as usize + 1;
    assert_eq!(
        semantics[x_input].kind,
        CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT
    );
    for record in [producer_output, x_input] {
        semantics[record].geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
        semantic_text0[record] = &polygon_text;
        semantics[record].text0.data = polygon_text.as_ptr();
        semantics[record].text0.size = polygon_text.len() as u64;
    }
    assert_eq!(
        validate_mutated(
            &point,
            &operations,
            &point.operation_name_bytes(),
            &semantics,
            &semantic_text0,
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
}
