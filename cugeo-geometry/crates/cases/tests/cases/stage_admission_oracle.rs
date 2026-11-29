// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPU-only cross-check of Rust selection against native admission. A
//! binding or program-description error counts as refusal. Agreement also
//! covers the result stream shape and consumer demand: native binds each
//! stage's demand terms one for one on both routes and chooses only
//! strategies the strategy pin knows; the forced-generic route plans no
//! fused stage. The
//! reverse check permits only the known
//! exceptions in `NEEDLESS_RESIDENCY` for a kept-resident row-side Read with
//! unfiltered ranges. GPU family dispatch and actual Read decoding need
//! the live execution and SDK tests.
//!
//! Declared-family probes must reach selection so a refusal cannot pass
//! as an untested shape.

use cugeo_geometry_cases::{
    native_admission, native_refusals, native_stage_strategies, result_stream_agreement,
};
use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::{
        c_abi::{
            validate_program_metadata, CAbiError, CugeoGeometryCudfDigest256,
            CugeoGeometryCudfOwnedProgramDesc, CugeoGeometryCudfProgramDesc,
            CugeoGeometryCudfProgramField, CugeoGeometryCudfProgramMetadata,
            CugeoGeometryCudfStatusCode, CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
            CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT,
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        },
        InputId,
    },
    file_query::{
        plan_file_query, FileQueryConfig, FileQueryStage, PlannedFileQuery, ResultGeometryEncoding,
    },
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        Fusion, GeometryHints, ResultStreamShape, SelectOptions, StagePlan,
    },
};
use cugeo_geometry_plan::{Axes, Family, ValueType};
use cugeo_geometry_sql::{GeometryTypmod, SqlCatalog, SqlColumnSchema, SqlRelationSchema};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

#[test]
fn numbered_registered_geometry_joins_reach_native_admission() {
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_OP_READ,
        engine::{
            geometry::{compile, GeometryRequest},
            EngineJoin,
        },
        planning::physical::{
            capability::{CapabilityLimits, ImplementationIdentity},
            lower,
            select::select_stage_program,
        },
    };
    use cugeo_geometry_plan::{
        BindingOutcome, CompilerLimits, Field, FieldId, InputSchema, SchemaSnapshot,
        SemanticEnvironment, Shape,
    };
    use std::collections::BTreeMap;

    let families = [
        vec![Family::Point],
        vec![Family::Polygon],
        vec![Family::MultiPolygon],
        vec![Family::Polygon, Family::MultiPolygon],
    ];
    for left in &families {
        for right in &families {
            let schema = SchemaSnapshot {
                inputs: [("rows", left), ("scalar", right)]
                    .into_iter()
                    .map(|(name, families)| InputSchema {
                        name: name.into(),
                        shape: Shape::Relation,
                        row_domain: format!("{name}-occurrences"),
                        active_geometry: Some(FieldId(1)),
                        host: None,
                        fields: vec![Field {
                            id: FieldId(1),
                            name: "g".into(),
                            value_type: ValueType::geometry(families.clone(), true),
                        }],
                    })
                    .collect(),
                ..Default::default()
            };
            let requests = [
                GeometryRequest::Join {
                    left: "g".into(),
                    right: "g".into(),
                    how: EngineJoin::Inner,
                },
                GeometryRequest::Join {
                    left: "g".into(),
                    right: "g".into(),
                    how: EngineJoin::Left,
                },
                GeometryRequest::Nearest {
                    left: "g".into(),
                    right: "g".into(),
                    max_distance: None,
                },
                GeometryRequest::Nearest {
                    left: "g".into(),
                    right: "g".into(),
                    max_distance: Some(3.0),
                },
            ];
            for request in requests {
                let nearest = matches!(request, GeometryRequest::Nearest { .. });
                let left_join = matches!(
                    request,
                    GeometryRequest::Join {
                        how: EngineJoin::Left,
                        ..
                    }
                );
                let outcome = compile(
                    &request,
                    "rows",
                    "scalar",
                    &BTreeMap::new(),
                    &schema,
                    &SemanticEnvironment::default(),
                    &CompilerLimits::default(),
                )
                .unwrap();
                let BindingOutcome::Bound { plan, .. } = outcome else {
                    panic!("{outcome:?}")
                };
                let fields = &plan.graph().result.fields;
                assert_eq!(fields.len(), if nearest { 3 } else { 2 });
                assert_eq!(fields[0].value_type, ValueType::int64(false));
                assert_eq!(fields[1].value_type, ValueType::int64(left_join));
                let implementation = ImplementationIdentity::try_new(
                    "input-test",
                    "stage",
                    1,
                    "44".repeat(32),
                    "metadata-only",
                    [(plan.semantic_profile(), plan.semantic_profile_digest())],
                    BTreeMap::new(),
                    BTreeMap::from([("input.rs".into(), "45".repeat(32))]),
                    CapabilityLimits::default(),
                )
                .unwrap();
                let physical = lower(&plan, &implementation).unwrap();
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    let descriptor = select_stage_program(
                        &plan,
                        &physical,
                        SelectOptions::stage_route(fusion),
                        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                    )
                    .unwrap();
                    native_admission(&descriptor.descriptor(), &[], &[]).unwrap();
                    for read in descriptor
                        .operations()
                        .iter()
                        .filter(|o| o.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ)
                    {
                        native_admission(
                            &descriptor.descriptor(),
                            &[cugeo_geometry_plan::RelationId(
                                read.subject_id.try_into().unwrap(),
                            )],
                            &[],
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_srid_typed_filters_and_joins_reach_native_admission() {
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_OP_READ,
        engine::{EngineBuilder, EngineJoin},
        planning::physical::{
            capability::{CapabilityLimits, ImplementationIdentity},
            lower,
            select::select_stage_program,
        },
    };
    use cugeo_geometry_plan::{
        catalog::Operation, BindingOutcome, CompilerLimits, Crs, DataType, Field, FieldId,
        InputSchema, PropertyState, PropertyValue, SchemaSnapshot, SemanticEnvironment, Shape,
    };
    use std::collections::BTreeMap;
    for (left, right) in [
        (0, 0),
        (1, 999_999),
        (4326, 4326),
        (3857, 3857),
        (0, 4326),
        (4326, 3857),
    ] {
        let geometry = |srid: i32| {
            let mut value = ValueType::geometry([Family::Point], true);
            let DataType::Geometry(geometry) = &mut value.data else {
                unreachable!()
            };
            if srid != 0 {
                geometry.properties[0].value =
                    PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                        producer: "postgis:srid".into(),
                        identity: srid.to_string(),
                    })));
            }
            value
        };
        let expected_facts = [left, right].map(|srid| {
            use sha2::{Digest, Sha256};
            let value = geometry(srid);
            let preimage = format!(
                "{{\"domain\":\"spatial-execution/value-type\",\"value\":{}}}",
                serde_json::to_string(&value).unwrap()
            );
            (
                format!("{:x}", Sha256::digest(preimage.as_bytes())),
                (CUGEO_GEOMETRY_CUDF_FAMILY_POINT, srid, 5_u64),
            )
        });
        let input = |name: &str, srid| InputSchema {
            name: name.into(),
            shape: Shape::Relation,
            row_domain: format!("{name}-rows"),
            active_geometry: Some(FieldId(1)),
            host: None,
            fields: vec![
                Field {
                    id: FieldId(0),
                    name: "id".into(),
                    value_type: ValueType::int64(false),
                },
                Field {
                    id: FieldId(1),
                    name: "g".into(),
                    value_type: geometry(srid),
                },
                Field {
                    id: FieldId(2),
                    name: "h".into(),
                    value_type: geometry(right),
                },
            ],
        };
        let schema = SchemaSnapshot {
            inputs: vec![input("a", left), input("b", right)],
            ..SchemaSnapshot::default()
        };
        for join in [false, true] {
            let semantics = SemanticEnvironment::default();
            let limits = CompilerLimits::default();
            let mut builder = EngineBuilder::new(&schema, &semantics, &limits);
            let a = builder.read("a").unwrap();
            let g = builder
                .field(&builder.source_field(&a, FieldId(1)).unwrap())
                .unwrap();
            let b = if join {
                builder.read("b").unwrap()
            } else {
                a.clone()
            };
            let h = builder
                .field(
                    &builder
                        .source_field(&b, FieldId(if join { 1 } else { 2 }))
                        .unwrap(),
                )
                .unwrap();
            let radius = builder
                .literal(
                    &cugeo_geometry_plan::Literal::Float64(5_f64.to_bits()),
                    &ValueType::float64(false),
                )
                .unwrap();
            let predicate = builder
                .call(Operation::DWithin, &[&g, &h, &radius])
                .unwrap();
            let rows = if join {
                builder.join(&a, &b, EngineJoin::Inner, &predicate).unwrap()
            } else {
                builder.filter(&a, &predicate).unwrap()
            };
            let id = builder
                .field(&builder.source_field(&a, FieldId(0)).unwrap())
                .unwrap();
            let root = builder.project(&rows, &[("id", &id)]).unwrap();
            let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
                panic!("typed SRID plan did not bind")
            };
            let implementation = ImplementationIdentity::try_new(
                "input-test",
                "stage",
                1,
                "44".repeat(32),
                "metadata-only",
                [(plan.semantic_profile(), plan.semantic_profile_digest())],
                BTreeMap::new(),
                BTreeMap::from([("input.rs".into(), "45".repeat(32))]),
                CapabilityLimits::default(),
            )
            .unwrap();
            let physical = lower(&plan, &implementation).unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let descriptor = select_stage_program(
                    &plan,
                    &physical,
                    SelectOptions::stage_route(fusion),
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                )
                .unwrap();
                let mut examined = false;
                for (record, hex) in descriptor
                    .semantics()
                    .iter()
                    .zip(descriptor.semantic_text0_bytes())
                {
                    if matches!(
                        record.kind,
                        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT
                            | cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT
                    ) && record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                    {
                        let (_, facts) = expected_facts
                            .iter()
                            .find(|(digest, _)| digest.as_bytes() == hex)
                            .expect("emitted geometry must retain its canonical input model");
                        assert_eq!(
                            (
                                record.geometry_family_mask,
                                record.geometry_srid,
                                record.geometry_flags
                            ),
                            *facts,
                            "lowered Read/FIELD/call geometry facts"
                        );
                        examined = true;
                    }
                }
                assert!(examined, "lowering emitted no geometry value records");
                let streamed: Vec<_> = descriptor
                    .operations()
                    .iter()
                    .zip(descriptor.operation_name_bytes())
                    .filter(|(operation, name)| {
                        operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ && *name == b"a"
                    })
                    .map(|(operation, _)| {
                        cugeo_geometry_plan::RelationId(operation.subject_id.try_into().unwrap())
                    })
                    .collect();
                assert!(!streamed.is_empty(), "lowering emitted no Read for input a");
                native_admission(&descriptor.descriptor(), &[], &[]).unwrap_or_else(|error| {
                    panic!("typed SRID {left}/{right}, join={join}, {fusion:?}, resident: {error}")
                });
                native_admission(&descriptor.descriptor(), &streamed, &[]).unwrap_or_else(
                    |error| {
                        panic!(
                            "typed SRID {left}/{right}, join={join}, {fusion:?}, streamed: {error}"
                        )
                    },
                );
            }
        }
    }
}

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// A range-capable source with the same schema and no pushed row filters.
struct RangeSource;

impl GroupedSourceCatalog for RangeSource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }

    fn pushes_row_filter(_source: &()) -> bool {
        false
    }
}

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn options() -> [SelectOptions; 4] {
    [
        SelectOptions::stage_route(Fusion::Enabled),
        SelectOptions::stage_route(Fusion::Disabled),
        SelectOptions::stage_route(Fusion::Enabled).observing_join_sides(),
        SelectOptions::stage_route(Fusion::Disabled).observing_join_sides(),
    ]
}

/// What the corpus produced: how many (query, options) pairs Rust planned
/// (and how many of them are LATERAL joins), and each native refusal of a
/// Rust-planned program or of a stream Rust declined that native would admit.
#[derive(Default)]
struct Report {
    planned: usize,
    range_planned: usize,
    lateral: usize,
    range_lateral: usize,
    refused: Vec<String>,
    needless: BTreeSet<String>,
    /// Planned programs whose result both admissions stream as pages, as a
    /// sorted sequence, or neither.
    result_streams: [usize; 3],
}

impl Report {
    fn assert_lateral_coverage(&self, expected: usize, context: &str) {
        for (source, actual) in [
            ("pushdown", self.lateral),
            ("no-pushdown", self.range_lateral),
        ] {
            assert_eq!(
                actual, expected,
                "{source} LATERAL (query, options) pairs planned in {context}"
            );
        }
    }

    fn check(&mut self, id: &str, sql: &str, catalog: &SqlCatalog, options: &[SelectOptions]) {
        self.check_declared(id, sql, catalog, &GeometryHints::new(), options, false);
    }

    /// Plans `sql` with `hints` under each option. With `must_plan`, a
    /// refusal after the frontend compiled the query is a failure too.
    fn check_declared(
        &mut self,
        id: &str,
        sql: &str,
        catalog: &SqlCatalog,
        hints: &GeometryHints,
        options: &[SelectOptions],
        must_plan: bool,
    ) {
        for &select in options {
            for pushdown in [true, false] {
                let mut config = FileQueryConfig::new(catalog.clone());
                config.select = select;
                config.geometry_hints = hints.clone();
                let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
                let outcome = if pushdown {
                    plan_file_query(sql, &config, &AnySource, digest)
                } else {
                    plan_file_query(sql, &config, &RangeSource, digest)
                };
                let planned = match outcome {
                    Ok(planned) => planned,
                    Err(error)
                        if after_select(error.stage())
                            || (must_plan && error.stage() != FileQueryStage::SqlCompilation) =>
                    {
                        self.refused.push(format!(
                            "{id} ({select:?}, pushdown={pushdown}): {error}\n  {sql}"
                        ));
                        continue;
                    }
                    Err(_) => continue,
                };
                if pushdown {
                    self.planned += 1;
                    self.lateral += usize::from(sql.contains("LATERAL"));
                } else {
                    self.range_planned += 1;
                    self.range_lateral += usize::from(sql.contains("LATERAL"));
                }
                for refusal in native_refusals(&planned) {
                    self.refused.push(format!(
                        "{id} ({select:?}, pushdown={pushdown}): {refusal}\n  {sql}"
                    ));
                }
                if let Some(failure) = demand_disagreement(&planned, select.fusion) {
                    self.refused.push(format!(
                        "{id} ({select:?}, pushdown={pushdown}): {failure}\n  {sql}"
                    ));
                }
                match result_stream_agreement(&planned) {
                    Ok(Some(ResultStreamShape::Paged)) => {
                        self.result_streams[0] += usize::from(pushdown)
                    }
                    Ok(Some(ResultStreamShape::Sorted)) => {
                        self.result_streams[1] += usize::from(pushdown)
                    }
                    Ok(None) => self.result_streams[2] += usize::from(pushdown),
                    Err(disagreement) => self.refused.push(format!(
                        "{id} ({select:?}, pushdown={pushdown}): {disagreement}\n  {sql}"
                    )),
                }
                if !pushdown {
                    if let Some(plan) = planned.selection().stage_plan() {
                        if let Some(input) =
                            needless_residency(plan, &planned.descriptor().descriptor())
                        {
                            self.needless.insert(format!("{id}: {input}"));
                        }
                    }
                }
            }
        }
    }
}

/// Where native admission disagrees with the consumer demand Select planned:
/// a stage whose terms native did not bind one for one, a strategy the
/// strategy pin does not know, or, on the forced-generic route, a fused
/// stage. `None` for a query Select did not plan as stages.
fn demand_disagreement<S>(planned: &PlannedFileQuery<S>, fusion: Fusion) -> Option<String> {
    let plan = planned.selection().stage_plan()?;
    if fusion == Fusion::Disabled {
        if let Some(stage) = plan.stages.iter().find(|s| s.implementation.is_fused()) {
            return Some(format!(
                "the forced-generic route plans the fused stage {}",
                stage.implementation.name()
            ));
        }
    }
    let stages = match native_stage_strategies(&planned.descriptor().descriptor()) {
        Ok(stages) => stages,
        Err(refusal) => return Some(format!("native stage strategies: {refusal}")),
    };
    let rust: Vec<usize> = plan
        .stages
        .iter()
        .map(|stage| stage.demands.len())
        .collect();
    let native: Vec<usize> = stages.iter().map(|stage| stage.demands.len()).collect();
    if rust != native {
        return Some(format!(
            "demand terms per stage: Select {rust:?}, native bound {native:?}"
        ));
    }
    stages.iter().enumerate().find_map(|(index, stage)| {
        (!super::stage_strategies::STRATEGIES.contains(&stage.strategy.as_str())).then(|| {
            format!(
                "stage {index}: strategy {} is not a known strategy",
                stage.strategy
            )
        })
    })
}

/// Whether a planning failure in `stage` follows Select's admission of the
/// plan: binding the inputs and describing the program run only for a plan
/// Select executes, so a failure there is a refusal Select did not make.
fn after_select(stage: FileQueryStage) -> bool {
    matches!(
        stage,
        FileQueryStage::SourceBinding | FileQueryStage::ProgramDescription
    )
}

/// For a no-pushdown range source, the input of the plan's one demanded
/// row-side Read when Rust keeps it resident
/// although native admission accepts streaming it.
///
/// The check covers a plan with one demanded Read whose decoded columns are
/// all per-row Point operands (or whose only Read decodes no geometry), when
/// its input has no other Read. Rust then declines to stream it only for a
/// consumer, constant-side or KNN-target refusal (`requirements.rs`), each of
/// which native must also refuse. The check exempts a plan with more than
/// one demanded per-row Point Read, where Select ranks the Reads by source
/// size, and an input read more than once, where Select streams a Read only
/// when the scan narrows the other; native admission makes neither choice,
/// and the plan does not carry the scan's narrowing facts.
fn needless_residency(
    plan: &StagePlan,
    descriptor: &CugeoGeometryCudfProgramDesc,
) -> Option<String> {
    let row_side: Vec<_> = plan
        .inputs
        .iter()
        .filter(|read| !read.unread && read.per_row_points())
        .collect();
    let candidate = match (row_side.as_slice(), plan.inputs.as_slice()) {
        ([read], _) => *read,
        ([], [only]) if only.families.is_empty() => only,
        _ => return None,
    };
    if candidate.unread || candidate.streamed || plan.reads(&candidate.input).count() != 1 {
        return None;
    }
    native_admission(descriptor, &[candidate.read], &[])
        .is_ok()
        .then(|| candidate.input.clone())
}

#[test]
fn converse_controls_source_capability_and_demand() {
    for select in options() {
        let mut config = FileQueryConfig::new(catalog());
        config.select = select;
        let plan = |sql: &str, pushdown| {
            let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
            let planned = if pushdown {
                plan_file_query(sql, &config, &AnySource, digest)
            } else {
                plan_file_query(sql, &config, &RangeSource, digest)
            }
            .unwrap();
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            planned
        };
        for (sql, filtered) in [
            (
                "SELECT * FROM zone WHERE z_country = 'DE' AND z_subtype = 'county'",
                true,
            ),
            ("SELECT * FROM zone", false),
        ] {
            let pushed = plan(sql, true);
            let range = plan(sql, false);
            assert_eq!(pushed.input_roles()[0].streamed, !filtered, "{sql}");
            assert!(range.input_roles()[0].streamed, "{sql}");
            assert_eq!(
                pushed.selection().stage_plan().unwrap().stages,
                range.selection().stage_plan().unwrap().stages
            );
            let mut resident = range.selection().stage_plan().unwrap().clone();
            resident.inputs[0].streamed = false;
            assert_eq!(
                needless_residency(&resident, &range.descriptor().descriptor()),
                Some("zone".to_owned()),
                "live range residency must be detected"
            );
        }
        for input_sql in [
            "SELECT ST_X(ST_GeomFromWKB(t_pickuploc)) AS x FROM trip",
            "SELECT COUNT(*) AS n FROM (SELECT 1 FROM zone LIMIT {limit}) AS limited",
        ] {
            for limit in [0, 1] {
                let sql = if input_sql.contains("{limit}") {
                    input_sql.replace("{limit}", &limit.to_string())
                } else {
                    format!("{input_sql} LIMIT {limit}")
                };
                for pushdown in [true, false] {
                    let planned = plan(&sql, pushdown);
                    let stage = planned.selection().stage_plan().unwrap();
                    assert_eq!(stage.inputs.len(), 1);
                    let read = &stage.inputs[0];
                    assert_eq!(read.unread, limit == 0, "query demand: {sql}");
                    assert_eq!(planned.input_roles()[0].streamed, limit != 0, "{sql}");
                    assert_eq!(
                        needless_residency(stage, &planned.descriptor().descriptor()),
                        None
                    );
                    if limit != 0 {
                        let mut resident = stage.clone();
                        resident.inputs[0].streamed = false;
                        assert_eq!(
                            needless_residency(&resident, &planned.descriptor().descriptor()),
                            Some(read.input.clone()),
                            "demanded input must not escape the converse"
                        );
                    }
                }
            }
        }
    }
}

/// The GeoParquet families a probe's `-- declare <input>.<column>
/// <Family>|<Family>...` header lines declare.
fn declarations(sql: &str) -> GeometryHints {
    sql.lines()
        .filter_map(|line| line.strip_prefix("-- declare "))
        .map(|declaration| {
            let (column, families) = declaration
                .split_once(' ')
                .unwrap_or_else(|| panic!("malformed declaration: {declaration}"));
            let (input, column) = column
                .split_once('.')
                .unwrap_or_else(|| panic!("malformed declaration: {declaration}"));
            let mask = families
                .trim()
                .split('|')
                .map(|family| match family {
                    "Point" => CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                    "LineString" => CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
                    "Polygon" => CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                    "MultiPoint" => CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
                    "MultiLineString" => CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
                    "MultiPolygon" => CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
                    "GeometryCollection" => CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
                    other => panic!("unknown family {other} in: {declaration}"),
                })
                .fold(0, |mask, family| mask | family);
            ((input.to_owned(), column.to_owned()), mask)
        })
        .collect()
}

fn sql_files(dir: &Path, recursive_name: Option<&str>) -> Vec<(String, String)> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let matches = match recursive_name {
                Some(name) => path.file_name().is_some_and(|file| file == name),
                None => path.extension().is_some_and(|ext| ext == "sql"),
            };
            if matches {
                let id = match recursive_name {
                    Some(_) => path.parent().unwrap().file_name().unwrap(),
                    None => path.file_stem().unwrap(),
                };
                files.push((
                    id.to_string_lossy().into_owned(),
                    std::fs::read_to_string(&path).unwrap(),
                ));
            }
        }
    }
    files.sort();
    files
}

fn manifest() -> PathBuf {
    PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
}

/// Inputs kept resident when native admission allows streaming. Remove an
/// entry when Rust's consumer check admits streaming it.
///
/// Compositions 285-287 read a CTE feeding a constant join. Compositions
/// 1674/1675 and 1714/1715 have a constant side beside a paged equi-join;
/// 2627, 3321 and 3341 add a count over a LIMIT to those shapes. The
/// stream-consumers case has a shared Read that reaches a constant.
const NEEDLESS_RESIDENCY: &[&str] = &[
    "composition 321: trip",
    "composition 322: trip",
    "composition 323: trip",
    "composition 2150: trip",
    "composition 2151: trip",
    "composition 2190: trip",
    "composition 2191: trip",
    "composition 3831: trip",
    "composition 4745: trip",
    "composition 4765: trip",
    "stream-consumers-constant-point-aggregates: trip",
];

fn assert_report(report: &Report, minimum_planned: usize) {
    assert!(
        report.refused.is_empty(),
        "Rust planned {} program(s) native admission refuses:\n{}",
        report.refused.len(),
        report.refused.join("\n")
    );
    assert!(
        report.planned >= minimum_planned,
        "only {} (query, options) pairs planned; the corpus lost coverage",
        report.planned
    );
    assert!(
        report.range_planned >= minimum_planned,
        "only {} no-pushdown pairs planned; the corpus lost coverage",
        report.range_planned
    );
    let expected: BTreeSet<String> = NEEDLESS_RESIDENCY.iter().map(|s| s.to_string()).collect();
    let unexpected: Vec<_> = report.needless.difference(&expected).collect();
    assert!(
        unexpected.is_empty(),
        "Rust keeps these row-side Reads resident although native admits streaming them:\n{unexpected:#?}"
    );
}

fn case_queries(options: &[SelectOptions]) {
    let catalog = catalog();
    let mut report = Report::default();
    let cases = manifest().join("../../tools/spatialbench_generalization/cases");
    for (id, sql) in sql_files(&cases, Some("query.sql")) {
        report.check(&id, &sql, &catalog, options);
    }
    eprintln!(
        "cases: {} planned ({} no-pushdown), needless residency {:?}, result streams (pages, sorted, none) {:?}",
        report.planned, report.range_planned, report.needless, report.result_streams
    );
    assert_report(&report, 250 * options.len());
    for &(case, streamed, refusal) in PINNED_REFUSALS {
        assert_pinned_refusal(&cases.join(case), streamed, refusal, &catalog, options);
    }
}

/// Input choices native admission must refuse, as `(case directory under
/// tools/spatialbench_generalization/cases, streamed input, refusal text)`:
/// controls that fail the case-query tests if the native entry stops
/// checking (e.g. a stub that admits every program).
const PINNED_REFUSALS: &[(&str, &str, &str)] = &[(
    "mutate-q12/q12-x-zone-target",
    "zone",
    "the target side must be resident",
)];

fn assert_pinned_refusal(
    case: &Path,
    streamed: &str,
    refusal: &str,
    catalog: &SqlCatalog,
    options: &[SelectOptions],
) {
    let sql = std::fs::read_to_string(case.join("query.sql")).unwrap();
    for &select in options {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = select;
        let planned = plan_file_query(
            &sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("{} ({select:?}) must plan: {error:?}", case.display()));
        let descriptor = planned.descriptor().descriptor();
        let reads: Vec<_> = planned
            .selection()
            .stage_plan()
            .unwrap()
            .reads(streamed)
            .map(|read| read.read)
            .collect();
        match native_admission(&descriptor, &reads, &[]) {
            Err(error) => {
                assert_eq!(error.status, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "{error}");
                assert!(error.message.contains(refusal), "{error}");
            }
            other => panic!(
                "{} ({select:?}) with {streamed} streamed: expected CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE \
                 naming {refusal:?}, got {other:?}",
                case.display()
            ),
        }
    }
}

#[test]
fn native_refusal_control() {
    let cases = manifest().join("../../tools/spatialbench_generalization/cases");
    for &(case, streamed, refusal) in PINNED_REFUSALS {
        assert_pinned_refusal(&cases.join(case), streamed, refusal, &catalog(), &options());
    }
}

/// Native admission records one SPATIAL_JOIN strategy from the join
/// condition and the operands' planned decode
/// (`backends/cudf/contracts/carried-geometry.md`, join-condition
/// strategies): keyed self-pairs only over region-layout decodes, Point
/// equality only over Point decodes, and DEFAULT over a decode whose layout
/// the records decide, on both routes.
#[test]
fn join_strategies_follow_the_planned_decode() {
    let keyed = "SELECT a.b_buildingkey, b.b_buildingkey FROM building a JOIN building b \
                 ON a.b_buildingkey < b.b_buildingkey \
                 AND ST_Intersects(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(b.b_boundary))";
    let unkeyed = "SELECT a.b_buildingkey, b.b_buildingkey FROM building a JOIN building b \
                   ON ST_Intersects(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(b.b_boundary))";
    for (sql, declared, strategy) in [
        (
            keyed,
            Some(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
            "KEYED_SELF_PAIRS",
        ),
        (unkeyed, Some(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON), "DEFAULT"),
        (
            keyed,
            Some(CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
            "POINT_EQUALITY",
        ),
        (
            unkeyed,
            Some(CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
            "POINT_EQUALITY",
        ),
        (keyed, None, "DEFAULT"),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut config = FileQueryConfig::new(catalog());
            config.select = SelectOptions::stage_route(fusion);
            config.geometry_hints = declared
                .map(|mask| (("building".to_owned(), "b_boundary".to_owned()), mask))
                .into_iter()
                .collect();
            let planned = plan_file_query(
                sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
            let stages = native_stage_strategies(&planned.descriptor().descriptor())
                .unwrap_or_else(|refusal| panic!("{sql}: {refusal}"));
            let joins: Vec<_> = stages
                .iter()
                .filter(|stage| stage.implementation == "SPATIAL_JOIN")
                .map(|stage| stage.strategy.as_str())
                .collect();
            assert_eq!(
                joins,
                [strategy],
                "{sql} declared {declared:?} ({fusion:?}): {stages:?}"
            );
        }
    }
}

#[test]
fn case_queries_are_natively_admitted_fused() {
    case_queries(&[options()[0], options()[2]]);
}

#[test]
fn case_queries_are_natively_admitted_generic() {
    case_queries(&[options()[1], options()[3]]);
}

#[test]
fn probe_queries_are_natively_admitted() {
    let catalog = catalog();
    let mut report = Report::default();
    let probes = manifest().join("tests/fixtures/admission_probes");
    for (id, sql) in sql_files(&probes, None) {
        report.check_declared(&id, &sql, &catalog, &declarations(&sql), &options(), true);
    }
    eprintln!(
        "probes: {} planned ({} no-pushdown), needless residency {:?}, result streams (pages, sorted, none) {:?}",
        report.planned, report.range_planned, report.needless, report.result_streams
    );
    assert_report(&report, 300);
}

/// The generated compositions, in `SHARDS` interleaved shards that run in
/// parallel, under fused and forced-generic selection.
const SHARDS: usize = 8;

fn compositions_shard(shard: usize) {
    let catalog = catalog();
    let mut report = Report::default();
    let options = &options()[..2];
    let queries = compositions::queries();
    let mut laterals = 0;
    for (index, sql) in queries.iter().enumerate().skip(shard).step_by(SHARDS) {
        laterals += usize::from(sql.contains("LATERAL"));
        report.check(&format!("composition {index}"), sql, &catalog, options);
    }
    eprintln!(
        "compositions shard {shard}: {} queries ({laterals} LATERAL), {} planned \
         ({} LATERAL, {} no-pushdown, {} no-pushdown LATERAL), needless residency {:?}, result streams (pages, sorted, none) {:?}",
        queries.len().div_ceil(SHARDS),
        report.planned,
        report.lateral,
        report.range_planned,
        report.range_lateral,
        report.needless,
        report.result_streams
    );
    assert_report(&report, 150);
    // Every LATERAL composition plans under every option.
    assert!(laterals > 0, "shard {shard} has no LATERAL composition");
    report.assert_lateral_coverage(laterals * options.len(), &format!("shard {shard}"));
}

#[test]
fn wkb_output_joins_reach_native_admission() {
    let queries = compositions::wkb_output_joins();
    let mut report = Report::default();
    let options = &options()[..2];
    for sql in &queries {
        report.check_declared(
            "WKB output join",
            sql,
            &catalog(),
            &GeometryHints::new(),
            options,
            true,
        );
    }
    let expected = queries.len() * options.len();
    assert_report(&report, expected);
    assert_eq!(report.planned, expected);
    assert_eq!(report.range_planned, expected);
}

#[test]
fn column_constructors_reach_native_admission() {
    let queries = [
        "SELECT t_tripkey,ST_MakePoint(t_tripkey::float8,2) FROM trip",
        "SELECT t_tripkey,CASE WHEN t_tripkey=1 THEN ST_Point(t_tripkey::float8,2,0) ELSE ST_GeomFromWKB(t_pickuploc) END AS g FROM trip ORDER BY t_tripkey LIMIT 3",
        "SELECT t_tripkey,ST_Point(t_tripkey::float8,2,NULL) AS g FROM trip",
        "SELECT t.t_tripkey,z.z_zonekey FROM trip t JOIN zone z ON ST_Intersects(ST_Point(t.t_tripkey::float8,2),ST_Buffer(ST_GeomFromWKB(z.z_boundary),0.1))",
        "SELECT t_tripkey,ST_MakeEnvelope(t_tripkey::float8,2,0,t_tripkey::float8) FROM trip",
        "SELECT t_tripkey,CASE WHEN t_tripkey=1 THEN ST_MakeEnvelope(t_tripkey::float8,2,3,4,0) ELSE ST_Point(t_tripkey::float8,2) END AS g FROM trip ORDER BY t_tripkey LIMIT 3",
        "SELECT a.t_tripkey,b.t_tripkey FROM trip a JOIN trip b ON ST_Intersects(ST_Point(a.t_tripkey::float8,2),ST_MakeEnvelope(b.t_tripkey::float8,0,b.t_tripkey::float8+1,4))",
    ];
    let generated: Vec<String> = compositions::queries()
        .into_iter()
        .filter(|sql| sql.contains("ST_MakeEnvelope("))
        .collect();
    assert!(
        !generated.is_empty(),
        "no generated ST_MakeEnvelope composition"
    );
    let queries: Vec<&str> = queries
        .into_iter()
        .chain(generated.iter().map(String::as_str))
        .collect();
    let mut report = Report::default();
    let options = &options()[..2];
    for &sql in &queries {
        report.check_declared(
            "column constructor",
            sql,
            &catalog(),
            &GeometryHints::new(),
            options,
            true,
        );
    }
    let expected = queries.len() * options.len();
    assert_report(&report, expected);
    assert_eq!(report.planned, expected);
    assert_eq!(report.range_planned, expected);
}

#[test]
fn transform_join_composition_reaches_native_admission() {
    let sql = compositions::queries()
        .into_iter()
        .find(|sql| {
            sql.contains("ST_Intersects(ST_Transform(ST_Centroid(")
                && sql.contains("ST_Transform(ST_Buffer(")
        })
        .expect("computed Transform join composition");
    let mut report = Report::default();
    let options = &options()[..2];
    report.check_declared(
        "computed Transform join",
        &sql,
        &catalog(),
        &GeometryHints::new(),
        options,
        true,
    );
    assert_report(&report, options.len());
    assert_eq!(report.planned, options.len());
    assert_eq!(report.range_planned, options.len());
}

#[test]
fn set_srid_join_composition_reaches_native_admission() {
    let sql = compositions::queries()
        .into_iter()
        .find(|sql| {
            sql.contains("ST_Intersects(ST_SetSRID(ST_Centroid(")
                && sql.contains("ST_SetSRID(ST_Buffer(")
        })
        .expect("computed SetSRID join composition");
    let mut report = Report::default();
    let options = &options()[..2];
    report.check_declared(
        "computed SetSRID join",
        &sql,
        &catalog(),
        &GeometryHints::new(),
        options,
        true,
    );
    assert_report(&report, options.len());
    assert_eq!(report.planned, options.len());
    assert_eq!(report.range_planned, options.len());
}

/// Every generated kNN composition over computed per-row operands (a
/// constructed Point against a centroid, Points projected with ST_Transform),
/// as ST_KNN and as a LATERAL join, plans and reaches native admission.
#[test]
fn computed_knn_compositions_reach_native_admission() {
    let queries: Vec<String> = compositions::queries()
        .into_iter()
        .filter(|sql| {
            [
                "ST_KNN(ST_Point(ST_X(",
                "ORDER BY ST_Point(ST_X(",
                "ST_KNN(ST_Transform(",
                "ORDER BY ST_Transform(",
            ]
            .iter()
            .any(|shape| sql.contains(shape))
        })
        .collect();
    let lateral = queries.iter().filter(|sql| sql.contains("LATERAL")).count();
    assert!(
        lateral > 0 && lateral < queries.len(),
        "{} computed kNN compositions, {lateral} LATERAL",
        queries.len()
    );
    let mut report = Report::default();
    let options = &options()[..2];
    for (index, sql) in queries.iter().enumerate() {
        report.check_declared(
            &format!("computed kNN composition {index}"),
            sql,
            &catalog(),
            &GeometryHints::new(),
            options,
            true,
        );
    }
    let expected = queries.len() * options.len();
    assert_report(&report, expected);
    assert_eq!(report.planned, expected);
    assert_eq!(report.range_planned, expected);
}

#[test]
fn nullable_radius_composition_reaches_native_admission() {
    let (index, sql) = compositions::queries()
        .into_iter()
        .enumerate()
        .find(|(_, sql)| sql.contains("ST_DWithin(g, h, radius)"))
        .expect("nullable radius composition");
    let mut report = Report::default();
    let options = &options()[..2];
    report.check_declared(
        "nullable radius composition",
        &sql,
        &catalog(),
        &GeometryHints::new(),
        options,
        true,
    );
    eprintln!(
        "nullable radius composition {index}: {} planned, {} no-pushdown",
        report.planned, report.range_planned
    );
    assert_report(&report, options.len());
    assert_eq!(report.planned, options.len());
    assert_eq!(report.range_planned, options.len());
}

#[test]
fn scalar_hulls_beside_point_hulls_reach_native_admission() {
    let mut report = Report::default();
    let options = &options()[..2];
    for (index, sql) in compositions::SCALAR_HULLS_BESIDE_POINT_HULLS
        .iter()
        .enumerate()
    {
        report.check_declared(
            &format!("scalar hull beside a point hull {index}"),
            sql,
            &catalog(),
            &GeometryHints::new(),
            options,
            true,
        );
    }
    let planned = compositions::SCALAR_HULLS_BESIDE_POINT_HULLS.len() * options.len();
    assert_report(&report, planned);
    assert_eq!(report.planned, planned);
    assert_eq!(report.range_planned, planned);
}

#[test]
fn missing_range_lateral_coverage_is_rejected() {
    let sql = compositions::queries()
        .into_iter()
        .find(|sql| sql.contains("LATERAL"))
        .expect("the corpus must contain LATERAL queries");
    let mut report = Report::default();
    let options = &options()[..2];
    report.check("LATERAL coverage control", &sql, &catalog(), options);
    assert_report(&report, options.len());
    report.assert_lateral_coverage(options.len(), "coverage control");
    report.range_lateral = 0;
    assert!(
        std::panic::catch_unwind(|| {
            report.assert_lateral_coverage(options.len(), "coverage control");
        })
        .is_err(),
        "missing no-pushdown LATERAL comparisons must fail coverage"
    );
}

macro_rules! shards {
    ($($name:ident = $shard:literal),*) => {$(
        #[test]
        fn $name() {
            compositions_shard($shard);
        }
    )*};
}

shards!(
    generated_compositions_0 = 0,
    generated_compositions_1 = 1,
    generated_compositions_2 = 2,
    generated_compositions_3 = 3,
    generated_compositions_4 = 4,
    generated_compositions_5 = 5,
    generated_compositions_6 = 6,
    generated_compositions_7 = 7
);

mod compositions;

const ISO_WKB_QUERIES: &[(&str, &str)] = &[
    (
        "iso: decoded column",
        "SELECT b_buildingkey, ST_GeomFromWKB(b_boundary) AS g FROM building \
         WHERE b_buildingkey < 11 ORDER BY b_buildingkey",
    ),
    (
        "iso: computed per row",
        "SELECT ST_Centroid(ST_GeomFromWKB(b_boundary)) AS c FROM building",
    ),
    (
        "iso: carried through a spatial join",
        "SELECT b.b_buildingkey, ST_GeomFromWKB(z.z_boundary) AS zone FROM building b \
         JOIN zone z ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))",
    ),
];

/// Every case query and [`ISO_WKB_QUERIES`] planned with ISO WKB result
/// geometry is admitted, the latter publish the ISO layout, and moving that layout onto a geometry
/// field of a stage that does not end in the result is refused.
#[test]
fn iso_wkb_result_geometry_is_admitted_only_on_result_fields() {
    let catalog = catalog();
    let cases = manifest().join("../../tools/spatialbench_generalization/cases");
    let (mut planned_count, mut iso_fields, mut refused_controls) = (0, 0, 0);
    let mut refused = Vec::new();
    let iso_queries = ISO_WKB_QUERIES
        .iter()
        .map(|&(id, sql)| (id.to_string(), sql.to_string()));
    for (id, sql) in sql_files(&cases, Some("query.sql"))
        .into_iter()
        .chain(iso_queries)
    {
        let published = ISO_WKB_QUERIES.iter().any(|&(query, _)| query == id);
        for &select in &options()[..2] {
            let mut config = FileQueryConfig::new(catalog.clone());
            config.select = select;
            config.result_geometry_encoding = ResultGeometryEncoding::IsoWkb;
            let planned = match plan_file_query(
                &sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            ) {
                Ok(planned) => planned,
                Err(error) if published => panic!("{id} ({select:?}): {error:?}"),
                Err(_) => continue,
            };
            planned_count += 1;
            for refusal in native_refusals(&planned) {
                refused.push(format!("{id} ({select:?}): {refusal}"));
            }
            let descriptor = planned.descriptor().descriptor();
            // SAFETY: the descriptor's arrays are owned by `planned`, which
            // outlives these borrows, and hold the counts the descriptor states.
            let (stages, boundaries, fields) = unsafe {
                (
                    std::slice::from_raw_parts(descriptor.stages, descriptor.stage_count as usize),
                    std::slice::from_raw_parts(
                        descriptor.boundaries,
                        descriptor.boundary_count as usize,
                    ),
                    std::slice::from_raw_parts(descriptor.fields, descriptor.field_count as usize),
                )
            };
            iso_fields += fields
                .iter()
                .filter(|field| field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB)
                .count();
            if published {
                let result = stages
                    .iter()
                    .find(|stage| stage.output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT)
                    .and_then(|stage| {
                        boundaries
                            .iter()
                            .find(|boundary| boundary.boundary_id == stage.output_boundary_id)
                    })
                    .expect("a planned program ends in a Result");
                let start = result.field_offset as usize;
                let layouts: Vec<u32> = fields[start..start + result.field_count as usize]
                    .iter()
                    .filter(|field| field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                    .map(|field| field.layout)
                    .collect();
                assert_eq!(
                    layouts,
                    [CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB],
                    "{id} ({select:?})"
                );
            }
            let inner_geometry = stages
                .iter()
                .filter(|stage| stage.output_kind != CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT)
                .filter_map(|stage| {
                    boundaries
                        .iter()
                        .find(|boundary| boundary.boundary_id == stage.output_boundary_id)
                })
                .flat_map(|boundary| {
                    (boundary.field_offset..boundary.field_offset + boundary.field_count)
                        .map(|i| i as usize)
                })
                .find(|&i| {
                    fields[i].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                        && fields[i].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
                });
            let Some(index) = inner_geometry else {
                continue;
            };
            let mut mutated: Vec<CugeoGeometryCudfProgramField> = fields.to_vec();
            mutated[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB;
            let mut control = descriptor;
            control.fields = mutated.as_ptr();
            // The control differs from the program native_refusals admitted
            // above only in this field's layout.
            match native_admission(&control, &[], &[]) {
                Err(error) if error.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE => refused_controls += 1,
                other => panic!(
                    "{id} ({select:?}): ISO WKB on inner field {index} must be refused, got {other:?}"
                ),
            }
        }
    }
    assert!(
        refused.is_empty(),
        "Rust planned {} ISO WKB program(s) native admission refuses:\n{}",
        refused.len(),
        refused.join("\n")
    );
    eprintln!(
        "iso wkb: {planned_count} planned, {iso_fields} ISO result fields, \
         {refused_controls} inner-field controls refused"
    );
    assert!(
        planned_count >= (250 + ISO_WKB_QUERIES.len()) * 2,
        "only {planned_count} ISO WKB plans"
    );
    assert!(iso_fields > 0, "no case published an ISO WKB result field");
    assert!(
        refused_controls > 0,
        "no case had an inner geometry field to mutate"
    );
}

/// Queries publishing one CRS-free result geometry field, with the GeoArrow
/// type (ISO WKB code) its facts prove, or 0 where they leave the families
/// open, and the layout `auto` gives it: GEOMETRY_GEOARROW for one family,
/// GEOMETRY_GEOARROW_OR_WKB where the facts admit a family and its Multi
/// family (a region's buffer is a Polygon or a MultiPolygon), and
/// GEOMETRY_WKB where they leave the type open. The reach of `auto` over the case corpus and these shapes: the
/// corpus publishes no result geometry; a centroid, a buffer and a geometry
/// constant have a fixed type; a decoded WKB column, an overlay and a
/// convex hull do not (the reference returns any family for them, and a hull
/// keeps an EMPTY input's family), nor does ST_Envelope, which returns a Point
/// or a LineString for degenerate input.
const GEOARROW_QUERIES: &[(&str, &str, u32, u32)] = &[
    (
        "geoarrow: centroid per row",
        "SELECT ST_Centroid(ST_GeomFromWKB(b_boundary)) AS c FROM building",
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: buffer of a region",
        "SELECT ST_Buffer(ST_GeomFromWKB(z_boundary), 1.0) AS g FROM zone",
        6,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
    ),
    (
        "geoarrow: buffer of a point",
        "SELECT ST_Buffer(ST_Centroid(ST_GeomFromWKB(z_boundary)), 1.0) AS g FROM zone",
        3,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: constant",
        "SELECT z_zonekey, ST_GeomFromText('POINT (1 2)') AS g FROM zone",
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: zero rows",
        "SELECT ST_Centroid(ST_GeomFromWKB(z_boundary)) AS c FROM zone LIMIT 0",
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: reordered",
        "SELECT ST_Centroid(ST_GeomFromWKB(z_boundary)) AS c FROM zone ORDER BY z_zonekey DESC",
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: carried through a spatial join",
        "SELECT b.b_buildingkey, ST_Centroid(ST_GeomFromWKB(z.z_boundary)) AS c FROM building b \
         JOIN zone z ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))",
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: NULL rows of an outer join",
        "SELECT b.b_buildingkey, ST_Centroid(ST_GeomFromWKB(z.z_boundary)) AS c FROM building b \
         LEFT JOIN zone z ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))",
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "geoarrow: decoded column, type left open",
        "SELECT ST_GeomFromWKB(b_boundary) AS g FROM building",
        0,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
    ),
    (
        "geoarrow: overlay, type left open",
        "SELECT ST_Intersection(ST_GeomFromWKB(z_boundary), ST_GeomFromWKB(z_boundary)) AS g \
         FROM zone",
        0,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
    ),
    (
        "geoarrow: convex hull, type left open",
        "SELECT ST_ConvexHull(ST_GeomFromWKB(z_boundary)) AS g FROM zone",
        0,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
    ),
];

/// Queries whose result geometry facts admit several GeoArrow types.
const GEOARROW_MIXED_QUERIES: &[(&str, &str)] = &[(
    "geoarrow: envelope of a point",
    "SELECT ST_Envelope(ST_Centroid(ST_GeomFromWKB(z_boundary))) AS g FROM zone",
)];

/// The program fields of `planned`'s RESULT boundary and of every other
/// boundary, by index into the descriptor's fields.
fn result_and_inner_fields<S>(planned: &PlannedFileQuery<S>) -> (Vec<usize>, Vec<usize>) {
    let descriptor = planned.descriptor().descriptor();
    // SAFETY: the descriptor's arrays are owned by `planned` and hold the
    // counts the descriptor states.
    let (stages, boundaries) = unsafe {
        (
            std::slice::from_raw_parts(descriptor.stages, descriptor.stage_count as usize),
            std::slice::from_raw_parts(descriptor.boundaries, descriptor.boundary_count as usize),
        )
    };
    let (mut result, mut inner) = (Vec::new(), Vec::new());
    for stage in stages {
        let boundary = boundaries
            .iter()
            .find(|boundary| boundary.boundary_id == stage.output_boundary_id)
            .expect("every stage names its output boundary");
        let indices = (boundary.field_offset..boundary.field_offset + boundary.field_count)
            .map(|index| index as usize);
        if stage.output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT {
            result.extend(indices);
        } else {
            inner.extend(indices);
        }
    }
    (result, inner)
}

/// Native GeoArrow result geometry, as the facts decide it: under an
/// explicit `geoarrow`, every case query and [`GEOARROW_QUERIES`] plan and
/// native admission admits them, each result geometry field declaring the
/// type its facts prove (0 when they leave it open); under `auto`, a field
/// takes the query's listed layout: the proven type for one family,
/// GEOMETRY_GEOARROW_OR_WKB of the Multi type for a family and its Multi
/// family, ISO WKB for an open type. Native admission refuses the GeoArrow
/// and GeoArrow-or-WKB layouts on a field of a stage that does not end in
/// the result, an undefined type code on a GeoArrow result field, and a
/// GeoArrow-or-WKB type that is not MultiLineString or MultiPolygon.
/// [`GEOARROW_MIXED_QUERIES`] are refused under `geoarrow` before lowering,
/// as a missing capability, and published as ISO WKB under `auto`. Rust and
/// native agree on every planned program's result stream shape.
// Tier: every merge.
#[test]
fn geoarrow_result_geometry_is_admitted_from_the_facts() {
    let catalog = catalog();
    let cases = manifest().join("../../tools/spatialbench_generalization/cases");
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let (mut planned_count, mut geoarrow_fields, mut refused_controls) = (0, 0, 0);
    let mut refused = Vec::new();
    let queries = sql_files(&cases, Some("query.sql"))
        .into_iter()
        .map(|(id, sql)| (id, sql, None))
        .chain(
            GEOARROW_QUERIES
                .iter()
                .map(|&(id, sql, geometry_type, auto)| {
                    (id.into(), sql.into(), Some((geometry_type, auto)))
                }),
        );
    for (id, sql, expected) in queries {
        for &select in &options()[..2] {
            for encoding in [
                ResultGeometryEncoding::GeoArrow,
                ResultGeometryEncoding::Auto,
            ] {
                let mut config = FileQueryConfig::new(catalog.clone());
                config.select = select;
                config.result_geometry_encoding = encoding;
                let planned = match plan_file_query(&sql, &config, &AnySource, digest) {
                    Ok(planned) => planned,
                    Err(error) if expected.is_some() => {
                        panic!("{id} ({select:?}, {encoding:?}): {error:?}")
                    }
                    Err(_) => continue,
                };
                planned_count += 1;
                for refusal in native_refusals(&planned) {
                    refused.push(format!("{id} ({select:?}, {encoding:?}): {refusal}"));
                }
                if let Err(disagreement) = result_stream_agreement(&planned) {
                    refused.push(format!("{id} ({select:?}, {encoding:?}): {disagreement}"));
                }
                let descriptor = planned.descriptor().descriptor();
                // SAFETY: owned by `planned`, with the stated count.
                let fields = unsafe {
                    std::slice::from_raw_parts(descriptor.fields, descriptor.field_count as usize)
                };
                let (result, inner) = result_and_inner_fields(&planned);
                let published: Vec<(u32, u32)> = result
                    .iter()
                    .map(|&index| &fields[index])
                    .filter(|field| field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                    .map(|field| (field.layout, field.geometry_type))
                    .collect();
                geoarrow_fields += published
                    .iter()
                    .filter(|(layout, _)| *layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW)
                    .count();
                if let Some((geometry_type, auto)) = expected {
                    let layout = match (encoding, auto) {
                        (ResultGeometryEncoding::Auto, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB) => {
                            (CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, 0)
                        }
                        (ResultGeometryEncoding::Auto, auto) => (auto, geometry_type),
                        _ => (CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, geometry_type),
                    };
                    assert_eq!(published, [layout], "{id} ({select:?}, {encoding:?})");
                }
                if encoding != ResultGeometryEncoding::GeoArrow {
                    continue;
                }
                let mut controls = Vec::new();
                if let Some(&index) = result.iter().find(|&&index| {
                    fields[index].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
                }) {
                    controls.push((
                        index,
                        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
                        7,
                        "type code 7",
                    ));
                    controls.push((
                        index,
                        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
                        3,
                        "or-WKB of a single family",
                    ));
                    controls.push((
                        index,
                        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
                        0,
                        "or-WKB of an open type",
                    ));
                }
                if let Some(&index) = inner.iter().find(|&&index| {
                    fields[index].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                        && fields[index].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
                }) {
                    controls.push((
                        index,
                        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
                        1,
                        "inner field",
                    ));
                    controls.push((
                        index,
                        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
                        6,
                        "or-WKB inner field",
                    ));
                }
                for (index, layout, geometry_type, control_name) in controls {
                    let mut mutated: Vec<CugeoGeometryCudfProgramField> = fields.to_vec();
                    mutated[index].layout = layout;
                    mutated[index].geometry_type = geometry_type;
                    let mut control = descriptor;
                    control.fields = mutated.as_ptr();
                    // The control differs from the program admitted above
                    // only in this field.
                    match native_admission(&control, &[], &[]) {
                        Err(error)
                            if matches!(
                                error.status,
                                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
                                    | CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH
                            ) =>
                        {
                            refused_controls += 1
                        }
                        other => panic!(
                            "{id} ({select:?}): GeoArrow {control_name} at field {index} must be \
                             refused, got {other:?}"
                        ),
                    }
                }
            }
        }
    }
    for &(id, sql) in GEOARROW_MIXED_QUERIES {
        for &select in &options()[..2] {
            let mut config = FileQueryConfig::new(catalog.clone());
            config.select = select;
            config.result_geometry_encoding = ResultGeometryEncoding::GeoArrow;
            let error = plan_file_query(sql, &config, &AnySource, digest)
                .err()
                .unwrap_or_else(|| panic!("{id} ({select:?}) is refused under geoarrow"));
            assert_eq!(
                (error.refusal_class(), error.stage()),
                (
                    Some(RefusalClass::MissingCapability),
                    FileQueryStage::PhysicalLowering
                ),
                "{id} ({select:?}): {error:?}"
            );
            config.result_geometry_encoding = ResultGeometryEncoding::Auto;
            let planned = plan_file_query(sql, &config, &AnySource, digest)
                .unwrap_or_else(|error| panic!("{id} ({select:?}) under auto: {error:?}"));
            assert!(native_refusals(&planned).is_empty(), "{id} ({select:?})");
            let descriptor = planned.descriptor().descriptor();
            // SAFETY: owned by `planned`, with the stated count.
            let fields = unsafe {
                std::slice::from_raw_parts(descriptor.fields, descriptor.field_count as usize)
            };
            let (result, _) = result_and_inner_fields(&planned);
            let layouts: Vec<u32> = result
                .iter()
                .map(|&index| &fields[index])
                .filter(|field| field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                .map(|field| field.layout)
                .collect();
            assert_eq!(
                layouts,
                [CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB],
                "{id} ({select:?})"
            );
        }
    }
    assert!(
        refused.is_empty(),
        "Rust planned {} GeoArrow program(s) native admission refuses:\n{}",
        refused.len(),
        refused.join("\n")
    );
    eprintln!(
        "geoarrow: {planned_count} planned, {geoarrow_fields} GeoArrow result fields, \
         {refused_controls} controls refused"
    );
    assert!(
        planned_count >= (250 + GEOARROW_QUERIES.len()) * 4,
        "only {planned_count} GeoArrow plans"
    );
    assert!(
        geoarrow_fields > 0,
        "no query published a GeoArrow result field"
    );
    assert!(refused_controls > 0, "no control was refused");
}

fn fixed_crs_catalog() -> SqlCatalog {
    let typmod = |family, srid| GeometryTypmod {
        family: Some(family),
        axes: Axes::XY,
        srid,
    };
    let columns = [
        ("p", typmod(Family::Point, 4326)),
        ("r", typmod(Family::MultiPolygon, 3857)),
    ]
    .into_iter()
    .map(|(name, typmod)| {
        SqlColumnSchema::new(name, typmod.value_type(true)).with_geometry_typmod(typmod)
    });
    let mut catalog = catalog();
    catalog
        .register_relations(vec![{
            let columns: Vec<_> =
                (std::iter::once(SqlColumnSchema::new("id", ValueType::int64(false)))
                    .chain(columns))
                .collect();
            let source_types = cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new(
                "public",
                "placed",
                "placed",
                "placed-rows",
                columns,
                source_types,
            )
        }])
        .unwrap();
    catalog
}

#[path = "source_geometry.rs"]
mod source_geometry;

/// Queries publishing one result geometry field of a fixed SRID, with that
/// SRID (the oracle: the column's typmod), the GeoArrow type its facts prove
/// and the layout `auto` gives it.
const FIXED_CRS_QUERIES: &[(&str, &str, i32, u32, u32)] = &[
    (
        "fixed crs: point column",
        "SELECT id, p FROM placed ORDER BY id",
        4326,
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "fixed crs: region column",
        "SELECT id, r FROM placed",
        3857,
        6,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "fixed crs: centroid of a region",
        "SELECT ST_Centroid(r) AS c FROM placed",
        3857,
        1,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
    ),
    (
        "fixed crs: buffer of a region",
        "SELECT ST_Buffer(r, 1.0) AS b FROM placed",
        3857,
        6,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
    ),
];

// Tier: every merge.
#[test]
fn fixed_crs_result_geometry_carries_its_srid() {
    let catalog = fixed_crs_catalog();
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let mut refused_controls = 0;
    let mut admitted_controls = 0;
    let mut refused = Vec::new();
    for &(id, sql, srid, geometry_type, auto) in FIXED_CRS_QUERIES {
        for &select in &options()[..2] {
            for encoding in [
                ResultGeometryEncoding::GeoArrow,
                ResultGeometryEncoding::IsoWkb,
                ResultGeometryEncoding::Auto,
                ResultGeometryEncoding::Ewkb,
            ] {
                let mut config = FileQueryConfig::new(catalog.clone());
                config.select = select;
                config.result_geometry_encoding = encoding;
                let planned = plan_file_query(sql, &config, &AnySource, digest)
                    .unwrap_or_else(|error| panic!("{id} ({select:?}, {encoding:?}): {error:?}"));
                for refusal in native_refusals(&planned) {
                    refused.push(format!("{id} ({select:?}, {encoding:?}): {refusal}"));
                }
                if let Err(disagreement) = result_stream_agreement(&planned) {
                    refused.push(format!("{id} ({select:?}, {encoding:?}): {disagreement}"));
                }
                let descriptor = planned.descriptor().descriptor();
                // SAFETY: owned by `planned`, with the stated count.
                let fields = unsafe {
                    std::slice::from_raw_parts(descriptor.fields, descriptor.field_count as usize)
                };
                let (result, inner) = result_and_inner_fields(&planned);
                let geometry: Vec<usize> = result
                    .iter()
                    .copied()
                    .filter(|&index| {
                        fields[index].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                    })
                    .collect();
                let published: Vec<(u32, u32, i32)> = geometry
                    .iter()
                    .map(|&index| {
                        let field = &fields[index];
                        (field.layout, field.geometry_type, field.srid)
                    })
                    .collect();
                let expected = match encoding {
                    ResultGeometryEncoding::GeoArrow => (
                        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
                        geometry_type,
                        srid,
                    ),
                    ResultGeometryEncoding::IsoWkb => {
                        (CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, 0, srid)
                    }
                    ResultGeometryEncoding::Auto => (auto, geometry_type, srid),
                    ResultGeometryEncoding::Ewkb => {
                        (CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, 0, srid)
                    }
                };
                assert_eq!(published, [expected], "{id} ({select:?}, {encoding:?})");
                if let Err(error) = rust_admission(planned.descriptor(), fields) {
                    panic!(
                        "{id} ({select:?}, {encoding:?}): Rust refuses its own program: {error}"
                    );
                }
                let mut controls = vec![(geometry[0], -srid, false, "negative result SRID")];
                if let Some(&index) = inner.iter().find(|&&index| {
                    fields[index].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                        && fields[index].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
                }) {
                    controls.push((index, srid, true, "consistent inner SRID"));
                    controls.push((index, -srid, false, "negative inner SRID"));
                }
                for (index, value, admitted, control_name) in controls {
                    let mut mutated: Vec<CugeoGeometryCudfProgramField> = fields.to_vec();
                    mutated[index].srid = value;
                    let mut control = descriptor;
                    control.fields = mutated.as_ptr();
                    // The control differs from the program admitted above
                    // only in this field's SRID.
                    if admitted {
                        let rust = rust_admission(planned.descriptor(), &mutated);
                        assert!(
                            rust.is_ok(),
                            "{id} ({select:?}, {encoding:?}): {control_name}: {rust:?}"
                        );
                        let native = native_admission(&control, &[], &[]);
                        assert!(
                            native.is_ok(),
                            "{id} ({select:?}, {encoding:?}): {control_name}: {native:?}"
                        );
                        admitted_controls += 1;
                        continue;
                    }
                    match rust_admission(planned.descriptor(), &mutated) {
                        Err(error) if error.code() == CugeoGeometryCudfStatusCode::TypeMismatch => {
                        }
                        other => panic!(
                            "{id} ({select:?}, {encoding:?}): Rust validation must refuse \
                             {control_name} at field {index}, got {other:?}"
                        ),
                    }
                    match native_admission(&control, &[], &[]) {
                        Err(error) if error.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH => {
                            refused_controls += 1
                        }
                        other => panic!(
                            "{id} ({select:?}, {encoding:?}): {control_name} at field {index} \
                             must be refused, got {other:?}"
                        ),
                    }
                }
            }
        }
    }
    assert!(
        refused.is_empty(),
        "Rust planned {} fixed-CRS program(s) native admission refuses:\n{}",
        refused.len(),
        refused.join("\n")
    );
    eprintln!("fixed crs: {refused_controls} controls refused, {admitted_controls} admitted");
    assert!(
        admitted_controls > 0,
        "no positive SIDECAR control reached admission"
    );
    assert!(
        refused_controls >= FIXED_CRS_QUERIES.len() * 2 * 5,
        "only {refused_controls} fixed-CRS controls refused"
    );
}

/// Rust's program validation (`validate_program_metadata`, the mirror of
/// native admission's record checks) of `owned` with its fields replaced by
/// `fields`.
fn rust_admission(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    fields: &[CugeoGeometryCudfProgramField],
) -> Result<(), CAbiError> {
    rust_admission_records(owned, fields, owned.semantics())
}

fn rust_admission_records(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    fields: &[CugeoGeometryCudfProgramField],
    semantics: &[cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfSemanticRecord],
) -> Result<(), CAbiError> {
    let mut descriptor = owned.descriptor();
    descriptor.fields = fields.as_ptr();
    descriptor.semantics = semantics.as_ptr();
    validate_program_metadata(
        &descriptor,
        CugeoGeometryCudfProgramMetadata {
            stages: owned.stages(),
            stage_inputs: owned.stage_inputs(),
            boundaries: owned.boundaries(),
            fields,
            field_names: &owned.field_name_bytes(),
            operations: owned.operations(),
            references: owned.references(),
            semantic_names: &owned.operation_name_bytes(),
            semantic_details: &owned.operation_detail_bytes(),
            semantics,
            semantic_text0: &owned.semantic_text0_bytes(),
            semantic_text1: &owned.semantic_text1_bytes(),
            demands: owned.demands(),
        },
    )
}

mod knn;

/// Queries over pair joins, each with the result stream shape both
/// admissions must give it under every option: a join's rows through
/// row-local stages stream as pages, through ORDER BY as a sorted sequence;
/// LIMIT, aggregation, DISTINCT, windows, single-input queries and a pair
/// join a materialization collects (here the build side of an equality join
/// of two pair joins, read again as a cross join's row side) do not.
const RESULT_STREAM_QUERIES: &[(&str, Option<ResultStreamShape>)] = &[
    (
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        Some(ResultStreamShape::Paged),
    ),
    (
        "SELECT t.t_tripkey, z.z_name, ST_GeomFromWKB(t.t_pickuploc) AS pickup FROM trip t \
         LEFT JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) WHERE t.t_fare > 10",
        Some(ResultStreamShape::Paged),
    ),
    (
        "SELECT t.t_tripkey, z.z_zonekey, t.t_fare * 2 AS f FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) WHERE t.t_tip > t.t_fare",
        Some(ResultStreamShape::Paged),
    ),
    (
        "SELECT t.t_tripkey, c.c_name FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey",
        Some(ResultStreamShape::Paged),
    ),
    (
        "SELECT t.t_tripkey, c.c_name FROM trip t \
         LEFT JOIN customer c ON t.t_custkey = c.c_custkey",
        Some(ResultStreamShape::Paged),
    ),
    (
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) ORDER BY t.t_tripkey, z.z_zonekey",
        Some(ResultStreamShape::Sorted),
    ),
    (
        "SELECT t.t_tripkey, c.c_name FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey \
         ORDER BY c.c_name DESC",
        Some(ResultStreamShape::Sorted),
    ),
    (
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) ORDER BY t.t_tripkey LIMIT 10",
        None,
    ),
    (
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) LIMIT 10",
        None,
    ),
    (
        "SELECT z.z_zonekey, count(*) FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey",
        None,
    ),
    (
        "SELECT count(*) FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey",
        None,
    ),
    (
        "SELECT DISTINCT z.z_zonekey FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        None,
    ),
    (
        "WITH f AS (SELECT z.z_zonekey AS k FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))), \
         h AS (SELECT c.c_custkey AS k FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey) \
         SELECT c.n, f.k FROM (SELECT count(*) AS n FROM h JOIN f ON h.k = f.k) c CROSS JOIN f",
        None,
    ),
    ("SELECT t_tripkey, t_fare FROM trip WHERE t_fare > 10", None),
    ("SELECT t_tripkey FROM trip ORDER BY t_fare", None),
];

/// Queries over pair joins under an explicit `geoarrow` result encoding,
/// with the GeoArrow type of their result geometry field (0 when the facts
/// leave it to the rows) and the result stream shape both admissions must
/// give them: a stream's schema is fixed before any row exists, so a field
/// whose type the rows decide makes the query execute as one result.
const GEOARROW_STREAM_QUERIES: &[(&str, u32, Option<ResultStreamShape>)] = &[
    (
        "SELECT t.t_tripkey, ST_GeomFromWKB(z.z_boundary) AS g FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        0,
        None,
    ),
    (
        "SELECT t.t_tripkey, ST_Centroid(ST_GeomFromWKB(z.z_boundary)) AS g FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        1,
        Some(ResultStreamShape::Paged),
    ),
];

#[test]
fn result_stream_shapes_agree() {
    let catalog = catalog();
    let hints = declarations(
        "-- declare trip.t_pickuploc Point\n-- declare zone.z_boundary Polygon|MultiPolygon",
    );
    let mut materialized = 0;
    for &(sql, expected) in RESULT_STREAM_QUERIES {
        for select in options() {
            let mut config = FileQueryConfig::new(catalog.clone());
            config.select = select;
            config.geometry_hints = hints.clone();
            let planned = plan_file_query(
                sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .unwrap_or_else(|error| panic!("{select:?}: {error}\n  {sql}"));
            let shape = result_stream_agreement(&planned)
                .unwrap_or_else(|disagreement| panic!("{select:?}: {disagreement}\n  {sql}"));
            assert_eq!(
                shape, expected,
                "{select:?}: result stream shape of\n  {sql}"
            );
            let plan = planned.selection().stage_plan().expect("a stage plan");
            materialized += usize::from(plan.stages.iter().any(|stage| stage.materialized));
        }
    }
    assert!(
        materialized >= options().len(),
        "no result stream query planned a materialized stage"
    );
    for &(sql, geometry_type, expected) in GEOARROW_STREAM_QUERIES {
        for select in options() {
            let mut config = FileQueryConfig::new(catalog.clone());
            config.select = select;
            config.geometry_hints = hints.clone();
            config.result_geometry_encoding = ResultGeometryEncoding::GeoArrow;
            let planned = plan_file_query(
                sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .unwrap_or_else(|error| panic!("{select:?}: {error}\n  {sql}"));
            let descriptor = planned.descriptor().descriptor();
            // SAFETY: owned by `planned`, with the stated count.
            let fields = unsafe {
                std::slice::from_raw_parts(descriptor.fields, descriptor.field_count as usize)
            };
            let published: Vec<(u32, u32)> = result_and_inner_fields(&planned)
                .0
                .iter()
                .map(|&index| &fields[index])
                .filter(|field| field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                .map(|field| (field.layout, field.geometry_type))
                .collect();
            assert_eq!(
                published,
                [(CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, geometry_type)],
                "{select:?}: result geometry of\n  {sql}"
            );
            let shape = result_stream_agreement(&planned)
                .unwrap_or_else(|disagreement| panic!("{select:?}: {disagreement}\n  {sql}"));
            assert_eq!(
                shape, expected,
                "{select:?}: result stream shape of\n  {sql}"
            );
        }
    }
}

#[test]
fn projection_source_guard_frontiers_reach_native_admission() {
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new("k", ValueType::int32(true)),
        SqlColumnSchema::new("a", ValueType::int32(true)),
        SqlColumnSchema::new("b", ValueType::int32(true)),
    ];
    let types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public", "qa", "local:qa", "qa:rows", columns, types,
        )])
        .unwrap();
    for select in options() {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = select;
        for sql in [
            "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa ORDER BY id) d WHERE b <> 0 ORDER BY id",
            "SELECT k, q FROM (SELECT k, count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa GROUP BY k) d WHERE n <> 2 ORDER BY k",
            "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn FROM qa) d WHERE b <> 0 ORDER BY id",
        ] {
            let planned = plan_file_query(sql, &config, &AnySource, CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] }).unwrap();
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            result_stream_agreement(&planned).unwrap();
        }
    }
}

fn geography_catalog() -> SqlCatalog {
    use cugeo_geometry_plan::DataType;
    use cugeo_geometry_sql::{SqlSourceProfile, SqlTypeKey};
    let typmod = GeometryTypmod {
        family: Some(Family::Point),
        axes: Axes::XY,
        srid: 4326,
    };
    let geometry = typmod.value_type(true);
    let DataType::Geometry(shape) = geometry.data.clone() else {
        unreachable!()
    };
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new(
            "g",
            ValueType {
                data: DataType::Geography(shape),
                nullable: true,
            },
        )
        .with_geometry_typmod(typmod.clone()),
        SqlColumnSchema::new("p", geometry).with_geometry_typmod(typmod),
        SqlColumnSchema::new("mode", ValueType::boolean(true)),
    ];
    let mut identities = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    identities.insert("g".into(), SqlTypeKey::new("public", "geography"));
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "places",
            "places",
            "place:rows",
            columns,
            identities,
        )])
        .unwrap();
    catalog
}

#[test]
fn explicit_geography_sources_and_modes_reach_native_admission() {
    use cugeo_geometry_plan::{DataType, FieldId};
    let catalog = geography_catalog();
    assert!(matches!(
        catalog.tables[0].declaration.fields[1].value_type.data,
        DataType::Geography(_)
    ));
    assert!(catalog.tables[0].geometry_typmods.contains_key(&FieldId(1)));
    for select in options() {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = select;
        for sql in [
            "SELECT id,g FROM places",
            "SELECT ST_MakePoint(0,0)::geography",
            "SELECT ST_Distance(ST_MakePoint(0,0)::geography,ST_MakePoint(1,1)::geography)",
            "SELECT id,ST_Distance(g,g,mode) FROM places WHERE id>0",
            "SELECT id,ST_Distance(p::geography,g,false) FROM places",
            "SELECT a.id,b.id,ST_Distance(a.g,b.g,a.mode) FROM places a LEFT JOIN places b ON a.id=b.id",
            "SELECT id,CASE WHEN mode IS NULL THEN NULL ELSE ST_Distance(g,ST_MakePoint(0,0)::geography,mode) END FROM places",
        ] {
            let planned = plan_file_query(sql, &config, &AnySource, CugeoGeometryCudfDigest256 { bytes: [0x5b;32] }).unwrap_or_else(|error| panic!("{sql}: {error}"));
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            result_stream_agreement(&planned).unwrap();
        }
    }
}

#[test]
fn geography_dwithin_reaches_generic_native_admission() {
    use cugeo_geometry_execution::planning::physical::select::StageImplementation;
    let catalog = geography_catalog();
    for select in options() {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = select;
        for sql in [
            "SELECT ST_DWithin(ST_MakePoint(0,0)::geography,ST_MakePoint(1,1)::geography,1)",
            "SELECT id,ST_DWithin(g,g,1,mode) FROM places",
            "SELECT id,ST_DWithin(g,g,id::float8,mode) FROM places",
            "SELECT id,CASE WHEN mode IS NULL THEN NULL ELSE ST_DWithin(g,p::geography,id::float8,mode) END FROM places",
            "SELECT id FROM places WHERE ST_DWithin(g,ST_MakePoint(0,0)::geography,1)",
            "SELECT id FROM places WHERE ST_DWithin(g,ST_MakePoint(0,0)::geography,1,true)",
            "SELECT id FROM places WHERE ST_DWithin(g,ST_MakePoint(0,0)::geography,1,false)",
            "SELECT id FROM places WHERE ST_DWithin(g,p,1,mode)",
            "SELECT a.id,b.id FROM places a JOIN places b ON ST_DWithin(a.g,b.g,1)",
            "SELECT a.id,b.id FROM places a JOIN places b ON ST_DWithin(a.g,b.g,1,false) AND a.id=b.id",
            "SELECT a.id,b.id FROM places a LEFT JOIN places b ON ST_DWithin(a.g,b.g,1,a.mode)",
            "SELECT a.id,b.id FROM places a,places b WHERE ST_DWithin(a.g,b.p,1,true)",
            "SELECT id FROM places WHERE ST_DWithin(NULL::geography,g,-1)",
            "SELECT id FROM places WHERE ST_DWithin(g,NULL::geography,1)",
            "SELECT id FROM places WHERE ST_DWithin(g,g,NULL)",
            "SELECT id FROM places WHERE ST_DWithin(g,g,1,NULL)",
        ] {
            let planned = plan_file_query(sql, &config, &AnySource, CugeoGeometryCudfDigest256 { bytes: [0x5b;32] })
                .unwrap_or_else(|error| panic!("{sql}: {error}"));
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            result_stream_agreement(&planned).unwrap();
            assert!(planned.selection().stage_plan().unwrap().stages.iter().all(|stage| matches!(
                stage.implementation,
                StageImplementation::Unit | StageImplementation::Read | StageImplementation::Filter |
                StageImplementation::Project | StageImplementation::ConstantJoin |
                StageImplementation::Scalarize | StageImplementation::Aggregate |
                StageImplementation::Sort | StageImplementation::TopK | StageImplementation::Limit |
                StageImplementation::Result | StageImplementation::EquiJoin | StageImplementation::Window
            )), "{sql}: geography has no admitted planar driver or spatial index");
        }
    }
}
