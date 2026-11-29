// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Planner rejection messages are pinned in `planner_rejections.tsv`.

use cugeo_geometry_cases::SwitchWrite;
use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    file_query::{plan_file_query, FileQueryConfig, FileQueryError, InputRoles},
    grouped_request::{GroupedSourceCatalog, RowFilterLiteral},
    planning::physical::select::{
        DemandKind, FamilyRequirement, Fusion, GeometryHints, InputRequirement, SelectOptions,
        SelectedStage, Selection, StageImplementation, StageOutputKind, StagePlan,
    },
};
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlRelationSchema};
use serde::Deserialize;

use crate::{AnySource, NoPushdown, SizedSources};
use std::collections::BTreeSet;
use std::path::PathBuf;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

/// The delivered tables of `sql` planned over `sources`, or none when
/// planning fails.
fn tables(sql: &str, catalog: &SqlCatalog, sources: &impl GroupedSourceCatalog) -> Vec<InputRoles> {
    let config = FileQueryConfig::new(catalog.clone());
    plan_file_query(
        sql,
        &config,
        sources,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .map(|planned| planned.input_roles())
    .unwrap_or_default()
}

/// Whether `sql`'s only Read is filtered at the scan by a text equality: it
/// streams when its source pushes no scan filter. A text-filtered Read is
/// resident (a range read cannot apply the filter).
fn text_filtered_sole_read(sql: &str, catalog: &SqlCatalog) -> bool {
    let unpushed = tables(sql, catalog, &NoPushdown(SizedSources(&[])));
    let pushed = tables(sql, catalog, &AnySource);
    matches!(unpushed.as_slice(), [only] if only.streamed)
        && matches!(
            pushed.as_slice(),
            [only] if matches!(only.row_filter, Some(RowFilterLiteral::Text(_)))
        )
}

/// The Reads an integer scan filter keeps resident although they stream
/// when the source pushes no scan filter. Select declines an integer push
/// where its Read would stream, so there are none.
fn integer_filtered_streamable_reads(sql: &str, catalog: &SqlCatalog) -> Vec<String> {
    let unpushed = tables(sql, catalog, &NoPushdown(SizedSources(&[])));
    tables(sql, catalog, &AnySource)
        .into_iter()
        .filter(|table| {
            !table.streamed && matches!(table.row_filter, Some(RowFilterLiteral::Integer(_)))
        })
        .flat_map(|table| table.reads)
        .filter(|read| {
            unpushed
                .iter()
                .any(|other| other.streamed && other.reads.contains(read))
        })
        .map(|read| format!("{read:?}"))
        .collect()
}

#[derive(Deserialize)]
struct CaseToml {
    parent: String,
    admission: Option<Admission>,
}

#[derive(Deserialize)]
struct Admission {
    outcome: String,
    layer: Option<String>,
}

struct Case {
    id: String,
    parent: String,
    sql: String,
    /// Recorded as passing every Rust layer today (admitted, or rejected natively).
    reaches_native: bool,
}

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn cases() -> Vec<Case> {
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    let mut dirs = Vec::new();
    for family in std::fs::read_dir(root).unwrap() {
        let family = family.unwrap().path();
        if family.is_dir() {
            dirs.extend(
                std::fs::read_dir(family)
                    .unwrap()
                    .map(|d| d.unwrap().path()),
            );
        }
    }
    dirs.sort();
    dirs.into_iter()
        .filter_map(|dir| {
            let text = std::fs::read_to_string(dir.join("case.toml")).ok()?;
            let meta: CaseToml = toml::from_str(&text).unwrap();
            let admission = meta.admission?;
            let reaches_native = matches!(
                (admission.outcome.as_str(), admission.layer.as_deref()),
                ("admit", None) | ("reject", Some("native"))
            );
            Some(Case {
                id: dir.file_name().unwrap().to_string_lossy().into_owned(),
                parent: meta.parent,
                sql: std::fs::read_to_string(dir.join("query.sql")).unwrap(),
                reaches_native,
            })
        })
        .collect()
}

fn plan(sql: &str, catalog: &SqlCatalog, select: SelectOptions) -> Result<Selection, String> {
    plan_with_hints(sql, catalog, select, GeometryHints::new())
}

fn plan_with_hints(
    sql: &str,
    catalog: &SqlCatalog,
    select: SelectOptions,
    hints: GeometryHints,
) -> Result<Selection, String> {
    if !matches!(
        cugeo_geometry_sql::compile(sql, catalog, &SqlLimits::default()),
        CompileOutcome::Compiled(_)
    ) {
        return Err("sql".to_owned());
    }
    planned_with_hints(sql, catalog, select, hints).map_err(|error| error.to_string())
}

/// The selection for `sql`, which compiles, or the planning failure.
fn planned_with_hints(
    sql: &str,
    catalog: &SqlCatalog,
    select: SelectOptions,
    hints: GeometryHints,
) -> Result<Selection, FileQueryError> {
    let mut config = FileQueryConfig::new(catalog.clone());
    config.select = select;
    config.geometry_hints = hints;
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .map(|planned| planned.selection().clone())
}

fn implementations(selection: &Selection) -> Vec<StageImplementation> {
    selection
        .stage_plan()
        .map(|plan| plan.stages.iter().map(|s| s.implementation).collect())
        .unwrap_or_default()
}

/// (family, streamed) of every Read of `input`, in plan order.
fn reads(plan: &StagePlan, input: &str) -> Vec<(Option<FamilyRequirement>, bool)> {
    plan.reads(input)
        .map(|read| (read.uniform(), read.streamed))
        .collect()
}

/// Stage-plan invariants of every staged case: at most one streamed Read, a
/// streamed Read decodes only decided Point and region columns, is no
/// SPATIAL_JOIN's region side nor an undecided observed operand, and keeps no
/// region column as is (`spatial:publish`) unless a stage drops rows, and the
/// trip row side is a
/// streamed Point operand when demanded, even when its rows reach a
/// zero-or-one relation (keyless aggregate, LIMIT <= 1). `sql` is the case's
/// query.
fn check_stage_inputs(id: &str, sql: &str, plan: &StagePlan, failures: &mut Vec<String>) {
    let held = integer_filtered_streamable_reads(sql, &catalog());
    if !held.is_empty() {
        failures.push(format!(
            "{id}: an integer scan filter keeps streamable Reads {held:?} resident"
        ));
    }
    let streamed = plan.inputs.iter().filter(|read| read.streamed).count();
    let only_plain = |read: &InputRequirement| plan.inputs.len() == 1 && read.families.is_empty();
    if streamed > 1
        || plan.inputs.iter().any(|read| {
            read.streamed
                && (read.unread
                    || (!read.per_row_decoded()
                        && !read.per_row_collection_members()
                        && !read.emptiness_point_side()
                        && !only_plain(read)))
        })
    {
        failures.push(format!("{id}: bad streamed reads {:?}", plan.inputs));
    }
    let trip: Vec<_> = plan
        .reads("trip")
        .filter(|read| !read.unread)
        .map(|read| (read.uniform(), read.streamed))
        .collect();
    // A join whose Point side the stage observes decodes its undecided
    // operand Reads with the family-discovering decode, resident.
    let observed = plan
        .stages
        .iter()
        .any(|stage| stage.parameters.get("orientation").map(String::as_str) == Some("observed"));
    // A KNN join's target side is resident.
    let knn_target = plan
        .stages
        .iter()
        .any(|stage| stage.parameters.get("target").map(String::as_str) == Some("trip"));
    let collects = plan.reads("trip").any(|read| {
        read.consumers
            .values()
            .any(|operations| operations.contains(&"spatial:collect"))
    });
    // A trip read that decodes no geometry (COUNT(*), SELECT * or raw WKB
    // bytes) has no family and stays resident beside other Reads; as the
    // plan's only Read it streams unless the scan filters it. When trip is read twice (a self-join, or
    // a scalar subquery over trip), a per-row Point Read may stream beside
    // the other Read when that one is narrowed at the scan
    // (`stage_select_streaming` pins which). Another per-row Point
    // Read, or two other region Reads (a region x region join, whose probe
    // side is a row side), is a second row side: the selected candidate may
    // leave trip resident.
    let others = |family| {
        plan.inputs
            .iter()
            .filter(|read| read.input != "trip" && read.uniform() == Some(family))
            .count()
    };
    let second_row_side =
        others(FamilyRequirement::Point) >= 1 || others(FamilyRequirement::Region) >= 2;
    if !(trip.is_empty()
        || trip == [(None, plan.inputs.len() == 1)]
        || (trip == [(None, false)] && text_filtered_sole_read(sql, &catalog()))
        || (second_row_side && trip == [(Some(FamilyRequirement::Point), false)])
        || (trip.len() > 1
            && trip
                .iter()
                .all(|&(family, streamed)| !streamed || family == Some(FamilyRequirement::Point)))
        || trip == [(Some(FamilyRequirement::Point), true)]
        || (observed && trip == [(Some(FamilyRequirement::Any), false)])
        || (collects && trip == [(Some(FamilyRequirement::Any), true)])
        || (knn_target && trip == [(Some(FamilyRequirement::Region), false)]))
    {
        failures.push(format!("{id}: trip is not a streamed Point read: {trip:?}"));
    }
    // A region side is resident: no streamed Read with a region column is
    // of the input a Point×region SPATIAL_JOIN indexes or one whose sides a
    // SPATIAL_JOIN observes undecided.
    let held = |input: &str| {
        plan.stages.iter().any(|stage| {
            let parameter = |name: &str| stage.parameters.get(name).map(String::as_str);
            parameter("region") == Some(input)
                || (parameter("orientation") == Some("observed")
                    && parameter("operands")
                        .is_some_and(|operands| operands.split(',').any(|o| o == input)))
        })
    };
    if plan.inputs.iter().any(|read| {
        read.streamed
            && read
                .decoded_families()
                .any(|(_, family)| *family == FamilyRequirement::Region)
            && held(&read.input)
    }) {
        failures.push(format!("{id}: a streamed region side {:?}", plan.inputs));
    }
    // A region column the result keeps as is: unless a step drops rows of
    // each chunk first, streaming its Read would hold every decoded page and
    // then join them, so it is resident. Select reads the path from the Read
    // to the result; the stages show only whether the plan drops rows at all.
    let drops_rows = plan.stages.iter().any(|stage| {
        matches!(
            stage.implementation,
            StageImplementation::Filter
                | StageImplementation::Limit
                | StageImplementation::Aggregate
                | StageImplementation::Scalarize
        )
    });
    if !drops_rows
        && plan.inputs.iter().any(|read| {
            read.streamed
                && read.decoded_families().any(|(column, family)| {
                    *family == FamilyRequirement::Region
                        && read
                            .consumers
                            .get(column)
                            .is_some_and(|operations| operations.contains(&"spatial:publish"))
                })
        })
    {
        failures.push(format!(
            "{id}: a streamed region Read the result keeps {:?}",
            plan.inputs
        ));
    }
}

#[test]
fn trip_stream_invariant_distinguishes_zero_and_positive_demand() {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        for limit in [0, 1] {
            let sql =
                format!("SELECT ST_X(ST_GeomFromWKB(t_pickuploc)) AS x FROM trip LIMIT {limit}");
            let selection = plan(&sql, &catalog(), SelectOptions::stage_route(fusion)).unwrap();
            let stage = selection.stage_plan().unwrap();
            assert_eq!(stage.inputs.len(), 1);
            assert_eq!(stage.inputs[0].unread, limit == 0);
            assert_eq!(stage.inputs[0].streamed, limit != 0);
            let mut failures = Vec::new();
            check_stage_inputs(&sql, &sql, stage, &mut failures);
            assert!(failures.is_empty(), "{failures:?}");
            let mut wrong_delivery = stage.clone();
            wrong_delivery.inputs[0].streamed = limit == 0;
            check_stage_inputs(&sql, &sql, &wrong_delivery, &mut failures);
            assert!(
                !failures.is_empty(),
                "wrong delivery escaped the invariant: {sql}"
            );
        }
    }
}

#[test]
fn region_stream_invariant_refuses_a_streamed_region_side() {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let sql = "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z \
                   ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
                   GROUP BY z.z_zonekey";
        let selection = plan(sql, &catalog(), SelectOptions::stage_route(fusion)).unwrap();
        let stage = selection.stage_plan().unwrap();
        let streamed: Vec<_> = stage
            .inputs
            .iter()
            .map(|read| (read.input.as_str(), read.streamed))
            .collect();
        assert_eq!(streamed, [("trip", true), ("zone", false)], "{sql}");
        let mut failures = Vec::new();
        check_stage_inputs(sql, sql, stage, &mut failures);
        assert!(failures.is_empty(), "{failures:?}");
        let mut region_streamed = stage.clone();
        for read in &mut region_streamed.inputs {
            read.streamed = read.input == "zone";
        }
        check_stage_inputs(sql, sql, &region_streamed, &mut failures);
        assert!(
            failures
                .iter()
                .any(|failure| failure.contains("a streamed region side")),
            "a streamed region side escaped the invariant: {failures:?}"
        );
    }
}

/// The invariant refuses a streamed Read whose region column the result
/// keeps. `zone` declares no family here, so its published-only column is a
/// Point column that streams; marking it Region makes the plan one the
/// invariant must refuse, and Select's own choice for a Region column is
/// pinned in `stage_select_region_streaming.rs`.
#[test]
fn region_stream_invariant_refuses_a_streamed_region_the_result_keeps() {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let sql = "SELECT z_zonekey, ST_GeomFromWKB(z_boundary) AS g FROM zone";
        let selection = plan(sql, &catalog(), SelectOptions::stage_route(fusion)).unwrap();
        let stage = selection.stage_plan().unwrap();
        let [zone] = &stage.inputs[..] else {
            panic!("{sql}: {:?}", stage.inputs);
        };
        assert_eq!(
            (zone.uniform(), zone.streamed),
            (Some(FamilyRequirement::Point), true),
            "{sql}"
        );
        assert_eq!(
            zone.consumers.get("z_boundary").map(Vec::as_slice),
            Some(&["spatial:publish"][..]),
            "{sql}"
        );
        let mut failures = Vec::new();
        check_stage_inputs(sql, sql, stage, &mut failures);
        assert!(failures.is_empty(), "{failures:?}");
        let mut kept_streamed = stage.clone();
        kept_streamed.inputs[0]
            .families
            .insert("z_boundary".to_owned(), FamilyRequirement::Region);
        check_stage_inputs(sql, sql, &kept_streamed, &mut failures);
        assert!(
            failures
                .iter()
                .any(|failure| failure.contains("a streamed region Read the result keeps")),
            "a streamed region Read the result keeps escaped the invariant: {failures:?}"
        );
    }
}

fn canonical_sql(query: &str) -> String {
    let path = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR).join(format!(
        "../../tools/spatialbench_generalization/cases/canonical/{query}/query.sql"
    ));
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn canonical_q3_runs_the_generic_filter_and_aggregate() {
    let selection = plan(
        &canonical_sql("q3"),
        &catalog(),
        SelectOptions::stage_route(Fusion::Enabled),
    )
    .unwrap();
    assert_eq!(
        implementations(&selection),
        [
            StageImplementation::Read,
            StageImplementation::Filter,
            StageImplementation::Aggregate,
            StageImplementation::Project,
            StageImplementation::Sort,
            StageImplementation::Result,
        ],
        "{}",
        selection.explain_json()
    );
}

/// Canonical Q1 and Q2 plan generic stages: Q1 FILTER, PROJECT and TOP_K;
/// Q2 its FILTER read by a keyless AGGREGATE.
#[test]
fn canonical_q1_q2_select_their_implementations() {
    let catalog = catalog();
    let on = SelectOptions::stage_route(Fusion::Enabled);
    for (query, expected) in [
        (
            "q1",
            vec![
                StageImplementation::Read,
                StageImplementation::Filter,
                StageImplementation::Project,
                StageImplementation::TopK,
                StageImplementation::Result,
            ],
        ),
        (
            "q2",
            vec![
                StageImplementation::Read,
                StageImplementation::Read,
                StageImplementation::Filter,
                StageImplementation::Project,
                StageImplementation::Limit,
                StageImplementation::Scalarize,
                StageImplementation::ConstantJoin,
                StageImplementation::Filter,
                StageImplementation::Aggregate,
                StageImplementation::Project,
                StageImplementation::Result,
            ],
        ),
    ] {
        let selection = plan(&canonical_sql(query), &catalog, on).unwrap();
        let explain = selection.explain_json();
        eprintln!("{query} explain:\n{explain}");
        let stages = implementations(&selection);
        assert!(!stages.iter().any(|s| s.is_fused()), "{query}:\n{explain}");
        assert_eq!(stages, expected, "{query}:\n{explain}");
        assert!(explain.contains("\"route\": \"stage\""), "{explain}");
        if query == "q1" {
            assert_eq!(
                selection.summary(),
                "stage:READ,FILTER,PROJECT,TOP_K,RESULT"
            );
        }
        let stage_plan = selection.stage_plan().unwrap();
        assert_eq!(
            reads(stage_plan, "trip"),
            [(Some(FamilyRequirement::Point), true)],
            "{query}:\n{explain}"
        );
        let zone = if query == "q2" {
            vec![(Some(FamilyRequirement::Any), false)]
        } else {
            Vec::new()
        };
        assert_eq!(reads(stage_plan, "zone"), zone, "{query}:\n{explain}");
        let (pickup, boundary) = match query {
            "q1" => ("spatial:dwithin|spatial:x|spatial:y|spatial:distance", None),
            _ => ("spatial:intersects", Some("spatial:intersects")),
        };
        assert_eq!(
            consumers(stage_plan, "trip", "t_pickuploc").as_deref(),
            Some(pickup),
            "{query}:\n{explain}"
        );
        assert_eq!(
            consumers(stage_plan, "zone", "z_boundary").as_deref(),
            boundary,
            "{query}:\n{explain}"
        );

        // Forced generic: the same stage route, no fused implementation.
        let generic = plan(
            &canonical_sql(query),
            &catalog,
            SelectOptions::stage_route(Fusion::Disabled),
        )
        .unwrap();
        let generic_stages = implementations(&generic);
        assert!(
            !generic_stages.is_empty(),
            "{query} forced generic is not staged"
        );
        assert!(
            generic_stages.iter().all(|s| !s.is_fused()),
            "{query} forced generic fused:\n{}",
            generic.explain_json()
        );
    }
    // The stage route is the default.
    assert_eq!(
        SelectOptions::default(),
        SelectOptions::stage_route(Fusion::Enabled)
    );
}

/// Canonical Q4, Q6, Q8, Q10 and Q11 select a SPATIAL_JOIN whose one
/// consumer, an AGGREGATE, it carries as a REDUCE term (Q11's second join,
/// over the first join's pairs), with every parameter from the records; the
/// trip is the streamed Point side and every region side is a resident
/// Region Read. Forced generic runs the same joins as SPATIAL_JOIN stages,
/// without terms.
#[test]
fn canonical_s3_queries_select_their_region_implementations() {
    let catalog = catalog();
    let on = SelectOptions::stage_route(Fusion::Enabled);
    for (query, summary, region, anchor, parameters) in [
        (
            "q4",
            "stage:READ,READ,TOP_K,PROJECT,SPATIAL_JOIN,AGGREGATE,PROJECT,SORT,RESULT",
            "zone",
            StageImplementation::SpatialJoin,
            vec![
                ("predicate", "spatial:contains"),
                ("orientation", "region_point"),
                ("join", "inner"),
            ],
        ),
        (
            "q6",
            "stage:READ,READ,FILTER,SPATIAL_JOIN,AGGREGATE,PROJECT,SORT,RESULT",
            "zone",
            StageImplementation::SpatialJoin,
            vec![
                ("predicate", "spatial:contains"),
                ("point_input", "left"),
                ("join", "inner"),
            ],
        ),
        (
            "q8",
            "stage:READ,READ,SPATIAL_JOIN,AGGREGATE,PROJECT,TOP_K,RESULT",
            "building",
            StageImplementation::SpatialJoin,
            vec![
                ("predicate", "spatial:dwithin"),
                ("radius", "0.0045"),
                ("orientation", "point_region"),
            ],
        ),
        (
            "q10",
            "stage:READ,READ,SPATIAL_JOIN,AGGREGATE,PROJECT,TOP_K,RESULT",
            "zone",
            StageImplementation::SpatialJoin,
            vec![("join", "left"), ("point_input", "right")],
        ),
        (
            "q11",
            "stage:READ,READ,READ,SPATIAL_JOIN,SPATIAL_JOIN,AGGREGATE,PROJECT,RESULT",
            "zone",
            StageImplementation::SpatialJoin,
            vec![
                ("predicate", "spatial:contains"),
                ("orientation", "region_point"),
                ("join", "inner"),
            ],
        ),
    ] {
        let selection = plan(&canonical_sql(query), &catalog, on).unwrap();
        let explain = selection.explain_json();
        assert_eq!(selection.summary(), summary, "{query}:\n{explain}");
        let stage_plan = selection.stage_plan().unwrap();
        let (position, stage) = stage_plan
            .stages
            .iter()
            .enumerate()
            .rfind(|(_, stage)| stage.implementation == anchor)
            .unwrap();
        for (name, value) in parameters {
            assert_eq!(
                stage.parameters.get(name).map(String::as_str),
                Some(value),
                "{query} {name}:\n{explain}"
            );
        }
        if anchor == StageImplementation::SpatialJoin {
            let aggregate = &stage_plan.stages[position + 1];
            assert_eq!(aggregate.implementation, StageImplementation::Aggregate);
            assert!(
                stage
                    .demands
                    .iter()
                    .any(|term| term.kind == DemandKind::Reduce),
                "{query}: the join carries a REDUCE term:\n{explain}"
            );
        }
        assert_eq!(
            reads(stage_plan, "trip"),
            [(Some(FamilyRequirement::Point), true)],
            "{query}:\n{explain}"
        );
        let regions = reads(stage_plan, region);
        assert!(
            !regions.is_empty()
                && regions
                    .iter()
                    .all(|read| *read == (Some(FamilyRequirement::Region), false)),
            "{query}: {regions:?}\n{explain}"
        );

        let generic = plan(
            &canonical_sql(query),
            &catalog,
            SelectOptions::stage_route(Fusion::Disabled),
        )
        .unwrap();
        let generic_stages = implementations(&generic);
        let joins = generic_stages
            .iter()
            .filter(|s| **s == StageImplementation::SpatialJoin)
            .count();
        assert_eq!(
            joins,
            if query == "q11" { 2 } else { 1 },
            "{query} forced generic:\n{}",
            generic.explain_json()
        );
        assert!(generic_stages.iter().all(|s| !s.is_fused()));
        let pairs = generic
            .stage_plan()
            .unwrap()
            .stages
            .iter()
            .filter(|stage| stage.implementation == StageImplementation::SpatialJoin)
            .all(|stage| stage.output_kind == StageOutputKind::Pairs);
        assert!(pairs, "{query}: SPATIAL_JOIN must output PAIRS");
    }
    for (query, implementation, output) in [(
        "q9",
        StageImplementation::SpatialJoin,
        StageOutputKind::Pairs,
    )] {
        for options in [on, SelectOptions::stage_route(Fusion::Disabled)] {
            let selection = plan(&canonical_sql(query), &catalog, options).unwrap();
            let stage = selection
                .stage_plan()
                .and_then(|plan| {
                    plan.stages
                        .iter()
                        .find(|stage| stage.implementation == implementation)
                })
                .unwrap_or_else(|| panic!("canonical {query}:\n{}", selection.explain_json()));
            assert_eq!(stage.output_kind, output, "canonical {query}");
        }
    }
}

/// Orientation comes from lineage, never from input position or SQL operand
/// order: the converse predicate, the swapped join inputs and the
/// swapped operands of a symmetric predicate each name the Point side.
/// ST_Within binds as the converse ST_Contains, so its orientation is
/// region_point.
#[test]
fn orientation_comes_from_lineage() {
    let catalog = catalog();
    let on = SelectOptions::default();
    for (case, orientation, point_input) in [
        ("q4-s-contains", "region_point", "right"),
        ("q4-s-join-swap", "region_point", "left"),
        ("q8-s-argswap", "region_point", "left"),
        ("q8-s-join-swap", "point_region", "right"),
        ("q10-s-contains", "region_point", "right"),
        ("q11-s-zone-first", "region_point", "right"),
    ] {
        let case = cases().into_iter().find(|c| c.id == case).unwrap();
        let selection = plan(&case.sql, &catalog, on).unwrap();
        let explain = selection.explain_json();
        let stage_plan = selection
            .stage_plan()
            .unwrap_or_else(|| panic!("{explain}"));
        let fused = stage_plan
            .stages
            .iter()
            .find(|stage| {
                stage.implementation.is_fused()
                    || stage.implementation == StageImplementation::SpatialJoin
            })
            .unwrap_or_else(|| panic!("{}: no join stage\n{explain}", case.id));
        assert_eq!(
            fused.parameters.get("orientation").map(String::as_str),
            Some(orientation),
            "{}:\n{explain}",
            case.id
        );
        assert_eq!(
            fused.parameters.get("point_input").map(String::as_str),
            Some(point_input),
            "{}:\n{explain}",
            case.id
        );
        assert_eq!(
            reads(stage_plan, "trip"),
            [(Some(FamilyRequirement::Point), true)],
            "{}:\n{explain}",
            case.id
        );
    }
}

/// Join order never changes a grouped predicate's meaning, for every grouped
/// predicate and both operand orders: a fused stage keeps its orientation and
/// only the Point input side follows the join; an observed join keeps its
/// bound operand order. ST_Within binds as ST_Contains with its operands
/// exchanged.
#[test]
fn join_swap_keeps_orientation_for_every_grouped_predicate() {
    fn parameter<'a>(stage: &'a SelectedStage, key: &str) -> Option<&'a str> {
        stage.parameters.get(key).map(String::as_str)
    }
    let catalog = catalog();
    let base = "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z \
                ON ST_OP(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
                GROUP BY z.z_zonekey";
    // (SQL name, bound predicate id, fused when the Point is the first SQL
    // operand, fused when the region is, the bound operands exchanged)
    for (op, predicate, point_first_fused, region_first_fused, exchanged) in [
        ("Intersects", "spatial:intersects", true, true, false),
        ("Contains", "spatial:contains", false, true, false),
        ("Within", "spatial:contains", true, false, true),
        ("Covers", "spatial:covers", false, true, false),
        ("CoveredBy", "spatial:covered_by", true, false, false),
    ] {
        for region_first in [false, true] {
            let fused = if region_first {
                region_first_fused
            } else {
                point_first_fused
            };
            for join_swap in [false, true] {
                let mut sql = base.replace("ST_OP", &format!("ST_{op}"));
                if region_first {
                    sql = sql.replace(
                        "ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)",
                        "ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)",
                    );
                }
                if join_swap {
                    sql = sql.replace("trip t JOIN zone z", "zone z JOIN trip t");
                }
                let selection = plan(&sql, &catalog, SelectOptions::default())
                    .unwrap_or_else(|error| panic!("{sql}: {error}"));
                let explain = selection.explain_json();
                let stage_plan = selection
                    .stage_plan()
                    .unwrap_or_else(|| panic!("{sql}:\n{explain}"));
                let expected = StageImplementation::SpatialJoin;
                let stage = stage_plan
                    .stages
                    .iter()
                    .find(|stage| stage.implementation == expected)
                    .unwrap_or_else(|| panic!("{sql}: no {expected:?}\n{explain}"));
                assert_eq!(parameter(stage, "predicate"), Some(predicate), "{sql}");
                let region_first = region_first != exchanged;
                if fused {
                    let orientation = if region_first {
                        "region_point"
                    } else {
                        "point_region"
                    };
                    let point_input = if join_swap { "right" } else { "left" };
                    assert_eq!(parameter(stage, "orientation"), Some(orientation), "{sql}");
                    assert_eq!(parameter(stage, "point_input"), Some(point_input), "{sql}");
                } else {
                    let operands = if region_first {
                        "zone,trip"
                    } else {
                        "trip,zone"
                    };
                    assert_eq!(parameter(stage, "orientation"), Some("observed"), "{sql}");
                    assert_eq!(parameter(stage, "operands"), Some(operands), "{sql}");
                }
            }
        }
    }
}

/// Every case that passes every Rust layer (admitted, or rejected natively)
/// plans as a stage program, and those cases are exactly the cases whose
/// programs `program_identity.tsv` pins.
#[test]
fn every_reaching_case_routes_by_family() {
    let catalog = catalog();
    let on = SelectOptions::stage_route(Fusion::Enabled);
    let mut failures = Vec::new();
    let mut staged = Vec::new();
    for case in cases().iter().filter(|case| case.reaches_native) {
        match plan(&case.sql, &catalog, on) {
            Ok(Selection::Stage(stage_plan)) => {
                check_stage_inputs(&case.id, &case.sql, &stage_plan, &mut failures);
                // Forced generic plans the same case without any fused
                // stage. Where the default plan has none, the forced-generic
                // plan is the same program: tier 2's differential runs the
                // generic route only where `fused()` is not empty or a stage
                // chooses a strategy other than DEFAULT.
                let default = Selection::Stage(stage_plan);
                match plan(
                    &case.sql,
                    &catalog,
                    SelectOptions::stage_route(Fusion::Disabled),
                ) {
                    Ok(Selection::Stage(generic))
                        if generic.stages.iter().all(|s| !s.implementation.is_fused()) =>
                    {
                        let fused = default.fused();
                        let default = default.stage_plan().unwrap();
                        assert_eq!(
                            fused.is_empty(),
                            default.stages.iter().all(|s| !s.implementation.is_fused()),
                            "{}: fused() {fused:?}",
                            case.id
                        );
                        if fused.is_empty()
                            && (generic.stages != default.stages
                                || generic.inputs != default.inputs)
                        {
                            failures.push(format!(
                                "{}: no fused stage, yet forced generic plans differently:\n{}",
                                case.id,
                                Selection::Stage(generic).explain_json()
                            ));
                        }
                    }
                    other => failures.push(format!("{}: forced generic {other:?}", case.id)),
                }
                staged.push(case.id.clone());
            }
            Ok(selection) => failures.push(format!(
                "{} ({}) is on the wrong route:\n{}",
                case.id,
                case.parent,
                selection.explain_json()
            )),
            Err(error) => failures.push(format!(
                "{} ({}) no longer plans: {error}",
                case.id, case.parent
            )),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let staged: BTreeSet<&str> = staged.iter().map(String::as_str).collect();
    let pinned: BTreeSet<&str> = PROGRAM_PINS
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .filter_map(|line| line.split('\t').next())
        .collect();
    assert!(
        !staged.is_empty() && staged == pinned,
        "staged cases differ from the programs pinned in program_identity.tsv; \
         pinned but not staged: {:?}; staged but not pinned: {:?}",
        pinned.difference(&staged).collect::<Vec<_>>(),
        staged.difference(&pinned).collect::<Vec<_>>()
    );
}

/// The generated program pins: one row per case the default planner stages.
const PROGRAM_PINS: &str = include_str!("../program_identity.tsv");

/// Geometry decoded once in a CTE plans Q1's generic chain over the CTE's
/// PROJECT.
#[test]
fn q1_cte_geometry_plans_the_generic_chain() {
    let catalog = catalog();
    let case = cases()
        .into_iter()
        .find(|case| case.id == "q1-s-cte-geom")
        .unwrap();
    let selection = plan(
        &case.sql,
        &catalog,
        SelectOptions::stage_route(Fusion::Enabled),
    )
    .unwrap();
    assert_eq!(
        selection.summary(),
        "stage:READ,PROJECT,FILTER,PROJECT,TOP_K,RESULT"
    );
}

/// Cases recorded as planner rejections that Select nevertheless stages.
/// An entry requires an admission record explaining the discrepancy.
const PLANNER_REJECTED_STAGED: &[(&str, &str)] = &[];

#[test]
fn planner_rejected_s2_cases_take_the_stage_route() {
    let catalog = catalog();
    let on = SelectOptions::stage_route(Fusion::Enabled);
    let mut failures = Vec::new();
    let mut staged = Vec::new();
    for case in cases().iter().filter(|case| !case.reaches_native) {
        match plan(&case.sql, &catalog, on) {
            Ok(Selection::Stage(stage_plan)) => {
                check_stage_inputs(&case.id, &case.sql, &stage_plan, &mut failures);
                staged.push((case.id.clone(), Selection::Stage(stage_plan).summary()));
            }
            Err(_) => {}
            Ok(selection) => failures.push(format!("{}: {}", case.id, selection.summary())),
        }
    }
    let expected: Vec<(String, String)> = PLANNER_REJECTED_STAGED
        .iter()
        .map(|(id, summary)| ((*id).to_owned(), (*summary).to_owned()))
        .collect();
    assert_eq!(staged, expected);
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    let by_id = |id: &str| {
        let case = cases().into_iter().find(|case| case.id == id).unwrap();
        plan(&case.sql, &catalog, on).unwrap()
    };
    // q1-s-derived decodes the trip behind a derived-table Project: the
    // decode is found through pass-through lineage, so the trip is the
    // streamed Point operand (not a plain relational input).
    let derived = by_id("q1-s-derived");
    assert_eq!(
        reads(derived.stage_plan().unwrap(), "trip"),
        [(Some(FamilyRequirement::Point), true)],
        "{}",
        derived.explain_json()
    );
    // A zone read both as the row side and as the constant side keeps one
    // requirement per Read: the row side Point and streamed in a table of its
    // own, the constant side Any and resident, narrowed by its pushed name
    // filter. Loaded as one table (a stream that fits in one chunk), the zone
    // is Any and resident.
    let zones = by_id("nv-pp-zones-in-county");
    assert_eq!(
        reads(zones.stage_plan().unwrap(), "zone"),
        [
            (Some(FamilyRequirement::Point), true),
            (Some(FamilyRequirement::Any), false)
        ],
        "{}",
        zones.explain_json()
    );
    let shared = zones.stage_plan().unwrap().shared_tables();
    assert_eq!(
        shared
            .iter()
            .map(|table| (
                table.input,
                table.decode().uniform(),
                table.decode().streamed
            ))
            .collect::<Vec<_>>(),
        [("zone", Some(FamilyRequirement::Any), false)]
    );
}

#[test]
fn declared_geoparquet_families_steer_select() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    };
    let catalog = catalog();
    let on = SelectOptions::stage_route(Fusion::Enabled);
    let hint = |input: &str, column: &str, mask: u32| {
        GeometryHints::from([((input.to_owned(), column.to_owned()), mask)])
    };
    let q1 = canonical_sql("q1");
    let q2 = canonical_sql("q2");

    // A declared region family for the zone keeps the FILTER and its
    // AGGREGATE.
    let declared_region = plan_with_hints(
        &q2,
        &catalog,
        on,
        hint(
            "zone",
            "z_boundary",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
    )
    .unwrap();
    assert!(
        implementations(&declared_region).ends_with(&[
            StageImplementation::Filter,
            StageImplementation::Aggregate,
            StageImplementation::Project,
            StageImplementation::Result,
        ]),
        "{}",
        declared_region.explain_json()
    );
    // A LineString zone has no stage implementation: NotExecutable.
    let line_zone = planned_with_hints(
        &q2,
        &catalog,
        on,
        hint("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING),
    )
    .unwrap_err();
    let refusal = cugeo_geometry_cases::select_refusal(&q2, &line_zone);
    assert_eq!(refusal.subject, "spatial:intersects", "{line_zone}");
    // The streamed per-row operand must admit Point.
    let polygon_points = planned_with_hints(
        &q1,
        &catalog,
        on,
        hint("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
    )
    .unwrap_err();
    let refusal = cugeo_geometry_cases::select_refusal(&q1, &polygon_points);
    assert_eq!(refusal.subject, "spatial operands", "{polygon_points}");
    assert!(refusal.reason.contains("t_pickuploc"), "{polygon_points}");
    let declared_points = plan_with_hints(
        &q1,
        &catalog,
        on,
        hint("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    )
    .unwrap();
    assert_eq!(
        declared_points.summary(),
        "stage:READ,FILTER,PROJECT,TOP_K,RESULT"
    );
}

/// `SPATIAL_CASES_SELECT_DUMP=<file>` writes every case's Select summary
/// (route and stage implementations, or the planner rejection) for the
/// case -> implementation table, then fails; unset, the test does nothing.
#[test]
fn select_dump() {
    let Some(path) = cugeo_geometry_cases::switch("SPATIAL_CASES_SELECT_DUMP") else {
        return;
    };
    let catalog = catalog();
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    let mut dirs = Vec::new();
    for family in std::fs::read_dir(root).unwrap() {
        let family = family.unwrap().path();
        if family.is_dir() {
            dirs.extend(
                std::fs::read_dir(family)
                    .unwrap()
                    .map(|d| d.unwrap().path()),
            );
        }
    }
    dirs.sort();
    let mut out = String::new();
    for dir in dirs {
        let Ok(sql) = std::fs::read_to_string(dir.join("query.sql")) else {
            continue;
        };
        let meta: CaseToml =
            toml::from_str(&std::fs::read_to_string(dir.join("case.toml")).unwrap()).unwrap();
        let id = dir.file_name().unwrap().to_string_lossy().into_owned();
        let recorded = meta
            .admission
            .map(|a| {
                format!(
                    "{}{}",
                    a.outcome,
                    a.layer.map(|l| format!("@{l}")).unwrap_or_default()
                )
            })
            .unwrap_or_default();
        let observed = match plan(&sql, &catalog, SelectOptions::default()) {
            Ok(selection) => {
                let fused = selection
                    .stage_plan()
                    .map(|plan| {
                        plan.fusion_decisions
                            .iter()
                            .filter(|d| !d.fused)
                            .map(|d| format!("{:?}: {}", d.implementation, d.reason))
                            .collect::<Vec<_>>()
                            .join("; ")
                    })
                    .unwrap_or_default();
                let detail = selection
                    .stage_plan()
                    .map(|plan| {
                        plan.stages
                            .iter()
                            .enumerate()
                            .map(|(index, stage)| {
                                format!(
                                    "{index}:{:?}<{:?}>{:?}",
                                    stage.implementation, stage.inputs, stage.parameters
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(" | ")
                    })
                    .unwrap_or_default();
                format!("{}\t{fused}\t{detail}", selection.summary())
            }
            Err(error) => format!("error\t{}", error.replace('\n', " ")),
        };
        out.push_str(&format!("{id}\t{}\t{recorded}\t{observed}\n", meta.parent));
    }
    cugeo_geometry_cases::write_then_fail(vec![SwitchWrite {
        switch: "SPATIAL_CASES_SELECT_DUMP",
        path: path.into(),
        contents: out,
    }]);
}

/// A grouped point×region aggregate whose Point input is another spatial
/// join's PAIRS (a chained join) is not fused: the region reduction streams
/// source rows. The default plan equals the forced-generic plan.
#[test]
fn chained_point_input_runs_generic() {
    let catalog = catalog();
    let sql = "SELECT d.z_zonekey, COUNT(*) AS trips FROM trip t \
               JOIN zone p ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(p.z_boundary)) \
               JOIN zone d ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(d.z_boundary)) \
               GROUP BY d.z_zonekey";
    let default = plan(sql, &catalog, SelectOptions::stage_route(Fusion::Enabled)).unwrap();
    let generic = plan(sql, &catalog, SelectOptions::stage_route(Fusion::Disabled)).unwrap();
    let explain = default.explain_json();
    assert!(
        implementations(&default).iter().all(|s| !s.is_fused()),
        "{explain}"
    );
    assert_eq!(
        implementations(&default)
            .iter()
            .filter(|s| **s == StageImplementation::SpatialJoin)
            .count(),
        2,
        "{explain}"
    );
    assert_eq!(implementations(&default), implementations(&generic));
    assert_eq!(default.summary(), generic.summary());
}

/// A plan's only Read that decodes no geometry streams, unless its rows
/// reach a SCALARIZE (a constant side) or both inputs of one join (a CTE
/// joined to itself, whose build side must be resident).
#[test]
fn only_plain_read_streams_unless_a_join_reads_it_twice() {
    let catalog = catalog();
    let streamed = |sql: &str| {
        let selection = plan(sql, &catalog, SelectOptions::stage_route(Fusion::Disabled)).unwrap();
        reads(selection.stage_plan().unwrap(), "trip")
    };
    assert_eq!(
        streamed("SELECT t.t_custkey, COUNT(*) AS n FROM trip t GROUP BY t.t_custkey"),
        [(None, true)]
    );
    assert_eq!(
        streamed(
            "WITH s AS (SELECT t.t_tripkey AS k, t.t_fare AS f FROM trip t) \
             SELECT COUNT(*) AS n FROM s WHERE s.f >= (SELECT MAX(u.f) FROM s u)"
        ),
        [(None, false)]
    );
    assert_eq!(
        streamed(
            "WITH s AS (SELECT t.t_tripkey AS k, t.t_fare AS f FROM trip t) \
             SELECT COUNT(*) AS n FROM s a JOIN (SELECT b.k FROM s b WHERE b.f > 0.0185) x \
             ON a.k = x.k"
        ),
        [(None, false)]
    );
}

/// Orientation evidence that disagrees: a declared family decides; without
/// one, a predicate direction that contradicts plain grouping keys of one
/// operand's Read leaves the sides undecided, so the SPATIAL_JOIN stage
/// observes them (never a guessed side, never a fused stage), while a
/// computed key of the Point side (a bucketed timestamp) is no region
/// evidence.
/// With join sides decided by declared families only (the retry after the
/// data refused an evidence-chosen side), a join that predicate direction or
/// grouping keys would orient is an observed SPATIAL_JOIN over two
/// family-discovering, resident Reads; a declared family still decides.
#[test]
fn declared_only_join_sides_observe_evidence_decided_joins() {
    use cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    let catalog = catalog();
    let observing = SelectOptions::stage_route(Fusion::Enabled).observing_join_sides();
    let evidence = SelectOptions::stage_route(Fusion::Enabled);
    let queries = [
        // Predicate direction.
        "SELECT COUNT(*) AS n FROM trip t JOIN zone z \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        "SELECT COUNT(*) AS n FROM zone z JOIN trip t \
         ON ST_Contains(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        // Grouping keys.
        "SELECT t.t_tripkey AS k, COUNT(*) AS n FROM trip t JOIN zone z \
         ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         GROUP BY t.t_tripkey",
        "SELECT z.z_zonekey AS k, COUNT(t.t_tripkey) AS n FROM zone z LEFT JOIN trip t \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         GROUP BY z.z_zonekey",
    ];
    for sql in queries {
        let decided = plan(sql, &catalog, evidence).unwrap();
        let decided_plan = decided
            .stage_plan()
            .unwrap_or_else(|| panic!("{sql}:\n{}", decided.explain_json()));
        assert!(
            decided_plan
                .inputs
                .iter()
                .all(|read| read.families.values().all(|f| *f != FamilyRequirement::Any)),
            "{sql}:\n{}",
            decided.explain_json()
        );
        let selection = plan(sql, &catalog, observing).unwrap();
        let explain = selection.explain_json();
        let stage_plan = selection
            .stage_plan()
            .unwrap_or_else(|| panic!("{sql}:\n{explain}"));
        assert!(
            stage_plan
                .stages
                .iter()
                .all(|s| !s.implementation.is_fused()),
            "{sql}:\n{explain}"
        );
        let join = stage_plan
            .stages
            .iter()
            .find(|s| s.implementation == StageImplementation::SpatialJoin)
            .unwrap_or_else(|| panic!("{sql}:\n{explain}"));
        assert_eq!(
            join.parameters.get("orientation").map(String::as_str),
            Some("observed"),
            "{sql}:\n{explain}"
        );
        for input in ["trip", "zone"] {
            assert_eq!(
                reads(stage_plan, input),
                [(Some(FamilyRequirement::Any), false)],
                "{sql}:\n{explain}"
            );
        }
        // A declared Point trip still decides the sides.
        let declared = plan_with_hints(
            sql,
            &catalog,
            observing,
            GeometryHints::from([(
                ("trip".to_owned(), "t_pickuploc".to_owned()),
                CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            )]),
        )
        .unwrap();
        let explain = declared.explain_json();
        let stage_plan = declared.stage_plan().unwrap_or_else(|| panic!("{explain}"));
        assert_eq!(
            reads(stage_plan, "trip").first().map(|read| read.0),
            Some(Some(FamilyRequirement::Point)),
            "{sql}:\n{explain}"
        );
    }
}

#[test]
fn conflicting_orientation_evidence_plans_an_observed_spatial_join() {
    use cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    let catalog = catalog();
    let on = SelectOptions::stage_route(Fusion::Enabled);
    let join = |predicate: &str, key: &str| {
        format!(
            "SELECT {key} AS k, COUNT(*) AS n FROM trip t JOIN zone z \
             ON {predicate}(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
             GROUP BY {key}"
        )
    };
    let observed = |sql: &str| {
        let selection = plan(sql, &catalog, on).unwrap();
        let explain = selection.explain_json();
        let stage_plan = selection
            .stage_plan()
            .unwrap_or_else(|| panic!("{sql}:\n{explain}"));
        assert!(
            stage_plan
                .stages
                .iter()
                .all(|s| !s.implementation.is_fused()),
            "{sql}:\n{explain}"
        );
        let join = stage_plan
            .stages
            .iter()
            .find(|s| s.implementation == StageImplementation::SpatialJoin)
            .unwrap_or_else(|| panic!("{sql}:\n{explain}"));
        for parameter in ["orientation", "point", "region"] {
            assert_eq!(
                join.parameters.get(parameter).map(String::as_str),
                Some("observed"),
                "{sql}:\n{explain}"
            );
        }
        for input in ["trip", "zone"] {
            assert_eq!(
                reads(stage_plan, input),
                [(Some(FamilyRequirement::Any), false)],
                "{sql}:\n{explain}"
            );
        }
    };
    // Contains(t, z) says the trip is the region side; the zone keys say the
    // zone is.
    for predicate in ["ST_Contains", "ST_Covers"] {
        let sql = join(predicate, "z.z_zonekey");
        observed(&sql);
        // A declared Point trip decides: a generic join evaluates the
        // predicate as written (no Point-first region reduction).
        let declared = plan_with_hints(
            &sql,
            &catalog,
            on,
            GeometryHints::from([(
                ("trip".to_owned(), "t_pickuploc".to_owned()),
                CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            )]),
        )
        .unwrap();
        let explain = declared.explain_json();
        let stage_plan = declared.stage_plan().unwrap_or_else(|| panic!("{explain}"));
        let join = stage_plan
            .stages
            .iter()
            .find(|s| s.implementation == StageImplementation::SpatialJoin)
            .unwrap_or_else(|| panic!("{explain}"));
        assert_eq!(
            join.parameters.get("point").map(String::as_str),
            Some("trip"),
            "{explain}"
        );
        assert_eq!(
            join.parameters.get("orientation").map(String::as_str),
            Some("point_region"),
            "{explain}"
        );
    }
    // Direction and keys agree: the join's roles are decided, and its
    // AGGREGATE is its REDUCE consumer.
    let agree = plan(&join("ST_Within", "z.z_zonekey"), &catalog, on).unwrap();
    let decided = agree
        .stage_plan()
        .and_then(|plan| {
            plan.stages
                .iter()
                .find(|s| s.implementation == StageImplementation::SpatialJoin)
        })
        .unwrap_or_else(|| panic!("{}", agree.explain_json()));
    assert!(
        decided.parameters.get("orientation").map(String::as_str) == Some("region_point")
            && decided
                .demands
                .iter()
                .any(|term| term.kind == DemandKind::Reduce),
        "{}",
        agree.explain_json()
    );
    // A plain key of the Point side contradicts Within(t, z).
    observed(&join("ST_Within", "t.t_custkey"));
    // A computed key of the Point side names no region.
    let bucketed = plan(
        &join("ST_Within", "DATE_TRUNC('month', t.t_pickuptime)"),
        &catalog,
        on,
    )
    .unwrap();
    let explain = bucketed.explain_json();
    let stage_plan = bucketed.stage_plan().unwrap_or_else(|| panic!("{explain}"));
    assert_eq!(
        reads(stage_plan, "trip"),
        [(Some(FamilyRequirement::Point), true)],
        "{explain}"
    );
}

const REJECTIONS: &str = include_str!("../planner_rejections.tsv");

/// Every case the planner rejects (after SQL compilation) is rejected with
/// the pinned stage and message: a plan no stage implementation executes is
/// `NotExecutable{subject}: reason`, never a fall-through to another route.
/// `SPATIAL_CASES_REJECTIONS_DUMP=<file>` writes the observed table and fails
/// without comparing.
#[test]
fn planner_rejection_messages_are_pinned() {
    let catalog = catalog();
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    let mut dirs = Vec::new();
    for family in std::fs::read_dir(root).unwrap() {
        let family = family.unwrap().path();
        if family.is_dir() {
            dirs.extend(
                std::fs::read_dir(family)
                    .unwrap()
                    .map(|d| d.unwrap().path()),
            );
        }
    }
    dirs.sort();
    let mut observed = String::new();
    for dir in dirs {
        let Ok(sql) = std::fs::read_to_string(dir.join("query.sql")) else {
            continue;
        };
        let Err(error) = plan(&sql, &catalog, SelectOptions::default()) else {
            continue;
        };
        if error == "sql" {
            continue;
        }
        let id = dir.file_name().unwrap().to_string_lossy().into_owned();
        observed.push_str(&format!("{id}\t{}\n", error.replace('\n', " ")));
    }
    if let Some(path) = cugeo_geometry_cases::switch("SPATIAL_CASES_REJECTIONS_DUMP") {
        cugeo_geometry_cases::write_then_fail(vec![SwitchWrite {
            switch: "SPATIAL_CASES_REJECTIONS_DUMP",
            path: path.into(),
            contents: observed.clone(),
        }]);
    }
    assert!(
        observed
            .lines()
            .all(|line| !line.contains("no supported execution shape")),
        "{observed}"
    );
    let diff = REJECTIONS
        .lines()
        .zip(observed.lines())
        .filter(|(pinned, seen)| pinned != seen)
        .map(|(pinned, seen)| format!("pinned:   {pinned}\nobserved: {seen}"))
        .collect::<Vec<_>>();
    assert!(
        diff.is_empty() && REJECTIONS.lines().count() == observed.lines().count(),
        "planner rejections changed; regenerate planner_rejections.tsv deliberately:\n{}",
        diff.join("\n")
    );
}

/// The spatial operators consuming `column` of `input`'s one table; `None`
/// when `input` is not read.
fn consumers(plan: &StagePlan, input: &str, column: &str) -> Option<String> {
    let tables = plan.tables();
    match tables
        .iter()
        .filter(|table| table.input == input)
        .collect::<Vec<_>>()[..]
    {
        [] => None,
        [table] => table.consumers(column),
        _ => panic!("{input} loads more than one table"),
    }
}
