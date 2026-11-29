// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded plan fingerprints use `SNAPSHOT_PROFILE`; do not regenerate
//! them to accept a reshaped plan. `compiled-cases.json` pins compilation.
//! Generate snapshots with
//! `SPATIAL_CASES_WRITE_PLAN_FINGERPRINTS=1 cargo test -p cugeo-geometry-cases --test cases normalize_tripwire`.
//! A plan that decodes WKB with one-argument `ST_GeomFromWKB` types it with an
//! Unknown CRS; `content-identity-reshapes.json` pins its current fingerprint.

use cugeo_geometry_cases::SwitchWrite;
use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::Selection,
};
use cugeo_geometry_plan::CanonicalPlan;
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlRelationSchema};
use serde::Deserialize;
use std::{collections::BTreeMap, path::PathBuf};

/// The semantic profile id the snapshots were bound under.
const SNAPSHOT_PROFILE: &str = "postgis:3.5.2:geometry:xy";
/// Named current shapes from registered property and operation definitions.
const CONTENT_IDENTITIES: &str = include_str!("../fixtures/content-identity-reshapes.json");
const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

const RESHAPED: &[&str] = &[
    "nv-idiom-zone-box-dropoffs",
    "q6",
    "q6-p-empty-bbox",
    "q6-p-small-bbox",
    "q6-p-world-bbox",
    "q6-s-contains",
    "q6-s-envelope",
    "q6-s-join-on",
    "q6-s-pred-order",
    "q6-x-dropoff",
    "q6-x-subtype-filter",
];

const RETIRED: &[&str] = &["Q4", "Q5", "Q6", "Q8", "Q10", "Q11", "Q12"];

const PLACED: &[&str] = &[
    "nv-empty-knn-no-probes",
    "nv-empty-pip-zone-filter",
    "nv-idiom-cross-county-count",
    "nv-idiom-zone-box-dropoffs",
    "nv-knn-zone-to-building-k1",
    "nv-mix-customer-filter-pip",
    "nv-multi-od-matrix",
    "nv-multi-pickup-zone-dropoff-knn",
    "nv-multi-zone-building-trip",
    "nv-pip-anti-join-empty-zones",
    "nv-pip-avg-duration-dropoff-left",
    "nv-pip-county-avg-fare",
    "nv-pip-having",
    "nv-pip-intra-zone-trips",
    "nv-pp-building-zone-overlap-area",
    "nv-self-same-customer-close",
    "nv-self-zone-subtype-nesting",
    "nv-shape-dropoff-q11-same-zone",
    "nv-shape-few-polygons-dwithin",
    "nv-shape-microhoods-only-q10",
    "nv-shape-sampled-trips-lt",
    "nv-shape-tiny-probe-all-zones",
    "q2-s-join",
];

const NARROWED: &[&str] = &["nv-pp-zones-in-county", "nv-shape-zero-radius"];

/// Whether two Reads of one input keep different source fields.
fn reads_one_input_apart(plan: &CanonicalPlan) -> bool {
    use cugeo_geometry_plan::{BoundRelationKind, FieldId, FieldLineage};
    use std::collections::BTreeSet;
    let mut reads: BTreeMap<&str, Vec<BTreeSet<FieldId>>> = BTreeMap::new();
    for relation in &plan.graph().relations {
        let BoundRelationKind::Read { input, .. } = &relation.kind else {
            continue;
        };
        let fields = relation
            .fields
            .iter()
            .filter_map(|field| match &field.lineage {
                FieldLineage::Input { field, .. } => Some(*field),
                _ => None,
            })
            .collect();
        reads.entry(input).or_default().push(fields);
    }
    reads
        .values()
        .any(|fields| fields.iter().skip(1).any(|other| *other != fields[0]))
}

const FOLDED: &[&str] = &[
    "nv-idiom-building-overlap-area",
    "nv-idiom-straight-line-efficiency",
    "q7",
    "q7-p-limit0",
    "q7-p-limit1",
    "q7-p-limit1000",
    "q7-s-alias",
    "q7-s-inline",
    "q7-s-makeline-swap",
    "q7-s-sci-literal",
    "q7-x-asc",
    "q7-x-distance",
    "q7-x-filter",
    "q7-x-nulls-first",
    "q9",
    "q9-p-limit10",
    "q9-p-limit1000",
    "q9-s-argswap",
    "q9-s-gt",
    "q9-s-single-cte",
    "q9-x-neq",
    "q9-x-order-overlap",
];

/// The SQL of a `FOLDED` case with its integer zero comparands written as
/// float8 literals.
fn float8_zeros(id: &str, sql: &str) -> String {
    let written = sql
        .replace(", 0)", ", 0.0)")
        .replace("= 0 THEN", "= 0.0 THEN");
    assert_ne!(written, sql, "{id}: no integer zero comparand");
    written
}

/// `(case, parent)`: Normalize binds the case exactly as its parent.
const NORMALIZED: &[(&str, &str, &str)] = &[
    ("q1-s-argswap", "q1", "N5 symmetric operand order"),
    (
        "q2-s-argswap",
        "q2",
        "N5 symmetric operand order (scalar subquery)",
    ),
    ("q2-s-count1", "q2", "N6 COUNT(1)"),
    ("q2-s-eq-swap", "q2", "N4 equality orientation"),
    ("q3-s-argswap", "q3", "N5 symmetric operand order"),
    ("q5-s-comma-join", "q5", "N8 comma join plus WHERE"),
];

const REGION: &str = ", ST_GeomFromWKB(z.z_boundary))";

/// `ST_Intersects(c, ST_GeomFromWKB(z.z_boundary))` becomes
/// `ST_Intersects(ST_GeomFromWKB(z.z_boundary), c)`.
fn swap_region_operands(id: &str, sql: &str) -> String {
    let start = sql
        .find("ST_Intersects(")
        .unwrap_or_else(|| panic!("{id}: no ST_Intersects call"))
        + "ST_Intersects(".len();
    let end = start
        + sql[start..]
            .find(REGION)
            .unwrap_or_else(|| panic!("{id}: no constant-first region Intersects"));
    format!(
        "{}ST_GeomFromWKB(z.z_boundary), {}){}",
        &sql[..start],
        &sql[start..end],
        &sql[end + REGION.len()..]
    )
}

/// `sql` with each `ST_Within(a, b)` written `ST_Contains(b, a)`, the plan
/// produced by the Within converse rewrite. Operands split at top-level commas outside quoted literals.
fn converse_within(id: &str, sql: &str) -> String {
    const WITHIN: &str = "ST_Within(";
    let mut written = String::with_capacity(sql.len());
    let mut rest = sql;
    while let Some(start) = rest.find(WITHIN) {
        written.push_str(&rest[..start]);
        rest = &rest[start + WITHIN.len()..];
        let (mut depth, mut quoted, mut comma, mut end) = (0usize, false, None, None);
        for (at, byte) in rest.bytes().enumerate() {
            match byte {
                b'\'' => quoted = !quoted,
                _ if quoted => {}
                b'(' => depth += 1,
                b')' if depth == 0 => {
                    end = Some(at);
                    break;
                }
                b')' => depth -= 1,
                b',' if depth == 0 => comma = Some(at),
                _ => {}
            }
        }
        let (comma, end) = comma
            .zip(end)
            .unwrap_or_else(|| panic!("{id}: unbalanced ST_Within call"));
        written.push_str(&format!(
            "ST_Contains({}, {})",
            rest[comma + 1..end].trim(),
            rest[..comma].trim()
        ));
        rest = &rest[end + 1..];
    }
    written.push_str(rest);
    written
}

#[derive(Deserialize)]
struct CaseToml {
    parent: String,
    class: Option<String>,
    admission: Option<Admission>,
}

#[derive(Deserialize)]
struct Admission {
    outcome: String,
}

fn cases_root() -> PathBuf {
    PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases")
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("tests/fixtures")
        .join(name)
}

fn all_cases() -> Vec<(String, String, bool, String)> {
    let mut cases = Vec::new();
    for family in std::fs::read_dir(cases_root()).expect("case table directory") {
        let family = family.unwrap().path();
        if !family.is_dir() {
            continue;
        }
        for case in std::fs::read_dir(family).unwrap() {
            let dir = case.unwrap().path();
            let id = dir.file_name().unwrap().to_string_lossy().into_owned();
            let meta: CaseToml =
                toml::from_str(&std::fs::read_to_string(dir.join("case.toml")).unwrap())
                    .unwrap_or_else(|error| panic!("{id}/case.toml: {error}"));
            let admitted = meta
                .admission
                .as_ref()
                .is_some_and(|admission| admission.outcome == "admit");
            let sql = std::fs::read_to_string(dir.join("query.sql")).unwrap();
            let routed =
                (admitted || meta.class.as_deref() == Some("canonical")) && !staged_by_select(&sql);
            cases.push((id, sql, routed, meta.parent));
        }
    }
    cases.sort();
    cases
}

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// Whether the default planner plans this SQL as a stage program.
fn staged_by_select(sql: &str) -> bool {
    plan_file_query(
        sql,
        &FileQueryConfig::new(catalog()),
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .is_ok_and(|planned| matches!(planned.selection(), Selection::Stage(_)))
}

/// The plan `plan_file_query` sees for this SQL, if it compiles.
fn try_plan(sql: &str, catalog: &SqlCatalog) -> Option<CanonicalPlan> {
    match cugeo_geometry_sql::compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => Some(compiled.plan),
        _ => None,
    }
}

fn plan(id: &str, sql: &str, catalog: &SqlCatalog) -> CanonicalPlan {
    try_plan(sql, catalog).unwrap_or_else(|| panic!("{id}: does not compile"))
}

fn read(name: &str) -> BTreeMap<String, String> {
    serde_json::from_str(&std::fs::read_to_string(fixture(name)).unwrap()).unwrap()
}

fn fingerprint_write(name: &str, fingerprints: &BTreeMap<&str, String>) -> SwitchWrite {
    SwitchWrite {
        switch: "SPATIAL_CASES_WRITE_PLAN_FINGERPRINTS",
        path: fixture(name),
        contents: serde_json::to_string_pretty(fingerprints).unwrap() + "\n",
    }
}

#[test]
fn normalize_leaves_every_compiled_plan_unchanged() {
    let catalog = catalog();
    let cases = all_cases();
    let routed: BTreeMap<&str, bool> = cases
        .iter()
        .map(|(id, _, routed, _)| (id.as_str(), *routed))
        .collect();
    let retired: BTreeMap<&str, bool> = cases
        .iter()
        .map(|(id, _, _, parent)| (id.as_str(), RETIRED.contains(&parent.as_str())))
        .collect();
    let routed_cases: Vec<&str> = routed
        .iter()
        .filter(|(_, routed)| **routed)
        .map(|(id, _)| *id)
        .collect();
    assert!(routed_cases.is_empty(), "routed cases: {routed_cases:?}");
    let sql: BTreeMap<&str, &str> = cases
        .iter()
        .map(|(id, sql, _, _)| (id.as_str(), sql.as_str()))
        .collect();
    let plans: BTreeMap<&str, CanonicalPlan> = sql
        .iter()
        .filter_map(|(id, sql)| Some((*id, try_plan(sql, &catalog)?)))
        .collect();
    let observed: BTreeMap<&str, String> = plans
        .iter()
        .map(|(id, plan)| (*id, plan.plan_fingerprint_under_profile(SNAPSHOT_PROFILE)))
        .collect();
    let swapped: BTreeMap<&str, String> = RESHAPED
        .iter()
        .filter(|id| !retired[**id])
        .map(|id| {
            let sql = swap_region_operands(id, sql[id]);
            (
                *id,
                plan(id, &sql, &catalog).plan_fingerprint_under_profile(SNAPSHOT_PROFILE),
            )
        })
        .collect();

    if cugeo_geometry_cases::switch("SPATIAL_CASES_WRITE_PLAN_FINGERPRINTS")
        .is_some_and(|value| value == "1")
    {
        cugeo_geometry_cases::write_then_fail(vec![
            fingerprint_write("plan-fingerprints.json", &observed),
            fingerprint_write("plan-fingerprints-swapped.json", &swapped),
        ]);
    }

    let recorded = read("plan-fingerprints.json");
    if cugeo_geometry_cases::switch("SPATIAL_CASES_WRITE_CONTENT_IDENTITIES")
        .is_some_and(|value| value == "1")
    {
        let identities: BTreeMap<_, _> = observed
            .iter()
            .filter(|(id, fingerprint)| {
                !retired[**id]
                    && recorded
                        .get(**id)
                        .is_some_and(|expected| expected != *fingerprint)
            })
            .collect();
        assert!(!identities.is_empty(), "no content-identity reshapes");
        cugeo_geometry_cases::write_then_fail(vec![SwitchWrite {
            switch: "SPATIAL_CASES_WRITE_CONTENT_IDENTITIES",
            path: fixture("content-identity-reshapes.json"),
            contents: serde_json::to_string_pretty(&identities).unwrap() + "\n",
        }]);
    }
    let identity_reshapes: BTreeMap<String, String> =
        serde_json::from_str(CONTENT_IDENTITIES).unwrap();
    assert!(
        !identity_reshapes.is_empty(),
        "named content-identity reshapes required"
    );
    for (id, expected) in &identity_reshapes {
        assert!(
            !retired[id.as_str()],
            "{id}: a retired fingerprint was repinned"
        );
        assert_ne!(
            recorded.get(id),
            Some(expected),
            "{id}: content identity did not reshape this fingerprint"
        );
        assert_eq!(
            observed.get(id.as_str()),
            Some(expected),
            "{id}: content-identity reshape differs"
        );
    }

    let recorded_swapped = read("plan-fingerprints-swapped.json");
    let normalized: BTreeMap<&str, &str> = NORMALIZED
        .iter()
        .map(|(case, parent, _)| (*case, *parent))
        .collect();
    let mut failures = Vec::new();
    for (id, fingerprint) in &observed {
        if retired[id] {
            continue;
        }
        let Some(expected) = recorded.get(*id) else {
            if routed[id]
                && !recorded.iter().any(|(known, plan)| {
                    routed.get(known.as_str()) == Some(&true) && plan == fingerprint
                })
            {
                failures.push(format!(
                    "{id}: newly routed plan equals no recorded routed plan"
                ));
            }
            continue;
        };
        if let Some(parent) = normalized.get(id) {
            if fingerprint == expected
                || identity_reshapes
                    .get(*parent)
                    .or_else(|| recorded.get(*parent))
                    != Some(fingerprint)
            {
                failures.push(format!(
                    "{id}: does not bind as the recorded plan of {parent}"
                ));
            }
            continue;
        }
        if sql[id].contains("ST_Within(") {
            if fingerprint == expected {
                failures.push(format!("{id}: spells ST_Within but is unchanged"));
            }
            let written = converse_within(id, sql[id]);
            if plan(id, &written, &catalog).plan_fingerprint_under_profile(SNAPSHOT_PROFILE)
                != *fingerprint
            {
                failures.push(format!(
                    "{id}: plan is not the plan with ST_Within written as the converse ST_Contains"
                ));
            }
            if !PLACED.contains(id) {
                continue;
            }
        }
        if PLACED.contains(id) {
            if fingerprint == expected {
                failures.push(format!("{id}: listed as placed by N8 but unchanged"));
            }
            if routed[id] {
                failures.push(format!("{id}: a routed plan was reshaped by N8"));
            }
            continue;
        }
        if NARROWED.contains(id) {
            if fingerprint == expected {
                failures.push(format!("{id}: listed as narrowed by N12 but unchanged"));
            }
            if !reads_one_input_apart(&plans[id]) {
                failures.push(format!(
                    "{id}: no two Reads of one input keep different fields"
                ));
            }
            if routed[id] {
                failures.push(format!("{id}: a routed plan was reshaped by N12"));
            }
            continue;
        }
        if FOLDED.contains(id) {
            if fingerprint == expected {
                failures.push(format!("{id}: listed as folded by N10 but unchanged"));
            }
            let written = float8_zeros(id, sql[id]);
            if plan(id, &written, &catalog).plan_fingerprint_under_profile(SNAPSHOT_PROFILE)
                != *fingerprint
            {
                failures.push(format!(
                    "{id}: folded plan is not the plan with float8 zero literals"
                ));
            }
            continue;
        }
        if !RESHAPED.contains(id) {
            if fingerprint != identity_reshapes.get(*id).unwrap_or(expected) {
                failures.push(format!(
                    "{id}: plan changed ({})",
                    if routed[id] {
                        "routed"
                    } else {
                        "rejected downstream"
                    }
                ));
            }
            continue;
        }
        if fingerprint == expected {
            failures.push(format!("{id}: listed as reshaped but unchanged"));
        }
        if recorded_swapped.get(*id) != Some(fingerprint) || swapped[id] != *fingerprint {
            failures.push(format!(
                "{id}: reshaped plan is not the recorded plan with the region operands exchanged"
            ));
        }
    }
    if !plans["q6"].semantically_equivalent(&plans["q6-s-argswap"]) {
        failures.push("q6: not the plan of q6-s-argswap".into());
    }
    for id in recorded.keys() {
        if !observed.contains_key(id.as_str()) {
            failures.push(format!("{id}: recorded plan no longer compiles"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} compiled plans failed the tripwire:\n{}",
        failures.len(),
        observed.len(),
        failures.join("\n")
    );
}

/// A case that compiled keeps compiling. Every compiling case is listed, so
/// a newly compiling case is added on purpose (the writer only adds).
#[test]
fn every_listed_case_still_compiles() {
    let catalog = catalog();
    let compiling: std::collections::BTreeSet<String> = all_cases()
        .into_iter()
        .filter(|(_, sql, _, _)| try_plan(sql, &catalog).is_some())
        .map(|(id, _, _, _)| id)
        .collect();
    let path = fixture("compiled-cases.json");
    let listed: std::collections::BTreeSet<String> =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    if cugeo_geometry_cases::switch("SPATIAL_CASES_WRITE_COMPILED_CASES")
        .is_some_and(|value| value == "1")
    {
        let all: Vec<&String> = listed.union(&compiling).collect();
        cugeo_geometry_cases::write_then_fail(vec![SwitchWrite {
            switch: "SPATIAL_CASES_WRITE_COMPILED_CASES",
            path,
            contents: serde_json::to_string_pretty(&all).unwrap() + "\n",
        }]);
    }
    let stopped: Vec<&String> = listed.difference(&compiling).collect();
    let new: Vec<&String> = compiling.difference(&listed).collect();
    assert!(
        stopped.is_empty() && new.is_empty(),
        "no longer compile: {stopped:?}; newly compile (add with \
         SPATIAL_CASES_WRITE_COMPILED_CASES=1): {new:?}"
    );
}

/// SQL of any case in the table.
fn case_sql(id: &str) -> String {
    for family in std::fs::read_dir(cases_root()).unwrap() {
        let dir = family.unwrap().path().join(id);
        if dir.is_dir() {
            return std::fs::read_to_string(dir.join("query.sql")).unwrap();
        }
    }
    panic!("no case {id}")
}

/// Each rewrite's case binds exactly as its parent.
#[test]
fn normalize_equivalence_fingerprints() {
    let catalog = catalog();
    let fingerprint = |id: &str| plan(id, &case_sql(id), &catalog).plan_fingerprint();
    for (case, parent, rewrite) in [
        ("q10-s-right-join", "q10", "N1 RIGHT -> LEFT"),
        ("q1-s-makepoint", "q1", "N2 constructor folding"),
        ("q6-s-argswap", "q6", "N5 symmetric operand order"),
        ("q6-s-join-on", "q6", "N8 WHERE conjunct placement"),
        ("q8-s-comma", "q8", "N8 comma join plus WHERE"),
        (
            "q11-s-where-in-on",
            "q11",
            "N8 WHERE conjunct over both inputs",
        ),
        ("q5-s-comma-join", "q5", "N8 comma join plus WHERE"),
    ]
    .into_iter()
    .chain(NORMALIZED.iter().copied())
    {
        assert_eq!(fingerprint(case), fingerprint(parent), "{case} ({rewrite})");
    }
    // COUNT(column) is never rewritten; Contains/Within are never exchanged.
    assert_ne!(fingerprint("q2-s-count-col"), fingerprint("q2"));
    assert_ne!(fingerprint("q2-x-within"), fingerprint("q2"));
}

/// The relation `id` of `plan` and the operation of a call occurrence.
fn relation(
    plan: &CanonicalPlan,
    id: cugeo_geometry_plan::RelationId,
) -> &cugeo_geometry_plan::BoundRelation {
    plan.graph().relations.iter().find(|r| r.id == id).unwrap()
}

fn operation(
    plan: &CanonicalPlan,
    occurrence: cugeo_geometry_plan::OccurrenceId,
) -> Option<cugeo_geometry_plan::catalog::Operation> {
    match &plan.graph().expressions[occurrence.0 as usize].kind {
        cugeo_geometry_plan::BoundExprKind::Call { operation, .. } => Some(*operation),
        _ => None,
    }
}

fn is_read(plan: &CanonicalPlan, id: cugeo_geometry_plan::RelationId, input: &str) -> bool {
    matches!(&relation(plan, id).kind,
        cugeo_geometry_plan::BoundRelationKind::Read { input: name, .. } if name == input)
}

#[test]
fn n8_left_join_placement() {
    use cugeo_geometry_plan::{catalog::Operation, BoundRelationKind, JoinKind};
    let catalog = catalog();
    let left_join = |plan: &CanonicalPlan| {
        plan.graph()
            .relations
            .iter()
            .find(|r| {
                matches!(
                    r.kind,
                    BoundRelationKind::Join {
                        join: JoinKind::Left,
                        ..
                    }
                )
            })
            .map(|r| r.id)
            .unwrap()
    };

    let id = "nv-shape-sampled-trips-lt";
    let sampled = plan(id, &case_sql(id), &catalog);
    let join = left_join(&sampled);
    let BoundRelationKind::Join {
        left,
        right,
        condition,
        ..
    } = relation(&sampled, join).kind
    else {
        unreachable!()
    };
    assert_eq!(operation(&sampled, condition), Some(Operation::Contains));
    assert!(is_read(&sampled, left, "zone"));
    let BoundRelationKind::Filter {
        input,
        condition: pushed,
    } = relation(&sampled, right).kind
    else {
        panic!("{id}: the ON conjunct over trip is not a Filter on trip")
    };
    assert!(is_read(&sampled, input, "trip"));
    assert_eq!(operation(&sampled, pushed), Some(Operation::LessThan));

    let id = "nv-pip-anti-join-empty-zones";
    let anti = plan(id, &case_sql(id), &catalog);
    let join = left_join(&anti);
    let BoundRelationKind::Join { left, right, .. } = relation(&anti, join).kind else {
        unreachable!()
    };
    assert!(is_read(&anti, right, "trip"));
    let BoundRelationKind::Filter { input, condition } = relation(&anti, left).kind else {
        panic!("{id}: the WHERE conjunct over zone is not a Filter on zone")
    };
    assert!(is_read(&anti, input, "zone"));
    assert_eq!(operation(&anti, condition), Some(Operation::Equal));
    let above = anti
        .graph()
        .relations
        .iter()
        .find_map(|r| match r.kind {
            BoundRelationKind::Filter { input, condition } if input == join => Some(condition),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{id}: the IS NULL conjunct left the join's output"));
    assert_eq!(operation(&anti, above), Some(Operation::IsNull));
}

#[test]
fn n8_knn_join_placement() {
    use cugeo_geometry_plan::{catalog::Operation, BoundRelationKind, RelationId};
    let catalog = catalog();
    let knn = |plan: &CanonicalPlan| {
        plan.graph()
            .relations
            .iter()
            .find_map(|r| match r.kind {
                BoundRelationKind::KnnJoin { left, right, .. } => Some((r.id, left, right)),
                _ => None,
            })
            .unwrap()
    };
    let above = |plan: &CanonicalPlan, join: RelationId| {
        plan.graph().relations.iter().find_map(|r| match r.kind {
            BoundRelationKind::Filter { input, condition } if input == join => Some(condition),
            _ => None,
        })
    };
    // The conjuncts' operations left to right (a pre-order walk of the And
    // tree, children in argument order), so the order itself is checked.
    let conjuncts = |plan: &CanonicalPlan, condition| {
        let mut out = Vec::new();
        let mut pending = vec![condition];
        while let Some(occurrence) = pending.pop() {
            match &plan.graph().expressions[occurrence as usize].kind {
                cugeo_geometry_plan::BoundExprKind::Call {
                    operation: Operation::And,
                    arguments,
                    ..
                } => pending.extend(arguments.iter().rev().map(|a| a.0)),
                _ => out.push(operation(
                    plan,
                    cugeo_geometry_plan::OccurrenceId(occurrence),
                )),
            }
        }
        out
    };

    // The query-side conjunct moves; nothing stays above.
    let id = "nv-empty-knn-no-probes";
    let empty = plan(id, &case_sql(id), &catalog);
    let (join, left, _) = knn(&empty);
    let BoundRelationKind::Filter { condition, .. } = relation(&empty, left).kind else {
        panic!("{id}: the query-side WHERE conjunct is not a Filter below the KNN join")
    };
    assert_eq!(operation(&empty, condition), Some(Operation::LessThan));
    assert!(above(&empty, join).is_none(), "{id}: a Filter stays above");

    // A conjunct over both inputs stays above.
    let id = "nv-knn-building-self-k2";
    let own = plan(id, &case_sql(id), &catalog);
    let (join, left, right) = knn(&own);
    assert!(is_read(&own, left, "building") && is_read(&own, right, "building"));
    assert!(
        above(&own, join).is_some(),
        "{id}: the two-input conjunct moved"
    );

    // Query-side conjuncts move in written order (both orders are checked,
    // so a reordering fails); target-side ones stay. The binder spells `>`
    // as `<` with swapped operands.
    let knn_sql = |conjuncts: &str| {
        format!(
            "SELECT t.t_tripkey, b.b_buildingkey FROM trip t JOIN building b \
             ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 3, FALSE) \
             WHERE {conjuncts}"
        )
    };
    for (written, moved) in [
        (
            "t.t_fare > 10 AND b.b_buildingkey < 5 AND t.t_tip = 0",
            vec![Some(Operation::LessThan), Some(Operation::Equal)],
        ),
        (
            "t.t_tip = 0 AND b.b_buildingkey < 5 AND t.t_fare > 10",
            vec![Some(Operation::Equal), Some(Operation::LessThan)],
        ),
    ] {
        let mixed = plan("n8-knn-mixed", &knn_sql(written), &catalog);
        let (join, left, right) = knn(&mixed);
        let BoundRelationKind::Filter { input, condition } = relation(&mixed, left).kind else {
            panic!("{written}: the query-side conjuncts are not a Filter on trip")
        };
        assert!(is_read(&mixed, input, "trip"));
        assert!(
            is_read(&mixed, right, "building"),
            "{written}: a conjunct moved onto the target"
        );
        assert_eq!(conjuncts(&mixed, condition.0), moved, "{written}");
        let kept = above(&mixed, join).unwrap_or_else(|| {
            panic!("{written}: the target-side conjunct left the join's output")
        });
        assert_eq!(
            conjuncts(&mixed, kept.0),
            vec![Some(Operation::LessThan)],
            "{written}"
        );
    }

    let projected = plan(
        "n8-knn-projected",
        "SELECT q.trip_key, q.building_key FROM \
         (SELECT t.t_tripkey AS trip_key, b.b_buildingkey AS building_key \
          FROM trip t JOIN building b ON \
          ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 3, FALSE)) q \
         WHERE q.trip_key > 10 AND q.building_key < 5",
        &catalog,
    );
    let (join, left, right) = knn(&projected);
    let BoundRelationKind::Filter { input, condition } = relation(&projected, left).kind else {
        panic!("projected query predicate must move below KNN")
    };
    assert!(is_read(&projected, input, "trip"));
    assert!(is_read(&projected, right, "building"));
    assert_eq!(
        conjuncts(&projected, condition.0),
        [Some(Operation::LessThan)]
    );
    let project = projected
        .graph()
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Project { input, .. } if input == join))
        .unwrap();
    let kept = projected
        .graph()
        .relations
        .iter()
        .find_map(|r| match r.kind {
            BoundRelationKind::Filter { input, condition } if input == project.id => {
                Some(condition)
            }
            _ => None,
        })
        .expect("projected target predicate must stay above KNN");
    assert_eq!(conjuncts(&projected, kept.0), [Some(Operation::LessThan)]);
}

#[test]
fn n9_left_join_breaker_narrowing() {
    use cugeo_geometry_plan::{BoundRelationKind, JoinKind};
    let catalog = catalog();
    let within = "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
    let breaker_input = |plan: &CanonicalPlan| {
        plan.graph()
            .relations
            .iter()
            .find_map(|r| match r.kind {
                BoundRelationKind::Sort { input, .. } | BoundRelationKind::Limit { input, .. } => {
                    Some(input)
                }
                _ => None,
            })
            .unwrap()
    };
    let names = |plan: &CanonicalPlan, id| -> Vec<String> {
        relation(plan, id)
            .fields
            .iter()
            .map(|f| f.field.name.clone())
            .collect()
    };
    for (sql, nullable, kept) in [
        (
            format!(
                "SELECT t.t_tripkey FROM trip t LEFT JOIN zone z ON {within} \
                 ORDER BY z.z_zonekey NULLS FIRST, t.t_tripkey LIMIT 20"
            ),
            "zone",
            vec!["t_tripkey", "z_zonekey"],
        ),
        (
            format!(
                "SELECT z.z_name FROM zone z LEFT JOIN trip t ON {within} \
                 WHERE z.z_region = 'US-AZ' ORDER BY t.t_fare DESC NULLS LAST, z.z_zonekey LIMIT 5"
            ),
            "trip",
            vec!["z_zonekey", "z_name", "t_fare"],
        ),
    ] {
        let narrowed = plan("n9", &sql, &catalog);
        let project = breaker_input(&narrowed);
        let BoundRelationKind::Project { input, .. } = relation(&narrowed, project).kind else {
            panic!("no Project below the breaker: {sql}")
        };
        let join = match relation(&narrowed, input).kind {
            BoundRelationKind::Filter { input, .. } => input,
            _ => input,
        };
        let BoundRelationKind::Join {
            join: JoinKind::Left,
            right,
            ..
        } = relation(&narrowed, join).kind
        else {
            panic!("the Project does not read the LEFT join: {sql}")
        };
        let mut nullable_read = right;
        while let BoundRelationKind::Filter { input, .. } = relation(&narrowed, nullable_read).kind
        {
            nullable_read = input;
        }
        assert!(is_read(&narrowed, nullable_read, nullable));
        let mut projected = names(&narrowed, project);
        projected.sort();
        let mut kept: Vec<String> = kept.into_iter().map(str::to_owned).collect();
        kept.sort();
        assert_eq!(projected, kept, "{sql}");
    }
    let exposed = plan(
        "n9-exposed",
        &format!("SELECT * FROM trip t LEFT JOIN zone z ON {within} ORDER BY t.t_tripkey LIMIT 5"),
        &catalog,
    );
    assert!(names(&exposed, breaker_input(&exposed)).contains(&"z_boundary".to_owned()));
}

#[test]
fn n11_project_merge() {
    use cugeo_geometry_plan::BoundRelationKind;
    let catalog = catalog();
    let chained = |plan: &CanonicalPlan| {
        plan.graph().relations.iter().any(|r| match r.kind {
            BoundRelationKind::Project { input, .. } => {
                matches!(
                    relation(plan, input).kind,
                    BoundRelationKind::Project { .. }
                )
            }
            _ => false,
        })
    };
    let q12 = plan("q12", &case_sql("q12"), &catalog);
    let knn =
        "WITH t AS (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) AS pickup_geom FROM trip), \
               b AS (SELECT ST_GeomFromWKB(b_boundary) AS boundary_geom FROM building), \
               knn AS (SELECT t.t_tripkey, ST_Distance(t.pickup_geom, b.boundary_geom) AS \
               distance_to_building FROM t JOIN b ON ST_KNN(t.pickup_geom, b.boundary_geom, 5, \
               FALSE))";
    for nested in [
        format!(
            "{knn} SELECT t_tripkey, AVG(distance_to_building) AS avg_distance_to_5_nearest \
             FROM (SELECT t_tripkey, distance_to_building FROM (SELECT t_tripkey, \
             distance_to_building FROM knn) q1) q2 GROUP BY t_tripkey \
             ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC LIMIT 100"
        ),
        format!(
            "{knn} SELECT t_tripkey, avg_distance_to_5_nearest FROM (SELECT t_tripkey, \
             avg_distance_to_5_nearest FROM (SELECT t_tripkey, AVG(distance_to_building) AS \
             avg_distance_to_5_nearest FROM knn GROUP BY t_tripkey) q1) q2 \
             ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC LIMIT 100"
        ),
        // The derived table names `t_custkey`, which nothing reads: the merge
        // drops it and the Read does not bind it.
        format!(
            "{} SELECT t_tripkey, AVG(distance_to_building) AS avg_distance_to_5_nearest \
             FROM knn GROUP BY t_tripkey \
             ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC LIMIT 100",
            knn.replace(
                "t AS (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) AS pickup_geom FROM trip)",
                "t AS (SELECT t_tripkey, pickup_geom FROM (SELECT t_tripkey, t_custkey, \
                 ST_GeomFromWKB(t_pickuploc) AS pickup_geom FROM trip) x)",
            )
        ),
    ] {
        let merged = plan("n11", &nested, &catalog);
        assert!(!chained(&merged), "{nested}");
        assert_eq!(
            merged.plan_fingerprint(),
            q12.plan_fingerprint(),
            "{nested}"
        );
    }
    for kept in [
        // A computed outer item that reads the decoded geometry on every row.
        "SELECT ST_X(g) AS x FROM (SELECT ST_GeomFromWKB(t_pickuploc) AS g FROM trip) s",
        "SELECT CASE WHEN ST_X(g) > 0 THEN t_tripkey END AS k \
         FROM (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) AS g FROM trip) s",
        // The inner Project has two consumers.
        "WITH s AS (SELECT t_tripkey AS k, ST_GeomFromWKB(t_pickuploc) AS g FROM trip) \
         SELECT a.k, b.k FROM (SELECT k, g FROM s) a JOIN (SELECT k, g FROM s) b \
         ON ST_Intersects(a.g, b.g)",
    ] {
        let unmerged = plan("n11-kept", kept, &catalog);
        assert!(chained(&unmerged), "{kept}");
    }
    // A CASE arm reads the decoded geometry only on the rows it selects.
    let merged = plan(
        "n11-arm",
        "SELECT CASE WHEN t_tripkey > 0 THEN ST_X(g) END AS x \
         FROM (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) AS g FROM trip) s",
        &catalog,
    );
    let flat = plan(
        "n11-arm-flat",
        "SELECT CASE WHEN t_tripkey > 0 THEN ST_X(ST_GeomFromWKB(t_pickuploc)) END AS x FROM trip",
        &catalog,
    );
    assert!(!chained(&merged));
    assert_eq!(merged.plan_fingerprint(), flat.plan_fingerprint());
}
