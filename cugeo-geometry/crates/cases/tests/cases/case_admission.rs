// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 case-table admission ratchet (CPU only: no GPU, no data files).
//!
//! Every case under `tools/spatialbench_generalization/cases` whose
//! `case.toml` sets `[admission] tier0 = true` is planned exactly as
//! `cugeo-geometry-query` plans it before it creates a native context: SQL compilation
//! against the checked-in SpatialBench schema stub, source-projection
//! pruning, source binding, physical lowering and program description. The observed layer is compared with the recorded one.
//! Messages are deliberately not asserted.
//!
//! Native admission, input load and execution need the loaded GPU library, so
//! a case recorded as admitted or as rejected at layer `native` must pass
//! every Rust layer here; tier 2 (SF1 runs) records which of the two it is. Set `SPATIAL_CASES_TIER0_ALL=1` to check every case with an
//! `[admission]` table instead of the starter set.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig, RejectionLayer},
    grouped_request::GroupedSourceCatalog,
};
use cugeo_geometry_sql::{SqlCatalog, SqlCode, SqlRelationSchema};
use serde::Deserialize;
use std::{fmt, path::PathBuf};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    SqlFrontend,
    Binder,
    Planner,
    Native,
}

impl Layer {
    fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "sql-frontend" => Self::SqlFrontend,
            "binder" => Self::Binder,
            "planner" => Self::Planner,
            "native" => Self::Native,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// Passed every Rust layer; native layers are not observable here.
    ReachesNative,
    Rejected(Layer),
}

impl fmt::Display for Outcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReachesNative => formatter.write_str("reaches native"),
            Self::Rejected(layer) => write!(formatter, "reject@{layer:?}"),
        }
    }
}

#[derive(Deserialize)]
struct CaseToml {
    admission: Option<Admission>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Admission {
    outcome: String,
    layer: Option<String>,
    #[serde(default)]
    tier0: bool,
}

struct Case {
    id: String,
    sql: String,
    expected: Outcome,
}

/// Every relation resolves; tier 0 never reads a source.
struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn cases_root() -> PathBuf {
    PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases")
}

fn load_cases(all: bool) -> Vec<Case> {
    let mut dirs = Vec::new();
    for family in std::fs::read_dir(cases_root()).expect("case table directory") {
        let family = family.unwrap().path();
        if !family.is_dir() {
            continue; // README.md
        }
        for case in std::fs::read_dir(family).unwrap() {
            dirs.push(case.unwrap().path());
        }
    }
    dirs.sort();
    let mut cases = Vec::new();
    for dir in dirs {
        let id = dir.file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(dir.join("case.toml")).unwrap();
        let meta: CaseToml =
            toml::from_str(&text).unwrap_or_else(|error| panic!("{id}/case.toml: {error}"));
        let Some(admission) = meta.admission else {
            continue;
        };
        let layer = admission.layer.as_deref().map(|value| {
            Layer::parse(value).unwrap_or_else(|| panic!("{id}: unknown admission layer {value}"))
        });
        let expected = match (admission.outcome.as_str(), layer) {
            ("admit", None) | ("reject", Some(Layer::Native)) => Outcome::ReachesNative,
            ("reject", Some(layer)) => Outcome::Rejected(layer),
            (outcome, layer) => panic!("{id}: invalid admission {outcome} with layer {layer:?}"),
        };
        if !(admission.tier0 || all) {
            continue;
        }
        let sql = std::fs::read_to_string(dir.join("query.sql")).unwrap();
        cases.push(Case { id, sql, expected });
    }
    cases
}

fn sql_layer(code: SqlCode) -> Layer {
    if code == SqlCode::Binder {
        Layer::Binder
    } else {
        Layer::SqlFrontend
    }
}

/// The Rust prefix of `cugeo-geometry-query`: [`plan_file_query`] over the discovered
/// catalog, everything before native program compilation.
fn observe(sql: &str, catalog: &SqlCatalog) -> Outcome {
    let config = FileQueryConfig::new(catalog.clone());
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    match plan_file_query(sql, &config, &AnySource, digest) {
        Ok(_) => Outcome::ReachesNative,
        Err(error) => Outcome::Rejected(match error.layer() {
            RejectionLayer::Frontend => {
                sql_layer(error.sql_code().expect("frontend rejection has a code"))
            }
            RejectionLayer::Planner => Layer::Planner,
            layer => panic!(
                "planning cannot be rejected by layer {layer} (stage {:?})",
                error.stage()
            ),
        }),
    }
}

/// Classifier probes: statements refused at a fixed layer by a construct
/// outside the supported scope (not workload cases).
const PROBES: &[(&str, Outcome)] = &[
    // A constant Decimal wider than the stage encodings: valid PostgreSQL
    // that physical lowering cannot place in a stage program.
    (
        "SELECT 12345678901234567890.5 AS v FROM trip t",
        Outcome::Rejected(Layer::Planner),
    ),
    // PARTITION BY a geometry: valid PostgreSQL (btree_geometry_ops
    // equality) with no admitted grouping contract yet, refused by the
    // binder as UnsupportedConstruct.
    (
        "SELECT t.t_tripkey, COUNT(*) OVER (PARTITION BY ST_GeomFromWKB(t.t_pickuploc)) \
         FROM trip t",
        Outcome::Rejected(Layer::Binder),
    ),
    // A frame exclusion: valid PostgreSQL that the SQL frontend does not
    // admit yet.
    (
        "SELECT t.t_tripkey, COUNT(*) OVER (ORDER BY t.t_tripkey \
         ROWS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES) FROM trip t",
        Outcome::Rejected(Layer::SqlFrontend),
    ),
];

#[test]
fn case_table_admission_matches_the_recorded_layer() {
    let all =
        cugeo_geometry_cases::switch("SPATIAL_CASES_TIER0_ALL").is_some_and(|value| value == "1");
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();

    let cases = load_cases(all);
    // A moved or emptied case table must fail, not pass vacuously.
    assert!(cases.len() >= 40, "only {} tier-0 cases found", cases.len());
    // Every layer the classifier reports is exercised: by a tier-0 case, or
    // (once no workload case is refused there) by a probe whose layer is
    // fixed by an unsupported construct rather than by the case table.
    for (sql, expected) in PROBES {
        assert_eq!(observe(sql, &catalog), *expected, "probe {sql}");
    }
    for layer in [
        Outcome::ReachesNative,
        Outcome::Rejected(Layer::SqlFrontend),
        Outcome::Rejected(Layer::Binder),
        Outcome::Rejected(Layer::Planner),
    ] {
        assert!(
            cases.iter().any(|case| case.expected == layer)
                || PROBES.iter().any(|(_, expected)| *expected == layer),
            "no tier-0 case or probe expects {layer}"
        );
    }

    let mismatches = cases
        .iter()
        .filter_map(|case| {
            let observed = observe(&case.sql, &catalog);
            (observed != case.expected).then(|| {
                format!(
                    "{}: recorded {}, observed {observed}",
                    case.id, case.expected
                )
            })
        })
        .collect::<Vec<_>>();
    assert!(
        mismatches.is_empty(),
        "{} of {} cases changed admission; update [admission] in case.toml deliberately:\n{}",
        mismatches.len(),
        cases.len(),
        mismatches.join("\n")
    );
}

#[test]
fn nonzero_srid_labels_plan_as_geometry_query_plans_them() {
    let mut catalog = SqlCatalog::default();
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    catalog.register_relations(relations).unwrap();
    let config = FileQueryConfig::new(catalog);
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    for label in [4326, 123456, 2147483647] {
        for operand in ["ST_MakePoint(1,2)", "ST_GeomFromWKB(z.z_boundary)"] {
            let sql = format!("SELECT z.z_zonekey, ST_SetSRID({operand}, {label}) FROM zone z");
            let planned = plan_file_query(&sql, &config, &AnySource, digest)
                .unwrap_or_else(|error| panic!("{sql}: {error}"));
            cugeo_geometry_cases::assert_native_admits(&sql, &planned);
        }
    }
}
