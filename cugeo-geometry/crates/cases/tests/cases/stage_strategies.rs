// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strategy pin: how native admission plans each stage of each SpatialBench
//! case on the default route, through the CPU bridge
//! ([`cugeo_geometry_cases::native_stage_strategies`]), with the geometry families
//! SpatialBench's Parquet statistics bound observed
//! (`spatialbench_observed`), as a run over the data plans.
//!
//! `stage_strategies.tsv` holds one row per stage of every case that plans,
//! sorted by case id and in stage order, after one `#` header line:
//! `id<TAB>stage<TAB>implementation<TAB>demand kinds<TAB>strategy<TAB>segments`,
//! where the demand kinds are the sorted kinds of the terms native bound to
//! the stage, comma-separated (`-` for none), and the segments the labels of
//! the fused chains that run or end in the stage
//! (`<first stage>-<last stage>:<reduce|topk>`, `-` for none). The
//! test fails when the committed
//! file differs from the generated text byte for byte, when a planned case's
//! program is refused, and when the witness check fails: each strategy other
//! than DEFAULT is reached by a `structural` or `novel` case whose id does
//! not start with `nv-idiom-`, and the pin holds no strategy [`STRATEGIES`]
//! does not list.
//!
//! `SPATIAL_CASES_WRITE_STAGE_STRATEGIES=1` writes the generated text to
//! `stage_strategies.tsv` and fails without comparing. CPU only: no GPU, no
//! data files.

use super::program_identity::{catalog, AnySource};
use cugeo_geometry_cases::{native_stage_strategies, SwitchWrite};
use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    file_query::{plan_file_query, FileQueryConfig},
    planning::physical::select::{ObservedCoverage, ObservedFamilies, ObservedFamily},
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;

const PINS: &str = include_str!("../stage_strategies.tsv");
const HEADER: &str = "# case id\tstage\timplementation\tdemand kinds\tstrategy\tsegments \
                      (see stage_strategies.rs)\n";

/// Every strategy native admission's rule table names.
pub(super) const STRATEGIES: &[&str] = &[
    "DEFAULT",
    "HULL_MEMBERS",
    "KEYED_SELF_PAIRS",
    "POINT_EQUALITY",
    "KNN_GROUP_BOUND",
    "POINT_METRIC_SCAN",
    "ORDINAL_RANKS",
    "POSITIONAL_RANK_JOIN",
    "PRESORTED",
    "REGION_POINT_COUNT",
    "REGION_REDUCTION",
];

#[derive(Deserialize)]
struct CaseToml {
    class: String,
}

/// Every case directory with a query: (id, class, SQL), sorted by id.
fn cases() -> Vec<(String, String, String)> {
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    let mut cases = Vec::new();
    for family in std::fs::read_dir(root).unwrap() {
        let family = family.unwrap().path();
        if !family.is_dir() {
            continue;
        }
        for dir in std::fs::read_dir(family).unwrap() {
            let dir = dir.unwrap().path();
            let Ok(sql) = std::fs::read_to_string(dir.join("query.sql")) else {
                continue;
            };
            let id = dir.file_name().unwrap().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(dir.join("case.toml")).unwrap();
            let meta: CaseToml =
                toml::from_str(&text).unwrap_or_else(|error| panic!("{id}/case.toml: {error}"));
            cases.push((id, meta.class, sql));
        }
    }
    cases.sort();
    cases
}

/// The witness check over `(case id, strategy)` rows, given each case's
/// class and the `known` strategies: one line per failure.
pub(super) fn witness_failures(
    rows: &[(String, String)],
    classes: &BTreeMap<String, String>,
    known: &[&str],
) -> Vec<String> {
    if rows.is_empty() {
        return vec!["the strategy pin is empty".to_owned()];
    }
    let mut failures = Vec::new();
    let names: BTreeSet<&str> = known.iter().copied().collect();
    for (id, strategy) in rows {
        if !names.contains(strategy.as_str()) {
            failures.push(format!("{id}: strategy {strategy} is not a known strategy"));
        }
    }
    for name in names.iter().filter(|name| **name != "DEFAULT") {
        let mut reached = rows.iter().filter(|(_, strategy)| strategy == name);
        let witnessed = reached.clone().any(|(id, _)| {
            matches!(
                classes.get(id).map(String::as_str),
                Some("structural" | "novel")
            ) && !id.starts_with("nv-idiom-")
        });
        if !witnessed {
            failures.push(if reached.next().is_some() {
                format!("{name} is reached only by canonical, param, surface or idiom cases")
            } else {
                format!("{name} is reached by no case")
            });
        }
    }
    failures
}

/// The families the row-group statistics of SpatialBench v0.1.0's Parquet
/// files bound for its geometry columns, every row group covered (checked
/// at SF1 and SF10): what Select observes on a run over the data, and so the
/// decode native admission chooses layout-dependent strategies from.
fn spatialbench_observed() -> ObservedFamilies {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    };
    let zone = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT
        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING
        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    [
        ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("trip", "t_dropoffloc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("zone", "z_boundary", zone),
    ]
    .into_iter()
    .map(|(input, column, mask)| {
        let observed = ObservedFamily {
            mask,
            axes_mask: 1,
            coverage: ObservedCoverage::Complete,
            refuted: false,
        };
        ((input.to_owned(), column.to_owned()), observed)
    })
    .collect()
}

#[test]
fn case_stage_strategies_match_their_pins() {
    let mut config = FileQueryConfig::new(catalog());
    config.observed_families = spatialbench_observed();
    let mut generated = HEADER.to_owned();
    let mut rows = Vec::new();
    let mut classes = BTreeMap::new();
    for (id, class, sql) in cases() {
        classes.insert(id.clone(), class);
        let Ok(planned) = plan_file_query(
            &sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        ) else {
            continue;
        };
        let stages =
            native_stage_strategies(&planned.descriptor().descriptor()).unwrap_or_else(|refusal| {
                panic!("{id}: native refuses the planned program: {refusal}")
            });
        for (index, stage) in stages.into_iter().enumerate() {
            let kinds: BTreeSet<&str> = stage.demands.iter().map(String::as_str).collect();
            let kinds = if kinds.is_empty() {
                "-".to_owned()
            } else {
                kinds.into_iter().collect::<Vec<_>>().join(",")
            };
            let segments = if stage.segments.is_empty() {
                "-".to_owned()
            } else {
                stage.segments.join(",")
            };
            writeln!(
                generated,
                "{id}\t{index}\t{}\t{kinds}\t{}\t{segments}",
                stage.implementation, stage.strategy
            )
            .unwrap();
            rows.push((id.clone(), stage.strategy));
        }
    }
    if cugeo_geometry_cases::switch("SPATIAL_CASES_WRITE_STAGE_STRATEGIES")
        .is_some_and(|value| value == "1")
    {
        cugeo_geometry_cases::write_then_fail(vec![SwitchWrite {
            switch: "SPATIAL_CASES_WRITE_STAGE_STRATEGIES",
            path: PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
                .join("tests/stage_strategies.tsv"),
            contents: generated.clone(),
        }]);
    }
    let failures = witness_failures(&rows, &classes, STRATEGIES);
    assert!(
        failures.is_empty(),
        "witness check:\n{}",
        failures.join("\n")
    );
    assert!(
        PINS == generated,
        "stage_strategies.tsv differs from the generated strategies; review the change and \
         regenerate with SPATIAL_CASES_WRITE_STAGE_STRATEGIES=1 cargo test -p cugeo-geometry-cases \
         --test cases stage_strategies"
    );
}

#[test]
fn witness_check_fails_closed() {
    let classes: BTreeMap<String, String> = [
        ("q1", "canonical"),
        ("q1-p-radius", "param"),
        ("q1-s-alias", "surface"),
        ("nv-idiom-count", "novel"),
        ("q1-x-filter", "structural"),
        ("nv-shape-wide", "novel"),
    ]
    .into_iter()
    .map(|(id, class)| (id.to_owned(), class.to_owned()))
    .collect();
    let row = |id: &str, strategy: &str| (id.to_owned(), strategy.to_owned());
    let known = &["DEFAULT", "PROBE"];
    assert_eq!(
        witness_failures(&[], &classes, known),
        ["the strategy pin is empty"]
    );
    assert_eq!(
        witness_failures(
            &[row("q1", "DEFAULT"), row("q1-x-filter", "OTHER")],
            &classes,
            &["DEFAULT"]
        ),
        ["q1-x-filter: strategy OTHER is not a known strategy"]
    );
    for only in ["q1", "q1-p-radius", "q1-s-alias", "nv-idiom-count"] {
        assert_eq!(
            witness_failures(
                &[row("q1-x-filter", "DEFAULT"), row(only, "PROBE")],
                &classes,
                known
            ),
            ["PROBE is reached only by canonical, param, surface or idiom cases"],
            "{only}"
        );
    }
    assert_eq!(
        witness_failures(&[row("q1", "DEFAULT")], &classes, known),
        ["PROBE is reached by no case"]
    );
    for witness in ["q1-x-filter", "nv-shape-wide"] {
        assert!(
            witness_failures(
                &[row("q1", "PROBE"), row(witness, "PROBE")],
                &classes,
                known
            )
            .is_empty(),
            "{witness}"
        );
    }
}
