// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Query-stages pin: the stage implementations and physical operation kinds
//! the default planner gives each canonical SpatialBench query (q1-q12).
//!
//! `query_stages.tsv` holds one row per query, sorted by id, after one `#`
//! header line: `id<TAB>stages<TAB>operations`, where `stages` is the
//! comma-separated set of the plan's stage implementation ABI names
//! (`TOP_K`) and `operations` the set of its physical operation
//! kinds (`knn_join`), each sorted. `cugeo-geometry/tools/regression_suspects.py`
//! maps them to the source paths each query runs. The test fails when the
//! committed file differs from the generated text byte for byte, and when a
//! canonical query does not plan.
//!
//! `SPATIAL_CASES_WRITE_QUERY_STAGES=1` writes the generated text to
//! `query_stages.tsv` and fails without comparing. CPU only: no GPU, no data
//! files.

use super::program_identity::{cases, catalog, AnySource};
use cugeo_geometry_cases::SwitchWrite;
use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    file_query::{plan_file_query, FileQueryConfig},
};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;

const PINS: &str = include_str!("../query_stages.tsv");
const HEADER: &str = "# canonical SpatialBench query\tstage implementations\tphysical operation \
                      kinds (see query_stages.rs)\n";

fn joined(names: BTreeSet<String>) -> String {
    names.into_iter().collect::<Vec<_>>().join(",")
}

#[test]
fn canonical_query_stages_match_their_pins() {
    let catalog = catalog();
    let config = FileQueryConfig::new(catalog);
    let canonical: BTreeSet<String> = (1..=12).map(|query| format!("q{query}")).collect();
    let mut generated = HEADER.to_owned();
    let mut seen = BTreeSet::new();
    for (id, sql) in cases().into_iter().filter(|(id, _)| canonical.contains(id)) {
        let planned = plan_file_query(
            &sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("canonical {id} does not plan: {error}"));
        let plan = planned
            .selection()
            .stage_plan()
            .unwrap_or_else(|| panic!("canonical {id} has no stage plan"));
        let stages = plan
            .stages
            .iter()
            .map(|stage| stage.implementation.name())
            .collect();
        let operations = planned
            .physical()
            .graph()
            .stages()
            .iter()
            .flat_map(|stage| stage.operations())
            .map(|operation| {
                serde_json::to_value(operation.kind())
                    .ok()
                    .and_then(|value| value.as_str().map(str::to_owned))
                    .expect("an operation kind serializes to its name")
            })
            .collect();
        writeln!(
            generated,
            "{id}\t{}\t{}",
            joined(stages),
            joined(operations)
        )
        .unwrap();
        seen.insert(id);
    }
    assert_eq!(seen, canonical, "a canonical query directory is missing");
    if cugeo_geometry_cases::switch("SPATIAL_CASES_WRITE_QUERY_STAGES")
        .is_some_and(|value| value == "1")
    {
        cugeo_geometry_cases::write_then_fail(vec![SwitchWrite {
            switch: "SPATIAL_CASES_WRITE_QUERY_STAGES",
            path: PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR).join("tests/query_stages.tsv"),
            contents: generated.clone(),
        }]);
    }
    assert!(
        PINS == generated,
        "query_stages.tsv differs from the generated stages; review the change and regenerate \
         with SPATIAL_CASES_WRITE_QUERY_STAGES=1 cargo test -p cugeo-geometry-cases --test cases \
         query_stages.\npinned:\n{PINS}\ngenerated:\n{generated}"
    );
}
