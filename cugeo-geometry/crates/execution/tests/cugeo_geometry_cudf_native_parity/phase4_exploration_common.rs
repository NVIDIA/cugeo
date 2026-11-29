// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fmt::Write as _, sync::OnceLock};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase4ExplorationCorpus {
    pub schema_version: u32,
    pub sql: String,
    pub point_xy: Vec<[f64; 2]>,
    pub zone_rings: Vec<Vec<[f64; 2]>>,
    pub point_state_meaning: std::collections::BTreeMap<String, String>,
    pub cases: Vec<Phase4ExplorationCase>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase4ExplorationCase {
    pub name: String,
    pub point_states: Vec<u8>,
    pub zone_keys: Vec<Option<i64>>,
    pub expected: Vec<Phase4ExpectedGroup>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Phase4ExpectedGroup {
    pub key: Option<i64>,
    pub count: i64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase4TopologyMatrix {
    pub schema_version: u32,
    pub base_corpus: String,
    pub base_corpus_sha256: String,
    pub topologies: Vec<Phase4TopologyQuery>,
    pub case_expectations: Vec<Phase4TopologyCaseExpectations>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase4TopologyQuery {
    pub name: String,
    pub predicate: String,
    pub operand_order: String,
    pub sql: String,
    pub expected_class: Phase4ExpectedClass,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase4ExpectedClass {
    BoundaryInclusive,
    StrictInterior,
    NoMatches,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Phase4TopologyCaseExpectations {
    pub name: String,
    pub boundary_inclusive: Vec<Phase4ExpectedGroup>,
    pub strict_interior: Vec<Phase4ExpectedGroup>,
    pub no_matches: Vec<Phase4ExpectedGroup>,
}

pub fn phase4_exploration_corpus() -> &'static Phase4ExplorationCorpus {
    static CORPUS: OnceLock<Phase4ExplorationCorpus> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let corpus: Phase4ExplorationCorpus = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../backends/cudf/tests/phase4_grouped_sql_exploration.json"
        )))
        .expect("Phase 4 exploration corpus JSON");
        assert_eq!(corpus.schema_version, 1);
        assert_eq!(corpus.point_xy.len(), 7);
        assert_eq!(corpus.zone_rings.len(), 2);
        assert!(corpus
            .zone_rings
            .iter()
            .all(|ring| ring.len() >= 4 && ring.first() == ring.last()));
        assert_eq!(
            corpus.point_state_meaning,
            [("0", "NULL"), ("1", "POINT EMPTY"), ("2", "point_xy row")]
                .into_iter()
                .map(|(key, value)| (key.to_owned(), value.to_owned()))
                .collect()
        );
        let mut names = BTreeSet::new();
        for case in &corpus.cases {
            assert!(names.insert(case.name.as_str()), "duplicate case name");
            assert_eq!(case.point_states.len(), corpus.point_xy.len());
            assert!(case.point_states.iter().all(|state| *state <= 2));
            assert_eq!(case.zone_keys.len(), corpus.zone_rings.len());
            assert!(case.expected.iter().all(|group| group.count > 0));
            let expected_keys = case
                .expected
                .iter()
                .map(|group| group.key)
                .collect::<BTreeSet<_>>();
            assert_eq!(expected_keys.len(), case.expected.len());
        }
        assert_eq!(corpus.cases.len(), 5);
        corpus
    })
}

pub fn expected_groups(case: &Phase4ExplorationCase) -> Vec<(Option<i64>, i64)> {
    case.expected
        .iter()
        .map(|group| (group.key, group.count))
        .collect()
}

pub fn phase4_topology_matrix() -> &'static Phase4TopologyMatrix {
    static MATRIX: OnceLock<Phase4TopologyMatrix> = OnceLock::new();
    MATRIX.get_or_init(|| {
        const BASE_NAME: &str = "phase4_grouped_sql_exploration.json";
        const BASE: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../backends/cudf/tests/phase4_grouped_sql_exploration.json"
        ));
        let matrix: Phase4TopologyMatrix = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../backends/cudf/tests/phase4_grouped_topology_matrix.json"
        )))
        .expect("Phase 4 topology matrix JSON");
        assert_eq!(matrix.schema_version, 1);
        assert_eq!(matrix.base_corpus, BASE_NAME);
        let base_digest = Sha256::digest(BASE.as_bytes()).iter().fold(
            String::with_capacity(64),
            |mut output, byte| {
                write!(&mut output, "{byte:02x}").expect("write to String");
                output
            },
        );
        assert_eq!(matrix.base_corpus_sha256, base_digest);
        assert_eq!(matrix.topologies.len(), 10);
        let base = phase4_exploration_corpus();
        let mut topology_names = BTreeSet::new();
        for topology in &matrix.topologies {
            assert!(topology_names.insert(topology.name.as_str()));
            assert!(matches!(
                topology.predicate.as_str(),
                "Intersects" | "Contains" | "Within" | "Covers" | "CoveredBy"
            ));
            assert!(matches!(
                topology.operand_order.as_str(),
                "point-region" | "region-point"
            ));
            let arguments = if topology.operand_order == "point-region" {
                "p.geom,z.geom"
            } else {
                "z.geom,p.geom"
            };
            let expected_sql = base
                .sql
                .replace("Intersects", &topology.predicate)
                .replace("p.geom,z.geom", arguments);
            assert_eq!(topology.sql, expected_sql);
        }
        assert_eq!(matrix.case_expectations.len(), base.cases.len());
        for (expected, base_case) in matrix.case_expectations.iter().zip(&base.cases) {
            assert_eq!(expected.name, base_case.name);
            assert_eq!(expected.boundary_inclusive, base_case.expected);
            assert!(expected.no_matches.is_empty());
            for groups in [
                expected.boundary_inclusive.as_slice(),
                expected.strict_interior.as_slice(),
            ] {
                assert!(groups.iter().all(|group| group.count > 0));
                assert_eq!(
                    groups
                        .iter()
                        .map(|group| group.key)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    groups.len()
                );
            }
        }
        matrix
    })
}

pub fn topology_expected_groups(
    case: &Phase4TopologyCaseExpectations,
    expected_class: Phase4ExpectedClass,
) -> Vec<(Option<i64>, i64)> {
    let groups = match expected_class {
        Phase4ExpectedClass::BoundaryInclusive => &case.boundary_inclusive,
        Phase4ExpectedClass::StrictInterior => &case.strict_interior,
        Phase4ExpectedClass::NoMatches => &case.no_matches,
    };
    groups
        .iter()
        .map(|group| (group.key, group.count))
        .collect()
}
