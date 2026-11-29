// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Planning by families observed in the data (Parquet statistics) and
//! the replan after a decode refuses a row of another family: the refuted
//! observation, a first observation of an unobserved column, and the final
//! plan with declared join sides and no observation.

use super::*;
use cugeo_geometry_execution::{
    data::c_abi::{CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON},
    file_query::plan_file_query,
    planning::physical::select::{ObservedCoverage, ObservedFamilies, ObservedFamily},
};

/// A symmetric join no query evidence decides: without observations it is a
/// join the stage observes (both sides `Any`, resident).
const UNDECIDED_JOIN: &str = "SELECT COUNT(*) AS n FROM trip t JOIN zone z \
     ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";

/// Predicate direction decides trip as the Point side.
const DIRECTED_JOIN: &str = "SELECT COUNT(*) AS n FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";

fn observed(entries: &[(&str, &str, u32, ObservedCoverage)]) -> ObservedFamilies {
    entries
        .iter()
        .map(|(input, column, mask, coverage)| {
            (
                ((*input).to_owned(), (*column).to_owned()),
                ObservedFamily {
                    axes_mask: 0,
                    mask: *mask,
                    coverage: *coverage,
                    refuted: false,
                },
            )
        })
        .collect()
}

fn config(observations: ObservedFamilies) -> FileQueryConfig {
    let mut config = FileQueryConfig::new(q4_catalog());
    config.observed_families = observations;
    config
}

/// The decode role of each input's geometry, in load order.
fn roles(runtime: &FakeRuntime) -> Vec<(String, Vec<GroupedInputRole>)> {
    runtime
        .loaded
        .iter()
        .map(|loaded| (loaded.relation.clone(), loaded.roles.clone()))
        .collect()
}

fn streamed_inputs(sql: &str, config: &FileQueryConfig) -> Vec<String> {
    plan_file_query(
        sql,
        config,
        &Sources::for_relations(&["trip", "zone"]),
        CugeoGeometryCudfDigest256 { bytes: [7; 32] },
    )
    .unwrap()
    .input_roles()
    .into_iter()
    .filter(|table| table.streamed)
    .map(|table| table.input)
    .collect()
}

/// Observed Points (complete or partial statistics) decide the Point side
/// of a join no query evidence decides: it decodes as Points and streams,
/// the other side as a region; with no observation the join stays observed
/// by its stage, resident.
#[test]
fn observed_points_decide_an_undecided_join() {
    let none = config(ObservedFamilies::new());
    assert!(streamed_inputs(UNDECIDED_JOIN, &none).is_empty());
    for coverage in [ObservedCoverage::Complete, ObservedCoverage::Partial] {
        let config = config(observed(&[(
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            coverage,
        )]));
        assert_eq!(streamed_inputs(UNDECIDED_JOIN, &config), ["trip"]);
        let mut adapter = FileQueryAdapter::new(FakeRuntime::default(), config);
        adapter
            .execute(UNDECIDED_JOIN, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(
            roles(&runtime),
            [
                ("trip".to_owned(), vec![GroupedInputRole::Points]),
                ("zone".to_owned(), vec![GroupedInputRole::Regions]),
            ],
            "{coverage:?}"
        );
        assert_eq!(runtime.execute_calls, 1);
    }
}

/// A partial observation refuted by a later row: the decode refuses, the
/// observation is widened by the family the data showed (Points and a
/// Polygon: no family decides the column) and the query plans again as the
/// join its stage observes, decoding with `Any`. Nothing of the refused
/// attempt is kept.
#[test]
fn a_refuted_observation_plans_the_join_again_from_what_the_data_showed() {
    let mut adapter = FileQueryAdapter::new(
        FakeRuntime {
            refusals: [(
                FileQueryStage::InputLoad,
                FakeError::refuted(
                    "decode Point geometry: invalid WKB row 7: unsupported geometry family Polygon",
                    "trip",
                    "t_pickuploc",
                    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                ),
            )]
            .into_iter()
            .collect(),
            ..FakeRuntime::default()
        },
        config(observed(&[(
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            ObservedCoverage::Partial,
        )])),
    );
    adapter
        .execute(UNDECIDED_JOIN, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    // The refused first load records nothing; the second plan loads both
    // inputs with the family-discovering decode.
    assert_eq!(
        roles(&runtime),
        [
            ("trip".to_owned(), vec![GroupedInputRole::Any]),
            ("zone".to_owned(), vec![GroupedInputRole::Any]),
        ]
    );
    assert_eq!(runtime.execute_calls, 1);
    assert_eq!(
        runtime.released.iter().filter(|r| *r == "program").count(),
        2
    );
}

/// A refusal of a column nothing observed (predicate direction chose trip
/// as the Point side, but its rows are Polygons) observes that family: the
/// next plan keeps the join decided, with the sides the data shows (zone
/// the Point side), instead of observing it at run time.
#[test]
fn a_refused_direction_is_replanned_with_the_family_the_data_showed() {
    let none = config(ObservedFamilies::new());
    assert_eq!(streamed_inputs(DIRECTED_JOIN, &none), ["trip"]);
    let mut adapter = FileQueryAdapter::new(
        FakeRuntime {
            refusals: [(
                FileQueryStage::InputLoad,
                FakeError::refuted(
                    "decode Point geometry: invalid WKB row 0: unsupported geometry family Polygon",
                    "trip",
                    "t_pickuploc",
                    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                ),
            )]
            .into_iter()
            .collect(),
            ..FakeRuntime::default()
        },
        none,
    );
    adapter
        .execute(DIRECTED_JOIN, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(
        roles(&runtime),
        [
            ("trip".to_owned(), vec![GroupedInputRole::Regions]),
            ("zone".to_owned(), vec![GroupedInputRole::Points]),
        ]
    );
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN));
    // That plan streams the observed Point side.
    let replanned = config(
        [(
            ("trip".to_owned(), "t_pickuploc".to_owned()),
            ObservedFamily {
                axes_mask: 0,
                mask: CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                coverage: ObservedCoverage::Partial,
                refuted: true,
            },
        )]
        .into_iter()
        .collect(),
    );
    assert_eq!(streamed_inputs(DIRECTED_JOIN, &replanned), ["zone"]);
}

/// Every replan strictly adds what the data showed, then drops every
/// observation once: a column refused again for a family already observed
/// ends in the declared-sides plan, and a refusal of that plan is returned
/// with the first attempt's refusal.
#[test]
fn replans_end_with_declared_sides_and_report_the_first_refusal() {
    const FIRST: &str = "decode Point geometry: unsupported geometry family Polygon";
    const LAST: &str = "the operands must hold only the Point, LineString, Polygon and MultiPolygon rows a region index holds; observed families Point|MultiPoint and Point|Polygon";
    let refusals = [
        // Observed Points refused by a Polygon: widened, mixed.
        FakeError::refuted(
            FIRST,
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ),
        // The mixed column's join, observed at run time, meets it again.
        FakeError::refuted(
            LAST,
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ),
        // The declared-sides plan, the last one.
        FakeError::observed_family(LAST),
    ];
    let mut adapter = FileQueryAdapter::new(
        FakeRuntime {
            refusals: refusals
                .into_iter()
                .map(|error| (FileQueryStage::Execution, error))
                .collect(),
            ..FakeRuntime::default()
        },
        config(observed(&[(
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            ObservedCoverage::Partial,
        )])),
    );
    let error = adapter
        .execute(DIRECTED_JOIN, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    let detail = error.detail();
    assert!(detail.starts_with(LAST), "{detail}");
    assert!(detail.contains(FIRST), "{detail}");
    assert!(detail.contains("first attempt"), "{detail}");
    let runtime = adapter.into_runtime();
    // Points first; then, with the widened (mixed) observation, the join
    // observed at run time (`Any`; no evidence decides a mixed column), then
    // the declared-sides plan (`Any`).
    assert_eq!(runtime.execute_calls, 3);
    assert_eq!(runtime.refusals.len(), 0);
    let decodes: Vec<_> = roles(&runtime)
        .into_iter()
        .filter(|(input, _)| input == "trip")
        .map(|(_, roles)| roles)
        .collect();
    assert_eq!(decodes[0], [GroupedInputRole::Points]);
    assert_eq!(decodes.last().unwrap(), &[GroupedInputRole::Any]);
}

/// Data that refuses every plan, whatever families it shows in whichever
/// column, ends with the refusal after a few distinct plans: a widening adds
/// a family, the declared-sides plan runs at most once, and no plan that
/// executes like a refused one runs again.
#[test]
fn replans_are_bounded_when_every_plan_is_refused() {
    let patterns: [&[u32]; 6] = [
        &[CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON],
        &[CUGEO_GEOMETRY_CUDF_FAMILY_POINT],
        &[
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        ],
        &[
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ],
        &[
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        ],
        &[
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ],
    ];
    let starts = [
        ObservedFamilies::new(),
        observed(&[(
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            ObservedCoverage::Partial,
        )]),
        observed(&[(
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            ObservedCoverage::Partial,
        )]),
    ];
    for sql in [UNDECIDED_JOIN, DIRECTED_JOIN] {
        for start in &starts {
            for pattern in patterns {
                for (input, column) in [("trip", "t_pickuploc"), ("zone", "z_boundary")] {
                    let refusals = (0..60)
                        .map(|index| {
                            let family = pattern[index % pattern.len()];
                            let error = FakeError::refuted("refused", input, column, family);
                            (FileQueryStage::Execution, error)
                        })
                        .collect();
                    let mut adapter = FileQueryAdapter::new(
                        FakeRuntime {
                            refusals,
                            ..FakeRuntime::default()
                        },
                        config(start.clone()),
                    );
                    let result = adapter.execute(sql, &Sources::for_relations(&["trip", "zone"]));
                    let calls = adapter.into_runtime().execute_calls;
                    let case = format!("{sql} {start:?} {pattern:?} {column}");
                    assert!(result.is_err(), "{case}");
                    assert!((1..=4).contains(&calls), "{calls} plans: {case}");
                }
            }
        }
    }
}

#[test]
fn recovery_refreshes_streaming_and_partition_roles_with_the_same_reads() {
    let mut adapter = FileQueryAdapter::new(
        FakeRuntime {
            refusals: [(
                FileQueryStage::Execution,
                FakeError::refuted(
                    "family evidence",
                    "trip",
                    "t_pickuploc",
                    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                ),
            )]
            .into(),
            ..Default::default()
        },
        config(observed(&[(
            "trip",
            "t_pickuploc",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            ObservedCoverage::Partial,
        )])),
    );
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert!(runtime.refusals.is_empty());
    let split = runtime.loaded.len() / 2;
    assert!(split > 0, "both attempts must bind inputs");
    assert!(runtime.loaded_streamable[..split].contains(&true));
    assert!(runtime.loaded_partitionable[..split].contains(&true));
    assert!(runtime.loaded_streamable[split..]
        .iter()
        .all(|stream| !stream));
    assert!(runtime.loaded_partitionable[split..]
        .iter()
        .all(|partition| !partition));
    assert_eq!(runtime.loaded_reads[..split], runtime.loaded_reads[split..]);
    for index in 0..split {
        let first = &runtime.loaded[index];
        let last = &runtime.loaded[index + split];
        assert_eq!(
            (
                &first.source,
                &first.relation,
                &first.row_domain,
                &first.field_ids
            ),
            (
                &last.source,
                &last.relation,
                &last.row_domain,
                &last.field_ids
            )
        );
    }
}
