// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Observed spatial-join planning, refusal attribution and the observed-family retry.

use super::*;
use cugeo_geometry_execution::failure::RefusalClass;

#[test]
fn runtime_contract_failures_report_the_error_origin_and_release_acquisitions() {
    use cugeo_geometry_execution::query_cli::{CliFailure, LocalFileQueryError};
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, file_query::RejectionLayer,
    };

    for stage in [FileQueryStage::InputLoad, FileQueryStage::Execution] {
        for status in [None, Some(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT)] {
            let runtime = FakeRuntime {
                refusals: [(
                    stage,
                    FakeError {
                        status,
                        ..FakeError::FAILURE
                    },
                )]
                .into(),
                ..FakeRuntime::default()
            };
            let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
            let error = adapter
                .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
                .unwrap_err();
            assert_eq!(error.stage(), stage);
            assert_eq!(
                error.layer(),
                if status.is_some() {
                    RejectionLayer::Native
                } else {
                    RejectionLayer::Planner
                }
            );
            assert_eq!(error.native_status(), status);
            assert_eq!(error.refusal_class(), None);
            assert_eq!(error.sql_code(), None);
            assert_eq!(error.sqlstate(), None);
            assert!(!error.exhausts_resources());
            assert_eq!(error.detail(), FakeError::FAILURE.message);
            let layer = error.layer();
            let record = CliFailure::Run(LocalFileQueryError::Failed(error)).record();
            assert_eq!(record["layer"], layer.as_str());
            assert_eq!(record["stage"], stage.as_str());
            assert_eq!(record["native_status"], serde_json::json!(status));
            assert_eq!(record["refusal_class"], serde_json::Value::Null);
            assert_eq!(record["sqlstate"], serde_json::Value::Null);

            let mut released = adapter.into_runtime().released;
            released.sort();
            let mut expected = vec!["context", "program"];
            if stage == FileQueryStage::Execution {
                expected.extend(["table:trip", "table:zone"]);
            }
            assert_eq!(released, expected);
        }
    }
}

#[test]
fn runtime_capability_refusal_keeps_its_class_without_a_native_status() {
    use cugeo_geometry_execution::file_query::RejectionLayer;

    let runtime = FakeRuntime {
        refusals: [(
            FileQueryStage::InputLoad,
            FakeError {
                capability_gap: true,
                ..FakeError::FAILURE
            },
        )]
        .into(),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let error = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(error.stage(), FileQueryStage::InputLoad);
    assert_eq!(error.layer(), RejectionLayer::Planner);
    assert_eq!(error.native_status(), None);
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert_eq!(error.sql_code(), None);
    assert_eq!(error.sqlstate(), Some("0A000"));
    assert!(!error.exhausts_resources());
    let mut released = adapter.into_runtime().released;
    released.sort();
    assert_eq!(released, ["context", "program"]);
}

/// Join evidence that leaves the Point side undecided (a LEFT join grouped
/// by the zone key under `Contains(trip, zone)`, a keyless symmetric
/// Intersects, and a one-row trip side against a zone-first Within) still
/// plans an observed SPATIAL_JOIN, with nothing streamed.
#[test]
fn undecided_join_sides_plan_observed_spatial_joins() {
    for (sql, catalog) in [
        (
            "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t LEFT JOIN zone z \
             ON ST_Contains(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
             GROUP BY z.z_zonekey"
                .to_owned(),
            q4_catalog(),
        ),
        (Q6_UNDETERMINED_SIDES.to_owned(), q6_catalog()),
        (
            REVERSED_Q4_WITHIN.replace("LIMIT 1000", "LIMIT 1"),
            q4_catalog(),
        ),
    ] {
        let mut adapter =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(catalog));
        adapter
            .execute(&sql, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let runtime = adapter.into_runtime();
        assert!(
            runtime
                .stage_implementations
                .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN),
            "{sql}"
        );
        assert!(runtime.streamed_loads.is_empty(), "{sql}");
    }
}

/// A one-row Point side (LIMIT 1) is still a per-row join side: with the
/// zone side bounded too, the join plans like its LIMIT 1000 form.
#[test]
fn a_one_row_point_side_still_plans_a_spatial_join() {
    let sql = TWO_BOUNDED_SIDES.replace("LIMIT 1000", "LIMIT 1");
    let mut adapter =
        FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(&sql, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert!(
        runtime
            .stage_implementations
            .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN),
        "{:?}",
        runtime.stage_implementations
    );
}

#[test]
fn refusal_names_the_operation_outside_the_stage_vocabulary() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    let mut adapter =
        FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q2_catalog()));
    let error = adapter
        .execute(
            "SELECT z.z_name, ST_Contains(ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))'), \
             ST_MakeLine(ST_GeomFromText('POINT(3 4)'), \
             ST_GeomFromText('POINT(3 4)'))) AS hit FROM zone z",
            &Sources::for_relations(&["zone"]),
        )
        .unwrap_err();
    assert_eq!(error.layer(), RejectionLayer::Planner);
    assert_eq!(error.stage(), FileQueryStage::PhysicalLowering);
    let refusal = error.select_refusal().expect("a Select refusal");
    assert_eq!(refusal.subject, "spatial:contains");
    assert_eq!(
        refusal.reason,
        "needs one per-row operand and one constant operand, or two per-row operands"
    );
}

#[test]
fn frontend_and_native_rejections_name_their_layer() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    use cugeo_geometry_sql::SqlCode;
    let mut adapter =
        FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q7_catalog()));
    let error = adapter
        .execute(Q7_WRONG_OVERLOAD, &Sources::for_relations(&["trip"]))
        .unwrap_err();
    assert_eq!(error.layer(), RejectionLayer::Frontend);
    assert_eq!(error.stage(), FileQueryStage::SqlCompilation);
    assert_eq!(
        error.sql_code(),
        Some(SqlCode::UndefinedFunction),
        "{error}"
    );
    assert_eq!(error.native_status(), None);

    let runtime = FakeRuntime {
        reject_program: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q7_catalog()));
    let error = adapter
        .execute(Q7, &Sources::for_relations(&["trip"]))
        .unwrap_err();
    assert_eq!(error.layer(), RejectionLayer::Native);
    assert_eq!(error.stage(), FileQueryStage::ProgramCompilation);
    assert_eq!(
        error.native_status(),
        Some(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE)
    );
    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
    assert_eq!(error.sql_code(), None);
    assert_eq!(error.sqlstate(), Some("0A000"));
}

/// A refusal raised by the canonical binder names the binder's code ahead of
/// its detail in the adapter's text, and is a `Binder` frontend refusal.
#[test]
fn a_binder_refusal_names_the_binder_code_in_the_adapter_text() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    use cugeo_geometry_sql::SqlCode;
    let reversed = DIRECT_Q12.replace(
        "ST_KNN(q.query_geom, t.target_geom",
        "ST_KNN(t.target_geom, q.query_geom",
    );
    let mut adapter = FileQueryAdapter::new(
        FakeRuntime::default(),
        FileQueryConfig::new(direct_q12_catalog()),
    );
    let error = adapter
        .execute(
            &reversed,
            &Sources::for_relations(&["ride_fact", "area_dimension"]),
        )
        .unwrap_err();
    assert_eq!(error.layer(), RejectionLayer::Frontend);
    assert_eq!(error.sql_code(), Some(SqlCode::Binder), "{error}");
    assert_eq!(
        error.detail(),
        "Binder: InvalidScope: KNN query must depend only on the left input and target only on the right input"
    );
}

/// The Contains orientation of a scalar-region count plans its FILTER read
/// by a keyless AGGREGATE on the stage route.
#[test]
fn scalar_count_contains_orientation_takes_the_stage_route() {
    let contains = Q2.replace("ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1))", "ST_Contains((SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1), ST_GeomFromWKB(t.t_pickuploc))");
    assert_ne!(contains, Q2);
    let config = FileQueryConfig::new(q2_catalog());
    let planned = cugeo_geometry_execution::file_query::plan_file_query(
        &contains,
        &config,
        &Sources::for_relations(&["trip", "zone"]),
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .unwrap();
    assert!(
        planned
            .selection()
            .summary()
            .contains("CONSTANT_JOIN,FILTER,AGGREGATE,PROJECT,RESULT"),
        "{}",
        planned.selection().summary()
    );
}

/// Single-input DWithin aggregates (a keyed COUNT(*) and a two-key
/// COUNT/AVG/AVG) plan as single-input DWithin aggregates.
#[test]
fn single_input_dwithin_aggregates_plan() {
    for sql in [
        "SELECT DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(*) AS trips FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((1 1, 9 1, 9 8, 1 8, 1 1))'), 0.045) GROUP BY pickup_month ORDER BY pickup_month",
        "SELECT DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, t.t_tripkey AS trip, COUNT(t.t_tripkey) AS trips, AVG(t.t_fare) AS fare, AVG(t.t_distance) AS distance FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((1 1, 9 1, 9 8, 1 8, 1 1))'), 0.045) GROUP BY pickup_month, trip ORDER BY pickup_month, trip",
    ] {
        let mut adapter =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q3_catalog()));
        adapter
            .execute(sql, &Sources::for_relations(&["trip"]))
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.loaded.len(), 1, "{sql}");
        assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points], "{sql}");
    }
}

/// A join whose sides predicate direction decides, over sources that declare
/// no geometry family: the evidence plan decodes Point and region sides, and
/// a retry plans an observed join that decodes both with `Any`.
const EVIDENCE_DECIDED_JOIN: &str = "SELECT COUNT(*) AS n FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";

fn refusing_adapter(refusals: &[(FileQueryStage, FakeError)]) -> FileQueryAdapter<FakeRuntime> {
    let runtime = FakeRuntime {
        refusals: refusals.iter().copied().collect(),
        ..FakeRuntime::default()
    };
    FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()))
}

/// An observed-family refusal, at input load or at execution, is answered
/// once by an observed join whose inputs decode with `Any`; the first
/// attempt's acquisitions are all released before the retry.
#[test]
fn an_observed_family_refusal_retries_the_join_as_an_observed_join() {
    for (stage, message) in [
        (
            FileQueryStage::InputLoad,
            "unsupported geometry family Polygon",
        ),
        (
            FileQueryStage::Execution,
            "the Point operand's chunk decodes to family Polygon",
        ),
    ] {
        let mut adapter = refusing_adapter(&[(stage, FakeError::observed_family(message))]);
        adapter
            .execute(
                EVIDENCE_DECIDED_JOIN,
                &Sources::for_relations(&["trip", "zone"]),
            )
            .unwrap_or_else(|error| panic!("{stage:?}: {error}"));
        let runtime = adapter.into_runtime();
        let expected_executions = if stage == FileQueryStage::Execution {
            2
        } else {
            1
        };
        assert_eq!(runtime.execute_calls, expected_executions, "{stage:?}");
        assert_eq!(
            runtime.released.iter().filter(|r| *r == "program").count(),
            2,
            "{stage:?}"
        );
        assert_eq!(
            runtime.released.iter().filter(|r| *r == "context").count(),
            2,
            "{stage:?}"
        );
        let retried = &runtime.loaded[runtime.loaded.len() - 2..];
        assert!(
            retried
                .iter()
                .all(|loaded| loaded.roles == [GroupedInputRole::Any]),
            "{stage:?}"
        );
        assert!(
            runtime.loaded[..runtime.loaded.len() - 2]
                .iter()
                .all(|loaded| !loaded.roles.contains(&GroupedInputRole::Any)),
            "{stage:?}"
        );
    }
}

/// Any other NotExecutable refusal, such as the join stage's stream
/// contract, is returned as it is: no second plan runs.
#[test]
fn another_not_executable_refusal_is_not_retried() {
    const STREAM_CONTRACT: &str =
        "stage program not executable at run time: stage 2 SPATIAL_JOIN: stream contract: the region side must be resident";
    let mut adapter = refusing_adapter(&[(
        FileQueryStage::Execution,
        FakeError::other_refusal(STREAM_CONTRACT),
    )]);
    let error = adapter
        .execute(
            EVIDENCE_DECIDED_JOIN,
            &Sources::for_relations(&["trip", "zone"]),
        )
        .unwrap_err();
    assert_eq!(error.stage(), FileQueryStage::Execution);
    assert_eq!(error.detail(), STREAM_CONTRACT);
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.execute_calls, 1);
    assert!(runtime
        .loaded
        .iter()
        .all(|loaded| !loaded.roles.contains(&GroupedInputRole::Any)));
}

/// The retry runs at most once: when the observed join is refused too, the
/// returned error carries both refusals, the retry's first.
#[test]
fn a_refused_retry_is_not_retried_and_reports_both_refusals() {
    const FIRST: &str = "decode Point geometry: unsupported geometry family Polygon";
    const SECOND: &str = "the Point operand's chunk decodes to family Polygon";
    let mut adapter = refusing_adapter(&[
        (FileQueryStage::Execution, FakeError::observed_family(FIRST)),
        (
            FileQueryStage::Execution,
            FakeError::observed_family(SECOND),
        ),
        (FileQueryStage::Execution, FakeError::observed_family(FIRST)),
    ]);
    let error = adapter
        .execute(
            EVIDENCE_DECIDED_JOIN,
            &Sources::for_relations(&["trip", "zone"]),
        )
        .unwrap_err();
    assert_eq!(error.stage(), FileQueryStage::Execution);
    let detail = error.detail();
    let second = detail.find(SECOND).expect(detail);
    let first = detail.find(FIRST).expect(detail);
    assert!(second < first, "{detail}");
    assert!(detail.contains("first attempt"), "{detail}");
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.execute_calls, 2);
    assert_eq!(runtime.refusals.len(), 1);
}

/// A refused plan the declared-only replan cannot change (its sides already
/// come from the data) returns the first refusal without a second run.
#[test]
fn an_observed_family_refusal_of_an_observed_join_is_returned_as_is() {
    const REFUSAL: &str = "the operands must hold only the Point, LineString, Polygon and MultiPolygon rows a region index holds; observed families Point|MultiPoint and Point|Polygon";
    let mut adapter = refusing_adapter(&[(
        FileQueryStage::Execution,
        FakeError::observed_family(REFUSAL),
    )]);
    let error = adapter
        .execute(
            REVERSED_Q4_WITHIN,
            &Sources::for_relations(&["trip", "zone"]),
        )
        .unwrap_err();
    assert_eq!(error.detail(), REFUSAL);
    assert_eq!(adapter.into_runtime().execute_calls, 1);
}

/// The record `cugeo-geometry-query` documents (the example line in
/// crates/execution/README.md#run-sql-from-local-files, which tier 2's
/// reader is tested on) is the record of a native refusal, field for field
/// but the message; each kind of failure exits with its documented status.
// Tier: every merge.
#[test]
fn geometry_query_failure_record_carries_the_stage_failure_codes() {
    use cugeo_geometry_execution::query_cli::{CliFailure, CliFailureKind, LocalFileQueryError};
    let runtime = FakeRuntime {
        reject_program: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q7_catalog()));
    let error = adapter
        .execute(Q7, &Sources::for_relations(&["trip"]))
        .unwrap_err();
    let message = error.to_string();
    let failure = CliFailure::Run(LocalFileQueryError::Failed(error));
    assert_eq!(failure.kind(), CliFailureKind::Query);
    assert_eq!(failure.kind().exit_status(), 5);
    let readme =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md"))
            .unwrap();
    let documented = readme
        .lines()
        .find(|line| line.starts_with('{') && line.contains("\"query_error\""))
        .expect("the README's example failure record");
    let mut documented: serde_json::Value = serde_json::from_str(documented).unwrap();
    documented["message"] = message.into();
    assert_eq!(failure.record(), documented);
    assert_eq!(
        documented["native_status"],
        CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
    );

    let mut adapter =
        FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q7_catalog()));
    let error = adapter
        .execute(Q7_WRONG_OVERLOAD, &Sources::for_relations(&["trip"]))
        .unwrap_err();
    let record = CliFailure::Run(LocalFileQueryError::Failed(error)).record();
    assert_eq!(record["stage"], "sql_compilation");
    assert_eq!(record["layer"], "frontend");
    assert_eq!(record["sql_code"], "UndefinedFunction");
    assert_eq!(record["refusal_class"], serde_json::Value::Null);
    assert_eq!(record["sqlstate"], "42883");

    let record = CliFailure::Run(LocalFileQueryError::MissingEnvironment(
        "CUGEO_GEOMETRY_CUDF_LIBRARY",
    ))
    .record();
    assert_eq!(record["kind"], "bootstrap");
    assert_eq!(record["stage"], serde_json::Value::Null);
    assert_eq!(record["device_memory_exhausted"], false);
    assert_eq!(record["host_memory_exhausted"], false);

    for (error, kind, status) in [
        (
            LocalFileQueryError::EmptyEnvironment("CUGEO_GEOMETRY_CUDF_LIBRARY"),
            CliFailureKind::Bootstrap,
            4,
        ),
        (
            LocalFileQueryError::Query("result column g is ISO WKB geometry".into()),
            CliFailureKind::Query,
            5,
        ),
        (
            LocalFileQueryError::Output(std::io::ErrorKind::BrokenPipe.into()),
            CliFailureKind::Output,
            6,
        ),
    ] {
        let failure = CliFailure::Run(error);
        assert_eq!(
            (failure.kind(), failure.kind().exit_status()),
            (kind, status)
        );
        assert_eq!(failure.record()["kind"], kind.as_str());
    }
}
