// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier bound requests through the real EngineBuilder and existing runtime seam.
use super::*;
use cugeo_geometry_execution::{
    engine::{EngineBuilder, EngineJoin},
    file_query::{
        execute_bound_query, execute_bound_query_in_context, execute_bound_retained_in_context,
        execute_bound_stream_in_context, prepare_bound_query, BoundQuery, BoundQueryOptions,
        FileQueryError, RejectionLayer, ResultGeometryEncoding,
    },
    planning::physical::select::{ObservedCoverage, ObservedFamily},
};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, CompilerLimits, DiagnosticCode, FieldId, InputSchema,
    SchemaSnapshot, SemanticEnvironment, Shape,
};

fn request(geometry_result: bool) -> BoundQuery {
    request_declared(geometry_result, Default::default())
}

fn request_declared(
    geometry_result: bool,
    parameters: std::collections::BTreeMap<String, ValueType>,
) -> BoundQuery {
    let declarations = SchemaSnapshot {
        parameters,
        inputs: ["points", "regions"]
            .into_iter()
            .map(|name| InputSchema {
                name: name.into(),
                fields: vec![
                    Field {
                        id: FieldId(4),
                        name: "key".into(),
                        value_type: ValueType::int64(false),
                    },
                    Field {
                        id: FieldId(1),
                        name: "geom".into(),
                        value_type: ValueType::binary(true),
                    },
                ],
                shape: Shape::Relation,
                row_domain: format!("{name}-rows"),
                active_geometry: None,
                host: None,
            })
            .collect(),
        ..Default::default()
    };
    let semantics = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&declarations, &semantics, &limits);
    let points = builder.read("points").unwrap();
    let regions = builder.read("regions").unwrap();
    let point_wkb = builder
        .field(&builder.source_field(&points, FieldId(1)).unwrap())
        .unwrap();
    let region_wkb = builder
        .field(&builder.source_field(&regions, FieldId(1)).unwrap())
        .unwrap();
    let point = builder.call(Operation::GeomFromWkb, &[&point_wkb]).unwrap();
    let region = builder
        .call(Operation::GeomFromWkb, &[&region_wkb])
        .unwrap();
    let predicate = builder
        .call(Operation::Intersects, &[&point, &region])
        .unwrap();
    let joined = builder
        .join(&points, &regions, EngineJoin::Inner, &predicate)
        .unwrap();
    let pk = builder
        .field(&builder.source_field(&points, FieldId(4)).unwrap())
        .unwrap();
    let rk = builder
        .field(&builder.source_field(&regions, FieldId(4)).unwrap())
        .unwrap();
    let root = if geometry_result {
        let geometry = builder
            .literal(
                &cugeo_geometry_plan::Literal::Null,
                &ValueType::geometry(
                    [
                        cugeo_geometry_plan::Family::Point,
                        cugeo_geometry_plan::Family::Polygon,
                    ],
                    true,
                ),
            )
            .unwrap();
        builder
            .project(
                &joined,
                &[
                    ("point_key", &pk),
                    ("region_key", &rk),
                    ("geometry", &geometry),
                ],
            )
            .unwrap()
    } else {
        builder
            .project(&joined, &[("point_key", &pk), ("region_key", &rk)])
            .unwrap()
    };
    let outcome = builder.bind(&root).unwrap();
    let BindingOutcome::Bound { plan, .. } = outcome else {
        panic!("typed binding failed: {outcome:?}")
    };
    BoundQuery {
        parameters: Vec::new(),
        plan,
        declarations,
        semantics,
        options: BoundQueryOptions::default(),
    }
}

fn sources() -> Sources {
    Sources::for_relations(&["points", "regions"])
}

fn refusal() -> FakeError {
    FakeError::refuted(
        "family evidence",
        "points",
        "geom",
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    )
}

fn observed(request: &mut BoundQuery) {
    request.options.observed_families.insert(
        ("points".into(), "geom".into()),
        ObservedFamily {
            axes_mask: 0,
            mask: cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            coverage: ObservedCoverage::Partial,
            refuted: false,
        },
    );
}

#[test]
#[allow(
    clippy::let_unit_value,
    clippy::unit_arg,
    reason = "FakeRuntime uses unit results; release calls exercise the runtime ownership contract."
)]
fn engine_bound_requests_share_whole_retained_and_chunked_cleanup() {
    let request = request(false);
    let mut runtime = FakeRuntime::default();
    let host = execute_bound_query(&mut runtime, &request, &sources()).unwrap();
    assert_eq!(
        host.columns()
            .iter()
            .map(|column| column.field().name.as_str())
            .collect::<Vec<_>>(),
        ["point_key", "region_key"]
    );
    assert_eq!(runtime.released.last().map(String::as_str), Some("context"));
    assert_eq!(
        runtime.loaded_reads,
        [
            vec![cugeo_geometry_plan::RelationId(0)],
            vec![cugeo_geometry_plan::RelationId(1)]
        ]
    );
    assert!(runtime
        .loaded_field_types
        .iter()
        .all(|types| types.iter().any(|ty| ty.data == DataType::Binary)));
    assert!(runtime
        .loaded
        .iter()
        .all(|load| load.geometry_fields == [1] && load.field_ids == [1, 4]));
    let mut runtime = FakeRuntime::default();
    let retained =
        execute_bound_retained_in_context(&mut runtime, &mut (), &request, &sources()).unwrap();
    assert!(!runtime
        .released
        .iter()
        .any(|name| name == "result" || name == "context"));
    runtime.release_result(retained.result);
    assert_eq!(runtime.released.last().unwrap(), "result");
    let mut runtime = FakeRuntime {
        stream_batches: 3,
        ..Default::default()
    };
    let mut batches =
        execute_bound_stream_in_context(&mut runtime, &mut (), &request, &sources(), 37).unwrap();
    assert!(batches.streams());
    assert_eq!(
        batches
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["point_key", "region_key"]
    );
    let batch = batches.next(&mut runtime).unwrap().unwrap();
    runtime.release_result(batch);
    batches.release(&mut runtime);
    assert_eq!(
        runtime
            .released
            .iter()
            .filter(|name| *name == "stream")
            .count(),
        1
    );
    assert_eq!(
        runtime
            .released
            .iter()
            .filter(|name| *name == "result")
            .count(),
        1
    );
}

struct Unreached;
impl GroupedSourceCatalog for Unreached {
    type Source = String;
    fn resolve(&self, _: &InputId) -> Option<String> {
        panic!("source resolution must not be reached")
    }
    fn row_count(&self, _: &InputId) -> Option<u64> {
        panic!("source row facts must not be read")
    }
}

fn assert_mismatch(error: FileQueryError) {
    assert_eq!(error.stage(), FileQueryStage::SourceBinding);
    assert_eq!(error.layer(), RejectionLayer::Planner);
    assert_eq!(
        error.binding_diagnostic().unwrap().code,
        DiagnosticCode::CachedPlanMismatch
    );
    assert_eq!(error.refusal_class(), None);
    assert_eq!(error.sqlstate(), None);
}

#[test]
fn identity_precedes_encoding_lowering_selection_and_sources() {
    for environment in [false, true] {
        let mut request = request(true);
        request.options.result_geometry_encoding = ResultGeometryEncoding::GeoArrow;
        let encoding = prepare_bound_query(
            &request,
            &sources(),
            CugeoGeometryCudfDigest256 { bytes: [7; 32] },
        )
        .err()
        .unwrap();
        assert_eq!(encoding.stage(), FileQueryStage::PhysicalLowering);
        request.options.physical_limits =
            cugeo_geometry_execution::planning::physical::ir::PhysicalLimits::try_new(
                1, 1024, 4096, 4096, 4096, 1024, 1048576,
            )
            .unwrap();
        if environment {
            request.semantics.profile_digest =
                cugeo_geometry_plan::ContentDigest::of(&"changed profile");
        } else {
            request.declarations.inputs.swap(0, 1);
        }
        assert_mismatch(
            prepare_bound_query(
                &request,
                &Unreached,
                CugeoGeometryCudfDigest256 { bytes: [7; 32] },
            )
            .err()
            .unwrap(),
        );
        let mut runtime = FakeRuntime {
            fail_at: Some(FileQueryStage::ContextCreation),
            ..Default::default()
        };
        assert_mismatch(execute_bound_query(&mut runtime, &request, &Unreached).unwrap_err());
        assert!(runtime.loaded.is_empty() && runtime.released.is_empty());
    }
}

#[test]
#[allow(
    clippy::let_unit_value,
    reason = "FakeRuntime uses unit results; release calls exercise the runtime ownership contract."
)]
fn recovery_keeps_meaning_sources_and_reads_but_refreshes_delivery_facts() {
    let mut request = request(false);
    observed(&mut request);
    let mut runtime = FakeRuntime {
        stream_batches: 2,
        refusals: [(FileQueryStage::Execution, refusal())].into(),
        ..Default::default()
    };
    let mut batches =
        execute_bound_stream_in_context(&mut runtime, &mut (), &request, &sources(), 11).unwrap();
    assert!(runtime.refusals.is_empty(), "forced recovery must run");
    assert!(batches.streams());
    let halves = runtime.loaded.len() / 2;
    assert!(halves > 0);
    for index in 0..halves {
        let first = &runtime.loaded[index];
        let last = &runtime.loaded[index + halves];
        assert_eq!(
            (
                &first.source,
                &first.relation,
                &first.row_domain,
                &first.field_ids,
                &first.geometry_fields
            ),
            (
                &last.source,
                &last.relation,
                &last.row_domain,
                &last.field_ids,
                &last.geometry_fields
            )
        );
        assert_eq!(
            runtime.loaded_reads[index],
            runtime.loaded_reads[index + halves]
        );
        assert_eq!(
            runtime.loaded_field_types[index],
            runtime.loaded_field_types[index + halves]
        );
        assert_eq!(
            runtime.loaded_geometry_types[index],
            runtime.loaded_geometry_types[index + halves]
        );
    }
    assert!(runtime.loaded[..halves]
        .iter()
        .all(|load| !load.roles.is_empty() && !load.roles.contains(&GroupedInputRole::Any)));
    assert!(runtime.loaded[halves..]
        .iter()
        .all(|load| load.roles == [GroupedInputRole::Any]));
    assert!(runtime.loaded_streamable[..halves].contains(&true));
    assert!(runtime.loaded_streamable[halves..]
        .iter()
        .all(|stream| !stream));
    let attempts = runtime.streams_created.len();
    assert!(attempts > 1, "first publication follows recovery");
    let first = batches.next(&mut runtime).unwrap().unwrap();
    runtime.release_result(first);
    batches.release(&mut runtime);
    assert_eq!(
        runtime
            .released
            .iter()
            .filter(|name| *name == "stream")
            .count(),
        attempts
    );
    assert_eq!(
        runtime
            .released
            .iter()
            .filter(|name| *name == "program")
            .count(),
        attempts
    );
    assert_eq!(
        runtime
            .released
            .iter()
            .filter(|name| *name == "table:points")
            .count(),
        attempts
    );
    assert_eq!(
        runtime
            .released
            .iter()
            .filter(|name| *name == "table:regions")
            .count(),
        attempts
    );
}

#[test]
fn borrowed_context_limits_precede_bound_preparation_for_every_delivery() {
    for geometry_result in [true, false] {
        let mut request = request(geometry_result);
        request.options.result_geometry_encoding = ResultGeometryEncoding::GeoArrow;
        let mut stages = Vec::new();
        for delivery in ["host", "retained", "chunked"] {
            let mut runtime = FakeRuntime {
                reject_shared_context: true,
                ..Default::default()
            };
            let error = match delivery {
                "host" => {
                    execute_bound_query_in_context(&mut runtime, &mut (), &request, &Unreached)
                        .err()
                }
                "retained" => {
                    execute_bound_retained_in_context(&mut runtime, &mut (), &request, &Unreached)
                        .err()
                }
                _ => {
                    execute_bound_stream_in_context(&mut runtime, &mut (), &request, &Unreached, 11)
                        .err()
                }
            }
            .expect("mismatched context must be rejected");
            stages.push(error.stage());
            assert_eq!(error.layer(), RejectionLayer::Planner, "{delivery}");
            assert!(error.native_status().is_none(), "{delivery}");
            assert_eq!(runtime.context_creations, 0, "{delivery}");
            assert_eq!(runtime.compiled_stages, 0, "{delivery}");
            assert!(runtime.loaded.is_empty(), "{delivery}");
            assert!(runtime.streams_created.is_empty(), "{delivery}");
            assert_eq!(runtime.execute_calls, 0, "{delivery}");
            assert!(runtime.released.is_empty(), "{delivery}");
        }
        assert_eq!(stages, vec![FileQueryStage::ContextCreation; stages.len()]);
    }
}

#[test]
fn unused_declared_bindings_keep_complete_validation_and_structured_errors() {
    use cugeo_geometry_execution::file_query::{ParameterBinding, ParameterValue};
    let declarations = std::collections::BTreeMap::from([
        ("1".into(), ValueType::int32(true)),
        ("2".into(), ValueType::int32(true)),
    ]);
    let mut request = request_declared(false, declarations);
    let valid: Vec<_> = ["1", "2"]
        .into_iter()
        .map(|name| ParameterBinding {
            name: name.into(),
            value_type: ValueType::int32(true),
            value: Some(ParameterValue::Int32(1)),
        })
        .collect();
    request.parameters = valid.clone();
    execute_bound_query(&mut FakeRuntime::default(), &request, &sources()).unwrap();
    for (kind, status) in [
        (0, 20),
        (1, 20),
        (2, 6),
        (3, 7),
        (4, 7),
        (5, 7),
        (6, 7),
        (7, 7),
        (8, 6),
        (9, 8),
        (10, 6),
    ] {
        request = request_declared(
            false,
            std::collections::BTreeMap::from([
                ("1".into(), ValueType::int32(true)),
                ("2".into(), ValueType::int32(kind != 9)),
            ]),
        );
        request.parameters = valid.clone();
        match kind {
            0 => {
                request.parameters.pop();
            }
            1 => request.parameters[1].name = "extra".into(),
            2 => request.parameters.push(valid[1].clone()),
            3 => request.parameters[1].value = Some(ParameterValue::Int64(17)),
            4 => {
                request.parameters[1].value_type.nullable = false;
                request.parameters[1].value = None;
            }
            5 => request.parameters[1].value_type.nullable = false,
            6 => {
                request.parameters.push(valid[1].clone());
                request.parameters[1].value = Some(ParameterValue::Int64(17));
            }
            7 => {
                request.parameters.pop();
                request.parameters[0].value = Some(ParameterValue::Int64(17));
            }
            8 => {
                request.parameters.push(valid[1].clone());
                request.parameters[1].value_type.nullable = false;
            }
            9 => {
                request.parameters[1].value_type.nullable = false;
                request.parameters[1].value = None;
            }
            10 => {
                request.parameters.push(valid[1].clone());
                request.parameters[1].value_type.nullable = false;
                request.parameters[1].value = None;
            }
            _ => unreachable!(),
        }
        let error =
            execute_bound_query(&mut FakeRuntime::default(), &request, &sources()).unwrap_err();
        assert_eq!(
            error.stage(),
            cugeo_geometry_execution::file_query::FileQueryStage::Execution
        );
        assert_eq!(error.layer(), RejectionLayer::Native);
        assert_eq!(
            error.native_status(),
            Some(status),
            "invalid unused binding {kind}"
        );
        assert_eq!(error.sqlstate(), None);
        assert_eq!(error.refusal_class(), None);
    }
}
