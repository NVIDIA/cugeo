// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn geometry_fixture(typed: bool) -> (LazyFrame, SchemaSnapshot, Vec<SourceAssignment>) {
    let source = source("unopened.parquet");
    let (mut schema, assignments) = fixture(&source);
    schema.inputs[0].fields[1].value_type = if typed {
        ValueType::geometry([Family::Polygon], true)
    } else {
        ValueType::binary(true)
    };
    (source.read().unwrap(), schema, assignments)
}

#[test]
fn activation_is_an_immutable_canonical_projection_with_fresh_decode_identity() {
    for typed in [false, true] {
        let (raw, schema, assignments) = geometry_fixture(typed);
        let saved = raw.column("b").unwrap();
        let active = raw.set_geometry("b").unwrap();
        let plan = bound(&active, &assignments, &schema);
        let sql = if typed {
            "SELECT a, b FROM neutral_42"
        } else {
            "SELECT a, ST_GeomFromWKB(b) AS b FROM neutral_42"
        };
        assert!(plan.semantically_equivalent(&sql_plan(sql, &schema)));
        assert_eq!(
            plan.graph()
                .result
                .fields
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
        let geometry = if typed {
            schema.inputs[0].fields[1].value_type.clone()
        } else {
            ValueType {
                data: cugeo_geometry_plan::DataType::Geometry(
                    cugeo_geometry_plan::GeometryType::planar(Family::all())
                        .with_crs(cugeo_geometry_plan::PropertyState::Unknown),
                ),
                nullable: true,
            }
        };
        assert_eq!(plan.graph().result.fields[1].value_type, geometry);
        assert_eq!(
            bound(&raw, &assignments, &schema).graph().result.fields[1].value_type,
            schema.inputs[0].fields[1].value_type
        );
        let label = active.select(&[active.column("b").unwrap()]).unwrap();
        let accessor = active.select(&[active.geometry().unwrap()]).unwrap();
        assert!(
            bound(&label, &assignments, &schema).semantically_equivalent(&bound(
                &accessor,
                &assignments,
                &schema
            ))
        );
        let carried = active.select(&[saved]).unwrap();
        if typed {
            assert_eq!(
                bound(&carried, &assignments, &schema).graph().result.fields[0].value_type,
                geometry
            );
        } else {
            assert!(matches!(
                error(&carried, &assignments, &schema),
                DataFrameError::DroppedReference { .. }
            ));
        }
        let again = active.set_geometry("b").unwrap();
        assert!(plan.semantically_equivalent(&bound(&again, &assignments, &schema)));
    }
}

#[test]
fn active_accessor_follows_slots_and_aliases_without_keeping_dropped_demand() {
    let (raw, schema, assignments) = geometry_fixture(false);
    let active = raw.set_geometry("b").unwrap();
    let saved = active.geometry().unwrap();
    let renamed = active
        .select(&[saved.alias("shape").unwrap(), active.column("a").unwrap()])
        .unwrap();
    let accessor = renamed.select(&[renamed.geometry().unwrap()]).unwrap();
    assert_eq!(
        bound(&accessor, &assignments, &schema)
            .graph()
            .result
            .fields[0]
            .name,
        "shape"
    );
    let multiple = active
        .select(&[saved.clone(), saved.alias("other").unwrap()])
        .unwrap();
    let ambiguous = multiple.select(&[multiple.geometry().unwrap()]).unwrap();
    assert_eq!(
        error(&ambiguous, &assignments, &schema),
        DataFrameError::AmbiguousGeometry {
            scope: multiple.scope().clone()
        }
    );
    let one = multiple
        .select(&[multiple.column("other").unwrap()])
        .unwrap();
    assert_eq!(
        bound(
            &one.select(&[one.geometry().unwrap()]).unwrap(),
            &assignments,
            &schema
        )
        .graph()
        .result
        .fields[0]
            .name,
        "other"
    );
    let dropped = active.select(&[active.column("a").unwrap()]).unwrap();
    let missing = dropped.select(&[dropped.geometry().unwrap()]).unwrap();
    assert_eq!(
        error(&missing, &assignments, &schema),
        DataFrameError::MissingGeometry {
            scope: dropped.scope().clone()
        }
    );
    let plain = bound(&dropped, &assignments, &schema);
    let sql = sql_plan(
        "SELECT a FROM (SELECT a, ST_GeomFromWKB(b) AS b FROM neutral_42) q",
        &schema,
    );
    assert!(plain.semantically_equivalent(&sql));
    let needs =
        derive_input_requirements(&plain, &schema, &SemanticEnvironment::default()).unwrap();
    assert!(needs.iter().all(|n| n.wkb_decodes.is_empty()));
    assert_eq!(
        plain.graph().result.fields[0].value_type,
        ValueType::int64(true)
    );
}

#[test]
fn area_named_projection_keeps_order_scope_and_a_value_barrier() {
    let (raw, schema, assignments) = geometry_fixture(false);
    let active = raw.set_geometry("b").unwrap();
    let area = active.geometry().unwrap().area().unwrap();
    let root = active
        .select(&[
            active.column("a").unwrap(),
            area.alias("size").unwrap(),
            active.column("a").unwrap(),
        ])
        .unwrap();
    let plan = bound(&root, &assignments, &schema);
    let sql = sql_plan(
        "SELECT a, ST_Area(b) AS size, a FROM (SELECT a, ST_GeomFromWKB(b) AS b FROM neutral_42) q",
        &schema,
    );
    assert!(plan.semantically_equivalent(&sql));
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.value_type.clone()))
            .collect::<Vec<_>>(),
        [
            ("a", ValueType::int64(true)),
            ("size", ValueType::float64(true)),
            ("a", ValueType::int64(true))
        ]
    );
    let replaced = active.select(&[area.alias("b").unwrap()]).unwrap();
    assert!(matches!(
        error(
            &replaced.select(&[active.column("b").unwrap()]).unwrap(),
            &assignments,
            &schema
        ),
        DataFrameError::DroppedReference { .. }
    ));
    assert!(matches!(
        error(
            &replaced.select(&[replaced.geometry().unwrap()]).unwrap(),
            &assignments,
            &schema
        ),
        DataFrameError::MissingGeometry { .. }
    ));
    let sibling = raw.set_geometry("b").unwrap();
    let invalid = active
        .select(&[sibling.geometry().unwrap().area().unwrap()])
        .unwrap();
    assert!(matches!(
        reachable_sources(&invalid),
        Err(DataFrameError::SiblingReference { .. })
    ));
    drop(raw);
    drop(active);
    drop(area);
    assert!(plan.semantically_equivalent(&bound(&root, &assignments, &schema)));
}

#[test]
fn geometry_errors_keep_frontend_context_and_actual_binder_diagnostics() {
    let (raw, schema, assignments) = geometry_fixture(false);
    for (label, ambiguous) in [("absent", false), ("a", true)] {
        let mut schema = schema.clone();
        if ambiguous {
            schema.inputs[0].fields[1].name = label.into();
        }
        let error = error(&raw.set_geometry(label).unwrap(), &assignments, &schema);
        assert!(matches!(
            (error, ambiguous),
            (DataFrameError::MissingName { .. }, false)
                | (DataFrameError::AmbiguousName { .. }, true)
        ));
    }
    for root in [
        raw.set_geometry("a").unwrap(),
        raw.select(&[raw.column("a").unwrap().area().unwrap()])
            .unwrap(),
        raw.select(&[
            raw.column("a").unwrap().area().unwrap(),
            raw.column("b").unwrap(),
        ])
        .unwrap()
        .set_geometry("b")
        .unwrap(),
    ] {
        let compiled = cugeo_geometry_execution::dataframe::compile(
            &root,
            &assignments,
            &schema,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        )
        .unwrap()
        .outcome;
        let BindingOutcome::Invalid { diagnostics } = compiled else {
            panic!("type error")
        };
        assert_eq!(diagnostics[0].code, DiagnosticCode::TypeMismatch);
        #[cfg(feature = "cudf-request")]
        {
            use cugeo_geometry_execution::file_query::*;
            let failure = FileQueryError::dataframe_plan(BindingOutcome::Invalid {
                diagnostics: diagnostics.clone(),
            })
            .unwrap_err();
            assert_eq!(failure.binding_diagnostic(), diagnostics.first());
            assert!(failure.sql_code().is_none());
        }
    }
    #[cfg(feature = "cudf-request")]
    {
        use cugeo_geometry_execution::{failure::RefusalClass, file_query::*};
        let context = DataFrameError::UnsupportedGeometryLineage {
            scope: raw.scope().clone(),
            name: "b".into(),
        };
        let failure = FileQueryError::dataframe(context.clone());
        assert_eq!(
            failure.refusal_class(),
            Some(RefusalClass::MissingCapability)
        );
        assert!(
            matches!(failure.dataframe_context(), Some(DataFrameContext::Intent(e)) if e == &context)
        );
        assert!(failure.cause().is_none());
        assert!(failure.sql_code().is_none());
        assert_eq!(failure.stage(), FileQueryStage::DataFrameCompilation);
        assert_eq!(failure.layer(), RejectionLayer::Frontend);
    }
    assert!(matches!(
        error(
            &raw.select(&[raw.geometry().unwrap()]).unwrap(),
            &assignments,
            &schema
        ),
        DataFrameError::MissingGeometry { .. }
    ));
    let active = raw.set_geometry("b").unwrap();
    assert_eq!(
        bound(
            &active
                .select(&[active.geometry().unwrap().area().unwrap()])
                .unwrap(),
            &assignments,
            &schema
        )
        .graph()
        .result
        .fields[0]
            .value_type,
        ValueType::float64(true)
    );
    let (_, mut non_xy, _) = geometry_fixture(true);
    let DataType::Geometry(geometry) = &mut non_xy.inputs[0].fields[1].value_type.data else {
        panic!("typed fixture")
    };
    geometry.axes = [Axes::XYZ].into();
    let root = active
        .select(&[active.geometry().unwrap().area().unwrap()])
        .unwrap();
    let outcome = cugeo_geometry_execution::dataframe::compile(
        &root,
        &assignments,
        &non_xy,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    )
    .unwrap()
    .outcome;
    let BindingOutcome::Invalid { diagnostics } = outcome else {
        panic!("unsupported axes")
    };
    assert_eq!(
        diagnostics[0].code,
        DiagnosticCode::UnsupportedSemanticProperty
    );
}

#[test]
fn unary_calls_and_activation_obey_construction_and_compile_bounds() {
    let (raw, schema, assignments) = geometry_fixture(false);
    let mut column = raw.column("b").unwrap();
    let mut rejected = false;
    for _ in 0..CompilerLimits::default().depth {
        match column.area() {
            Ok(next) => column = next,
            Err(DataFrameError::LimitExceeded("depth")) => {
                rejected = true;
                break;
            }
            other => panic!("{other:?}"),
        }
    }
    assert!(rejected);
    let active = raw.set_geometry("b").unwrap();
    let root = active
        .select(&[active.geometry().unwrap().area().unwrap()])
        .unwrap();
    for limits in [
        CompilerLimits {
            nodes: 3,
            ..Default::default()
        },
        CompilerLimits {
            depth: 3,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            cugeo_geometry_execution::dataframe::compile(
                &root,
                &assignments,
                &schema,
                &SemanticEnvironment::default(),
                &limits
            ),
            Err(DataFrameError::LimitExceeded(_))
        ));
    }
    assert_eq!(reachable_sources(&root).unwrap().len(), 1);
}
