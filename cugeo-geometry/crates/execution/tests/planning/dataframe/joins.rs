// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn joined_fixture() -> (LazyFrame, LazyFrame, SchemaSnapshot, Vec<SourceAssignment>) {
    let a = source("points.parquet");
    let b = source("zones.parquet");
    let (mut schema, mut assignments) = fixture(&a);
    schema.inputs[0].name = "points".into();
    schema.inputs[0].fields[0].value_type = ValueType::int64(false);
    schema.inputs[0].fields[1].value_type = ValueType::geometry([Family::Point], true);
    assignments[0].input = InputId::try_new("points").unwrap();
    let mut right = schema.inputs[0].clone();
    right.name = "zones".into();
    right.row_domain = "zone-rows".into();
    right.fields[1].value_type = ValueType::geometry([Family::Polygon], true);
    schema.inputs.push(right);
    assignments.push(SourceAssignment {
        source: b.key().clone(),
        input: InputId::try_new("zones").unwrap(),
        row_domain: "zone-rows".into(),
        locator: FileRelation::new("zone-file").unwrap(),
    });
    (a.read().unwrap(), b.read().unwrap(), schema, assignments)
}
fn options(how: &str, predicate: &str) -> JoinOptions {
    JoinOptions::new(how, predicate, "left", "right").unwrap()
}

#[test]
fn spatial_joins_match_sql_meaning_for_six_predicates_and_both_orientations() {
    let (p, z, schema, assignments) = joined_fixture();
    for (predicate, function) in [
        ("intersects", "ST_Intersects"),
        ("contains", "ST_Contains"),
        ("within", "ST_Within"),
        ("covers", "ST_Covers"),
        ("covered_by", "ST_CoveredBy"),
        ("touches", "ST_Touches"),
    ] {
        for (left, right, ltable, rtable) in
            [(&p, &z, "points", "zones"), (&z, &p, "zones", "points")]
        {
            for how in ["inner", "left"] {
                let left = left.set_geometry("b").unwrap();
                let right = right.set_geometry("b").unwrap();
                let joined = left.sjoin(&right, &options(how, predicate)).unwrap();
                let plan = bound(&joined, &assignments, &schema);
                let sql = format!("SELECT l.a AS a_left, l.b, r.a AS a_right FROM (SELECT a,b FROM {ltable}) l {how} JOIN (SELECT a,b FROM {rtable}) r ON {function}(l.b,r.b)");
                assert!(
                    plan.semantically_equivalent(&sql_plan(&sql, &schema)),
                    "{sql}\n{}",
                    plan.explain()
                );
                let fields = &plan.graph().result.fields;
                assert_eq!(
                    fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
                    ["a_left", "b", "a_right"]
                );
                assert!(!fields[0].value_type.nullable);
                assert_eq!(fields[2].value_type.nullable, how == "left");
                assert_eq!(
                    fields[1].value_type,
                    bound(&left, &assignments, &schema).graph().result.fields[1].value_type
                );
                assert!(plan
                    .graph()
                    .relations
                    .iter()
                    .filter(|r| matches!(r.kind, BoundRelationKind::Join { .. }))
                    .all(|r| r.active_geometry.is_none()));
                assert!(plan.semantically_equivalent(&bound(
                    &joined
                        .select(&[
                            joined.column("a_left").unwrap(),
                            joined.geometry().unwrap(),
                            joined.column("a_right").unwrap()
                        ])
                        .unwrap(),
                    &assignments,
                    &schema
                )));
            }
        }
    }
}

#[test]
fn exact_shared_read_has_distinct_side_bindings_and_ambiguous_saved_descendants() {
    let (raw, _, schema, assignments) = joined_fixture();
    let active = raw.set_geometry("b").unwrap();
    let saved = active.column("a").unwrap();
    for right in [
        active.clone(),
        active
            .select(&[active.column("a").unwrap(), active.geometry().unwrap()])
            .unwrap(),
    ] {
        let joined = active
            .sjoin(&right, &options("left", "intersects"))
            .unwrap();
        assert_eq!(reachable_sources(&joined).unwrap().len(), 1);
        let plan = bound(&joined, &assignments, &schema);
        assert!(matches!(
            error(
                &joined.select(&[saved.clone()]).unwrap(),
                &assignments,
                &schema
            ),
            DataFrameError::AmbiguousReference { .. }
        ));
        let projected = joined
            .select(&[
                joined.column("a_right").unwrap(),
                joined.geometry().unwrap(),
            ])
            .unwrap();
        assert_eq!(
            bound(&projected, &assignments, &schema)
                .graph()
                .result
                .fields[0]
                .name,
            "a_right"
        );
        let join = plan
            .graph()
            .relations
            .iter()
            .find(|r| matches!(r.kind, BoundRelationKind::Join { .. }))
            .unwrap();
        assert!(matches!(
            join.row_identity,
            RowIdentity::Join {
                null_extended: true,
                ..
            }
        ));
        let BoundRelationKind::Join {
            left,
            right,
            condition,
            ..
        } = join.kind
        else {
            unreachable!()
        };
        let fields = |id| {
            &plan
                .graph()
                .relations
                .iter()
                .find(|r| r.id == id)
                .unwrap()
                .fields
        };
        assert!(fields(left)
            .iter()
            .all(|a| fields(right).iter().all(|b| a.field.id != b.field.id)));
        assert!(matches!(
            plan.graph().expressions[condition.0 as usize].domain,
            EvaluationDomain::JoinPairs { .. }
        ));
    }
}

#[test]
fn join_labels_omit_then_suffix_and_remap_active_attribute_collisions() {
    let (p, z, schema, assignments) = joined_fixture();
    let left = p.set_geometry("b").unwrap();
    let region = z.set_geometry("b").unwrap();
    let right = region
        .select(&[
            region.column("a").unwrap().alias("b").unwrap(),
            region.geometry().unwrap().alias("shape").unwrap(),
        ])
        .unwrap();
    let joined = left.sjoin(&right, &options("inner", "within")).unwrap();
    assert_eq!(
        bound(
            &joined.select(&[joined.geometry().unwrap()]).unwrap(),
            &assignments,
            &schema
        )
        .graph()
        .result
        .fields[0]
            .name,
        "b_left"
    );
    assert_eq!(
        bound(&joined, &assignments, &schema)
            .graph()
            .result
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["a", "b_left", "b_right"]
    );
    let duplicate = left
        .select(&[
            left.column("a").unwrap(),
            left.column("a").unwrap(),
            left.geometry().unwrap(),
        ])
        .unwrap();
    let generated = left
        .select(&[
            left.column("a").unwrap(),
            left.column("a").unwrap().alias("a_left").unwrap(),
            left.geometry().unwrap(),
        ])
        .unwrap();
    for (l, r) in [
        (&duplicate, &region),
        (&left, &duplicate),
        (&generated, &region),
    ] {
        assert!(matches!(
            error(
                &l.sjoin(r, &options("inner", "within")).unwrap(),
                &assignments,
                &schema
            ),
            DataFrameError::DuplicateLabel { .. }
        ));
    }
    assert!(matches!(
        error(
            &left
                .sjoin(
                    &region,
                    &JoinOptions::new("inner", "within", "same", "same").unwrap()
                )
                .unwrap(),
            &assignments,
            &schema
        ),
        DataFrameError::DuplicateLabel { .. }
    ));
    for (l, r) in [(&p, &region), (&left, &z)] {
        assert!(matches!(
            error(
                &l.sjoin(r, &options("inner", "within")).unwrap(),
                &assignments,
                &schema
            ),
            DataFrameError::MissingGeometry { .. }
        ));
    }
}

#[test]
fn join_dependencies_scope_and_budgets_remain_bounded_and_recoverable() {
    let (p, z, schema, assignments) = joined_fixture();
    let left = p.set_geometry("b").unwrap();
    let right = z.set_geometry("b").unwrap();
    let joined = left.sjoin(&right, &options("left", "within")).unwrap();
    let saved = right.column("a").unwrap();
    let projected = joined.select(&[saved]).unwrap();
    drop(left);
    drop(right);
    drop(p);
    drop(z);
    assert_eq!(reachable_sources(&projected).unwrap().len(), 2);
    assert!(
        bound(&projected, &assignments, &schema)
            .graph()
            .result
            .fields[0]
            .value_type
            .nullable
    );
    let sibling = source("unreachable.parquet").read().unwrap();
    assert!(matches!(
        reachable_sources(&joined.select(&[sibling.column("a").unwrap()]).unwrap()),
        Err(DataFrameError::SiblingReference { .. })
    ));
    let env = SemanticEnvironment::default();
    for (limits, name) in [
        (
            CompilerLimits {
                nodes: 3,
                ..Default::default()
            },
            "nodes",
        ),
        (
            CompilerLimits {
                fields: 3,
                ..Default::default()
            },
            "fields",
        ),
        (
            CompilerLimits {
                payload_bytes: 1,
                ..Default::default()
            },
            "payload",
        ),
        (
            CompilerLimits {
                depth: 1,
                ..Default::default()
            },
            "depth",
        ),
    ] {
        assert_eq!(
            cugeo_geometry_execution::dataframe::compile(
                &joined,
                &assignments,
                &schema,
                &env,
                &limits
            )
            .unwrap_err(),
            DataFrameError::LimitExceeded(name)
        );
    }
    bound(&joined, &assignments, &schema);
}

#[test]
fn join_options_distinguish_invalid_shapes_from_missing_capabilities() {
    assert!(matches!(
        JoinOptions::new(
            "inner",
            "intersects",
            &"s".repeat(CompilerLimits::default().payload_bytes),
            "r"
        ),
        Err(DataFrameError::LimitExceeded("payload"))
    ));
    for (how, predicate) in [
        ("right", "intersects"),
        ("full", "within"),
        ("inner", "dwithin"),
        ("right", "dwithin"),
        ("full", "dwithin"),
    ] {
        assert!(matches!(
            JoinOptions::new(how, predicate, "l", "r"),
            Err(DataFrameError::MissingCapability { .. })
        ));
    }
    for (how, predicate, option, value) in [
        ("right", "bogus", "predicate", "bogus"),
        ("full", "nope", "predicate", "nope"),
        ("unknown", "dwithin", "how", "unknown"),
    ] {
        assert_eq!(
            JoinOptions::new(how, predicate, "l", "r").unwrap_err(),
            DataFrameError::InvalidOption {
                option,
                value: value.into()
            }
        );
    }
    for (how, predicate, l, r) in [
        ("unknown", "intersects", "l", "r"),
        ("inner", "unknown", "l", "r"),
        ("inner", "within", "", "r"),
        ("inner", "within", "l", "r\0x"),
    ] {
        assert!(matches!(
            JoinOptions::new(how, predicate, l, r),
            Err(DataFrameError::InvalidOption { .. })
        ));
    }
}
