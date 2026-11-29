// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn counts_bind_fresh_groups_and_nonnullable_int64_in_request_order() {
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let grouped = read.groupby(&["b", "a"], false, false, false).unwrap();
    for (root, sql) in [
        (
            grouped
                .agg(&[("valid", ("a", "count")), ("other", ("b", "count"))])
                .unwrap(),
            "SELECT b,a,count(a) AS valid,count(b) AS other FROM neutral_42 GROUP BY b,a",
        ),
        (
            grouped.size("rows").unwrap(),
            "SELECT b,a,count(*) AS rows FROM neutral_42 GROUP BY b,a",
        ),
    ] {
        for _ in 0..2 {
            let plan = bound(&root, &assignments, &schema);
            let selected = root
                .select(
                    &plan
                        .graph()
                        .result
                        .fields
                        .iter()
                        .map(|f| root.column(&f.name).unwrap())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            assert!(bound(&selected, &assignments, &schema)
                .semantically_equivalent(&sql_plan(sql, &schema)));
            let fields = &plan.graph().result.fields;
            assert_eq!(fields[0].name, "b");
            assert_eq!(fields[1].name, "a");
            for field in &fields[2..] {
                assert_eq!(field.value_type, ValueType::int64(false));
            }
            assert!(matches!(
                plan.graph().relations.last().unwrap().row_identity,
                RowIdentity::Group { .. }
            ));
        }
    }
    let root = grouped
        .agg(&[("b", ("a", "count")), ("last", ("b", "count"))])
        .unwrap();
    let plan = bound(&root, &assignments, &schema);
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["b", "a", "b", "last"]
    );
    assert!(matches!(
        error(
            &root.select(&[root.column("b").unwrap()]).unwrap(),
            &assignments,
            &schema
        ),
        DataFrameError::AmbiguousName { .. }
    ));
}

#[test]
fn grouping_is_an_identity_barrier_for_keys_counts_and_projected_ancestors() {
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let intermediate = read
        .select(&[read.column("a").unwrap(), read.column("b").unwrap()])
        .unwrap();
    let saved_key = intermediate.column("b").unwrap();
    let root = intermediate
        .groupby(&["b"], false, false, false)
        .unwrap()
        .agg(&[("a", ("a", "count"))])
        .unwrap();
    let descendant = root
        .select(&[root.column("b").unwrap(), root.column("a").unwrap()])
        .unwrap();
    for stale in [
        saved_key,
        read.column("b").unwrap(),
        read.column("a").unwrap(),
    ] {
        let invalid = descendant.select(&[stale]).unwrap();
        assert!(matches!(
            error(&invalid, &assignments, &schema),
            DataFrameError::DroppedReference { .. }
        ));
    }
    let sibling = source.read().unwrap();
    let invalid = root.select(&[sibling.column("b").unwrap()]).unwrap();
    assert!(matches!(
        reachable_sources(&invalid),
        Err(DataFrameError::SiblingReference { .. })
    ));
    drop(intermediate);
    drop(read);
    drop(source);
    assert_eq!(reachable_sources(&descendant).unwrap().len(), 1);
    assert_eq!(
        bound(&descendant, &assignments, &schema)
            .graph()
            .result
            .fields
            .len(),
        2
    );
}

#[test]
fn grouped_labels_use_shared_missing_ambiguous_and_catalog_type_rules() {
    let source = source("missing.parquet");
    let (mut schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    for root in [
        read.groupby(&["absent"], false, false, false)
            .unwrap()
            .size("n")
            .unwrap(),
        read.groupby(&["b"], false, false, false)
            .unwrap()
            .agg(&[("n", ("absent", "count"))])
            .unwrap(),
    ] {
        assert!(matches!(
            error(&root, &assignments, &schema),
            DataFrameError::MissingName { .. }
        ));
    }
    let duplicate = read
        .select(&[read.column("b").unwrap(), read.column("b").unwrap()])
        .unwrap();
    for root in [
        duplicate
            .groupby(&["b"], false, false, false)
            .unwrap()
            .size("n")
            .unwrap(),
        duplicate
            .groupby(&["b"], false, false, false)
            .unwrap()
            .agg(&[("n", ("b", "count"))])
            .unwrap(),
    ] {
        assert!(matches!(
            error(&root, &assignments, &schema),
            DataFrameError::AmbiguousName { .. }
        ));
    }
    for value_type in [
        ValueType::boolean(true),
        ValueType::float64(true),
        ValueType {
            data: DataType::Date,
            nullable: true,
        },
    ] {
        assert!(catalog::grouping_key_type(&value_type.data));
        schema.inputs[0].fields[0].value_type = value_type.clone();
        let root = read
            .groupby(&["a"], false, false, false)
            .unwrap()
            .size("n")
            .unwrap();
        let plan = bound(&root, &assignments, &schema);
        assert_eq!(plan.graph().result.fields[0].value_type, value_type);
    }
}

#[test]
fn unknown_aggregate_names_outrank_capability_refusals_in_either_order() {
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let grouped = read.groupby(&["b"], false, false, false).unwrap();
    for unsupported in ["sum", "mean", "min", "max"] {
        for names in [[unsupported, "median"], ["median", unsupported]] {
            assert_eq!(
                grouped
                    .agg(&[
                        ("first", ("missing", names[0])),
                        ("second", ("missing", names[1]))
                    ])
                    .unwrap_err(),
                DataFrameError::UnknownAggregate("median".into())
            );
            let valid = grouped.agg(&[("ok", ("a", "count"))]).unwrap();
            assert_eq!(
                bound(&valid, &assignments, &schema).graph().result.fields[1].value_type,
                ValueType::int64(false)
            );
        }
    }
}

#[cfg(feature = "cudf-request")]
#[test]
fn grouped_frontend_refusals_keep_finite_context_without_a_fake_common_cause() {
    use cugeo_geometry_execution::{
        failure::RefusalClass,
        file_query::{DataFrameContext, FileQueryError, FileQueryStage, RejectionLayer},
    };
    let read = source("missing.parquet").read().unwrap();
    let grouped = read.groupby(&["a"], false, false, false).unwrap();
    let mut errors = vec![];
    for options in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        errors.push(
            read.groupby(&["a"], options.0, options.1, options.2)
                .unwrap_err(),
        );
    }
    for name in ["sum", "mean", "min", "max"] {
        errors.push(grouped.agg(&[("n", ("a", name))]).unwrap_err());
    }
    for error in errors {
        let failure = FileQueryError::dataframe(error.clone());
        assert_eq!(failure.stage(), FileQueryStage::DataFrameCompilation);
        assert_eq!(failure.layer(), RejectionLayer::Frontend);
        assert_eq!(
            failure.refusal_class(),
            Some(RefusalClass::MissingCapability)
        );
        assert!(failure.cause().is_none());
        assert!(
            matches!(failure.dataframe_context(), Some(DataFrameContext::Intent(actual)) if actual == &error)
        );
    }
    assert_eq!(
        read.groupby(&[], false, false, false).unwrap_err(),
        DataFrameError::EmptyGroupingKeys
    );
    assert_eq!(
        grouped.agg(&[]).unwrap_err(),
        DataFrameError::EmptyAggregates
    );
    assert_eq!(
        grouped.agg(&[("n", ("a", "median"))]).unwrap_err(),
        DataFrameError::UnknownAggregate("median".into())
    );
}

#[test]
fn grouping_checks_retained_payload_fields_and_depth_before_cloning() {
    let read = source("missing.parquet").read().unwrap();
    let limits = CompilerLimits::default();
    assert!(matches!(
        read.groupby(&vec!["a"; limits.fields + 1], false, false, false),
        Err(DataFrameError::LimitExceeded("fields"))
    ));
    let label = "x".repeat(limits.payload_bytes);
    assert!(matches!(
        read.groupby(&[&label], false, false, false),
        Err(DataFrameError::LimitExceeded("payload"))
    ));
    let grouped = read.groupby(&["a"], false, false, false).unwrap();
    assert!(matches!(
        grouped.size(&label),
        Err(DataFrameError::LimitExceeded("payload"))
    ));
    assert!(matches!(
        grouped.agg(&vec![("n", ("a", "count")); limits.fields + 1]),
        Err(DataFrameError::LimitExceeded("fields"))
    ));
    let mut root = read;
    let mut refused = false;
    for _ in 0..=limits.depth {
        match root
            .groupby(&["a"], false, false, false)
            .and_then(|g| g.size("rows"))
        {
            Ok(next) => root = next,
            Err(DataFrameError::LimitExceeded("depth")) => {
                refused = true;
                break;
            }
            other => panic!("{other:?}"),
        }
    }
    assert!(refused);
}
