// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn ordinary_projection_chains_charge_shared_ancestry_once() {
    for width in [1, 2, 5, 20] {
        let source = source("missing.parquet");
        let (schema, assignments) = fixture(&source);
        let mut root = source.read().unwrap();
        for _ in 0..60 {
            let columns = (0..width)
                .map(|i| {
                    root.column("a")
                        .unwrap()
                        .alias(if i == 0 { "a" } else { "duplicate" })
                        .unwrap()
                })
                .collect::<Vec<_>>();
            root = root.select(&columns).unwrap();
        }
        let plan = bound(&root, &assignments, &schema);
        assert_eq!(
            plan.graph()
                .result
                .fields
                .iter()
                .map(|f| (f.name.as_str(), f.value_type.clone()))
                .collect::<Vec<_>>(),
            (0..width)
                .map(|i| (
                    if i == 0 { "a" } else { "duplicate" },
                    ValueType::int64(true)
                ))
                .collect::<Vec<_>>()
        );
        let limits = CompilerLimits {
            nodes: 60,
            ..Default::default()
        };
        assert_eq!(
            cugeo_geometry_execution::dataframe::compile(
                &root,
                &assignments,
                &schema,
                &SemanticEnvironment::default(),
                &limits
            )
            .unwrap_err(),
            DataFrameError::LimitExceeded("nodes")
        );
        assert_eq!(reachable_sources(&root).unwrap()[0].key(), source.key());
    }
}

#[test]
fn sibling_scope_precedes_discovery_and_missing_assignments() {
    let a = source("missing-a.parquet").read().unwrap();
    let b = source("missing-b.parquet").read().unwrap();
    let root = a.select(&[b.column("a").unwrap()]).unwrap();
    let expected = DataFrameError::SiblingReference {
        scope: a.scope().clone(),
        defining: b.scope().clone(),
        name: "a".into(),
    };
    assert_eq!(reachable_sources(&root).unwrap_err(), expected);
    assert_eq!(error(&root, &[], &SchemaSnapshot::default()), expected);
    let selected = a.select(&[a.column("a").unwrap()]).unwrap();
    assert_eq!(
        reachable_sources(&selected).unwrap()[0].key(),
        reachable_sources(&a).unwrap()[0].key()
    );
}

#[test]
fn debug_formats_shared_graph_handles_with_bounded_output() {
    struct BoundedOutput(usize);
    impl std::fmt::Write for BoundedOutput {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0 = self.0.checked_sub(text.len()).ok_or(std::fmt::Error)?;
            Ok(())
        }
    }
    let mut root = source("missing.parquet").read().unwrap();
    for _ in 0..3 {
        let a = root.column("a").unwrap();
        let cols = (0..20)
            .map(|i| a.alias(if i == 0 { "a" } else { "b" }).unwrap())
            .collect::<Vec<_>>();
        root = root.select(&cols).unwrap();
    }
    assert!(std::fmt::write(&mut BoundedOutput(4096), format_args!("{root:?}")).is_ok());
    let column = root.column("a").unwrap();
    assert!(std::fmt::write(&mut BoundedOutput(4096), format_args!("{column:?}")).is_ok());
}

#[test]
fn declaration_payload_is_checked_before_clone_and_only_for_reachable_inputs() {
    let source = source("missing.parquet");
    let (mut schema, assignments) = fixture(&source);
    let root = source.read().unwrap();
    let limits = CompilerLimits {
        payload_bytes: 4096,
        ..Default::default()
    };
    let env = SemanticEnvironment::default();
    let mut unused = schema.inputs[0].clone();
    unused.name = "unreachable".into();
    unused.fields[0].name = "x".repeat(65536);
    schema.inputs.push(unused);
    let compiled =
        cugeo_geometry_execution::dataframe::compile(&root, &assignments, &schema, &env, &limits)
            .unwrap();
    assert!(matches!(compiled.outcome, BindingOutcome::Bound { .. }));
    assert_eq!(compiled.declarations.inputs, [schema.inputs[0].clone()]);
    schema.inputs[0].fields[0].name = "x".repeat(65536);
    assert_eq!(
        cugeo_geometry_execution::dataframe::compile(&root, &assignments, &schema, &env, &limits)
            .unwrap_err(),
        DataFrameError::LimitExceeded("payload")
    );
}

#[test]
fn bare_read_preserves_complete_ordered_declared_metadata() {
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let plan = bound(&source.read().unwrap(), &assignments, &schema);
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.value_type.clone()))
            .collect::<Vec<_>>(),
        [("a", ValueType::int64(true)), ("b", ValueType::text(false))]
    );
}

#[test]
fn nested_options_depth_boundary_applies_before_source_retention() {
    let depth = CompilerLimits::default().depth;
    for nesting in [depth - 3, depth - 2, depth - 1] {
        let mut value = serde_json::Value::Null;
        for _ in 0..nesting {
            value = serde_json::Value::Array(vec![value]);
        }
        let descriptor = FileSource {
            path: "missing.parquet".into(),
            format: None,
            options: serde_json::Map::from_iter([("nested".into(), value)]),
        };
        let result = cugeo_geometry_execution::dataframe::Source::new(&descriptor);
        if nesting == depth - 1 {
            assert!(matches!(
                result,
                Err(DataFrameError::LimitExceeded("depth"))
            ));
        } else {
            let source = result.unwrap();
            if nesting == depth - 2 {
                assert!(matches!(
                    source.read(),
                    Err(DataFrameError::LimitExceeded("depth"))
                ));
            } else {
                let read = source.read().unwrap();
                assert_eq!(reachable_sources(&read).unwrap()[0].key(), source.key());
                assert!(matches!(
                    read.column("a"),
                    Err(DataFrameError::LimitExceeded("depth"))
                ));
            }
        }
    }
}

#[test]
fn projection_dependency_depth_boundary_is_preserved_for_shared_ancestry() {
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let mut root = source.read().unwrap();
    for _ in 0..(CompilerLimits::default().depth - 2) / 2 {
        root = root.select(&[root.column("a").unwrap()]).unwrap();
    }
    assert!(matches!(
        root.column("a"),
        Err(DataFrameError::LimitExceeded("depth"))
    ));
    assert_eq!(
        bound(&root, &assignments, &schema).graph().result.fields[0].value_type,
        ValueType::int64(true)
    );
    let limits = CompilerLimits {
        depth: CompilerLimits::default().depth - 1,
        ..Default::default()
    };
    assert_eq!(
        cugeo_geometry_execution::dataframe::compile(
            &root,
            &assignments,
            &schema,
            &SemanticEnvironment::default(),
            &limits
        )
        .unwrap_err(),
        DataFrameError::LimitExceeded("depth")
    );
}

#[test]
fn replacement_aliases_charge_only_the_retained_label() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let label = "x".repeat(256 * 1024);
    let mut col = read.column("a").unwrap();
    for _ in 0..1100 {
        col = col.alias(&label).unwrap();
    }
    let (schema, assignments) = fixture(&source);
    let plan = bound(&read.select(&[col]).unwrap(), &assignments, &schema);
    assert_eq!(plan.graph().result.fields[0].name, label);
}

#[test]
fn real_field_and_alias_growth_obey_stricter_frontend_budgets() {
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let mut root = source.read().unwrap();
    for _ in 0..3 {
        root = root
            .select(&[root.column("a").unwrap(), root.column("b").unwrap()])
            .unwrap();
    }
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits {
        fields: 4,
        ..Default::default()
    };
    assert_eq!(
        cugeo_geometry_execution::dataframe::compile(&root, &assignments, &schema, &env, &limits)
            .unwrap_err(),
        DataFrameError::LimitExceeded("fields")
    );
    let root = root
        .select(&[root.column("a").unwrap().alias(&"x".repeat(5000)).unwrap()])
        .unwrap();
    let limits = CompilerLimits {
        payload_bytes: 4096,
        ..Default::default()
    };
    assert_eq!(
        cugeo_geometry_execution::dataframe::compile(&root, &assignments, &schema, &env, &limits)
            .unwrap_err(),
        DataFrameError::LimitExceeded("payload")
    );
}

#[test]
fn bare_read_declaration_field_budget_ignores_unreachable_inputs() {
    let source = source("missing.parquet");
    let (mut schema, assignments) = fixture(&source);
    let root = source.read().unwrap();
    let mut unused = schema.inputs[0].clone();
    unused.name = "unreachable".into();
    unused.fields.push(Field {
        id: FieldId(1000),
        name: "extra".into(),
        value_type: ValueType::boolean(false),
    });
    schema.inputs.push(unused);
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits {
        fields: 2,
        ..Default::default()
    };
    let compiled =
        cugeo_geometry_execution::dataframe::compile(&root, &assignments, &schema, &env, &limits)
            .unwrap();
    assert_eq!(compiled.declarations.inputs, [schema.inputs[0].clone()]);
    assert_eq!(reachable_sources(&root).unwrap()[0].key(), source.key());
    let BindingOutcome::Bound { plan, .. } = compiled.outcome else {
        panic!("expected a bound bare read")
    };
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.value_type.clone()))
            .collect::<Vec<_>>(),
        [("a", ValueType::int64(true)), ("b", ValueType::text(false))]
    );
    assert_eq!(
        plan.graph().relations[0]
            .fields
            .iter()
            .map(|f| f.lineage.clone())
            .collect::<Vec<_>>(),
        schema.inputs[0]
            .fields
            .iter()
            .map(|f| FieldLineage::Input {
                input: assignments[0].input.as_str().into(),
                field: f.id,
            })
            .collect::<Vec<_>>()
    );
    let limits = CompilerLimits {
        fields: 1,
        ..Default::default()
    };
    assert_eq!(
        cugeo_geometry_execution::dataframe::compile(&root, &assignments, &schema, &env, &limits)
            .unwrap_err(),
        DataFrameError::LimitExceeded("fields")
    );
}
