// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::InputId,
    dataframe::*,
    engine::EngineError,
    source::{FileRelation, FileSource},
};
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlTable};

fn source(path: &str) -> cugeo_geometry_execution::dataframe::Source {
    cugeo_geometry_execution::dataframe::Source::new(&FileSource {
        path: path.into(),
        format: None,
        options: Default::default(),
    })
    .unwrap()
}

#[test]
fn registered_requests_keep_opaque_identity_without_native_features_or_locators() {
    let source = cugeo_geometry_execution::dataframe::Source::registered();
    let other = cugeo_geometry_execution::dataframe::Source::registered();
    assert_ne!(source.key(), other.key());
    assert_eq!(source.clone().key(), source.key());
    assert!(matches!(source.descriptor(), SourceDescriptor::Registered));
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let projected = read
        .select(&[read.column("b").unwrap(), read.column("a").unwrap()])
        .unwrap();
    assert_eq!(
        bound(&projected, &assignments, &schema)
            .graph()
            .result
            .fields
            .len(),
        2
    );
}

#[cfg(feature = "cudf-request")]
#[test]
fn dataframe_failures_keep_typed_context_missing_requirements_and_transport() {
    use cugeo_geometry_execution::{
        failure::{Cause, DecidingFields},
        file_query::{DataFrameContext, FileQueryError, FileQueryStage, RejectionLayer},
        query_cli::{CliFailure, LocalFileQueryError},
    };
    let source = source("missing.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let invalid = read.select(&[read.column("absent").unwrap()]).unwrap();
    let context = error(&invalid, &assignments, &schema);
    let frontend = FileQueryError::dataframe(context.clone());
    assert!(
        matches!(frontend.dataframe_context(), Some(DataFrameContext::Intent(actual)) if actual == &context)
    );
    assert!(!frontend.detail().contains("ScopeId"));
    assert!(frontend.cause().is_none());
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = cugeo_geometry_execution::engine::EngineBuilder::new(&schema, &env, &limits);
    let actual = builder.read("absent").unwrap_err();
    let engine = FileQueryError::dataframe(DataFrameError::Engine(actual.clone()));
    assert_eq!(engine.cause(), Some(&Cause::Builder(actual)));
    for failure in [frontend, engine] {
        assert_eq!(failure.stage(), FileQueryStage::DataFrameCompilation);
        assert_eq!(failure.layer(), RejectionLayer::Frontend);
        assert!(failure.sql_code().is_none());
        let expected = serde_json::to_value(DecidingFields::of(failure.cause())).unwrap();
        let record = CliFailure::Run(LocalFileQueryError::Failed(failure)).record();
        assert_eq!(record["stage"], "dataframe_compilation");
        for (key, value) in expected.as_object().unwrap() {
            assert_eq!(&record[key], value);
        }
    }
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = cugeo_geometry_execution::engine::EngineBuilder::new(&schema, &env, &limits);
    let unit = builder.unit().unwrap();
    let parameter = builder.parameter("unbound").unwrap();
    let project = builder.project(&unit, &[("p", &parameter)]).unwrap();
    let outcome = builder.bind(&project).unwrap();
    let BindingOutcome::NeedsBindings {
        missing,
        diagnostics,
    } = &outcome
    else {
        panic!("unbound parameter")
    };
    let missing = missing.clone();
    let deciding = diagnostics.first().cloned();
    let failure = FileQueryError::dataframe_plan(outcome).unwrap_err();
    assert!(matches!(
        failure.dataframe_context(),
        Some(DataFrameContext::NeedsBindings)
    ));
    assert_eq!(failure.missing_bindings(), missing);
    assert_eq!(failure.binding_diagnostic(), deciding.as_ref());
    for outcome in [
        BindingOutcome::Invalid {
            diagnostics: vec![],
        },
        BindingOutcome::NeedsBindings {
            missing,
            diagnostics: vec![],
        },
    ] {
        let failure = FileQueryError::dataframe_plan(outcome).unwrap_err();
        assert!(failure.dataframe_context().is_some());
        assert!(failure.cause().is_none());
        assert!(failure.sqlstate().is_none());
    }
}
fn fixture(
    source: &cugeo_geometry_execution::dataframe::Source,
) -> (SchemaSnapshot, Vec<SourceAssignment>) {
    let schema = SchemaSnapshot {
        version: "dataframe-fixture".into(),
        inputs: vec![InputSchema {
            name: "neutral_42".into(),
            fields: vec![
                Field {
                    id: FieldId(73),
                    name: "a".into(),
                    value_type: ValueType::int64(true),
                },
                Field {
                    id: FieldId(9),
                    name: "b".into(),
                    value_type: ValueType::text(false),
                },
            ],
            shape: Shape::Relation,
            row_domain: "assigned-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let assignments = vec![SourceAssignment {
        source: source.key().clone(),
        input: InputId::try_new("neutral_42").unwrap(),
        row_domain: "assigned-rows".into(),
        locator: FileRelation::new("physical_locator").unwrap(),
    }];
    (schema, assignments)
}
fn bound(
    root: &LazyFrame,
    assignments: &[SourceAssignment],
    schema: &SchemaSnapshot,
) -> CanonicalPlan {
    let env = SemanticEnvironment::default();
    let compiled = cugeo_geometry_execution::dataframe::compile(
        root,
        assignments,
        schema,
        &env,
        &CompilerLimits::default(),
    )
    .unwrap();
    match compiled.outcome {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("{other:#?}"),
    }
}
fn error(
    root: &LazyFrame,
    assignments: &[SourceAssignment],
    schema: &SchemaSnapshot,
) -> DataFrameError {
    cugeo_geometry_execution::dataframe::compile(
        root,
        assignments,
        schema,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    )
    .unwrap_err()
}
fn sql_plan(query: &str, schema: &SchemaSnapshot) -> CanonicalPlan {
    let mut catalog = SqlCatalog {
        version: schema.version.clone(),
        ..Default::default()
    };
    catalog.tables = schema
        .inputs
        .iter()
        .map(|input| SqlTable {
            schema: "public".into(),
            name: input.name.clone(),
            source_types: cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .fields(&input.fields),
            declaration: input.clone(),
            plain_relation: true,
            geometry_typmods: Default::default(),
        })
        .collect();
    match cugeo_geometry_sql::compile(query, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(result) => result.plan,
        other => panic!("{other:#?}"),
    }
}

#[test]
fn ordered_aliased_duplicates_match_sql_and_keep_metadata_and_lineage() {
    let source = source("/unavailable/no-native.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let a = read.column("a").unwrap();
    let root = read
        .select(&[
            read.column("b").unwrap(),
            a.alias("renamed").unwrap(),
            a.clone(),
        ])
        .unwrap();
    let plan = bound(&root, &assignments, &schema);
    // Canonical equivalence ignores presentation aliases; the public result
    // schema and explicit bound lineage independently enforce this contract.
    assert!(plan.semantically_equivalent(&sql_plan(
        "SELECT b, a AS renamed, a FROM neutral_42",
        &schema
    )));
    let fields = &plan.graph().result.fields;
    assert_eq!(
        fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
        ["b", "renamed", "a"]
    );
    assert_eq!(
        fields.iter().map(|f| &f.value_type).collect::<Vec<_>>(),
        [
            &ValueType::text(false),
            &ValueType::int64(true),
            &ValueType::int64(true)
        ]
    );
    assert_ne!(fields[1].id, fields[2].id);
    let read_fields = &plan.graph().relations[0].fields;
    assert_eq!(
        read_fields[0].lineage,
        FieldLineage::Input {
            input: "neutral_42".into(),
            field: FieldId(73)
        }
    );
    assert_eq!(
        read_fields[1].lineage,
        FieldLineage::Input {
            input: "neutral_42".into(),
            field: FieldId(9)
        }
    );
    let projected = plan.graph().relations.last().unwrap();
    for (field, expected) in projected.fields.iter().zip([
        read_fields[1].field.id,
        read_fields[0].field.id,
        read_fields[0].field.id,
    ]) {
        let FieldLineage::Expression { occurrence } = field.lineage else {
            panic!()
        };
        assert_eq!(
            plan.graph()
                .expressions
                .iter()
                .find(|e| e.id == occurrence)
                .unwrap()
                .kind,
            BoundExprKind::Field { field: expected }
        );
    }
    assert_eq!(
        plan.graph().relations[0].row_identity,
        RowIdentity::Source {
            input: "neutral_42".into(),
            domain: "assigned-rows".into(),
            occurrence: RelationId(0)
        }
    );
}

#[test]
fn roots_and_saved_columns_survive_handles_failures_and_changed_declarations() {
    let source = source("missing.parquet");
    let (mut schema, assignments) = fixture(&source);
    let (root, sibling) = {
        let read = source.read().unwrap();
        let a = read.column("a").unwrap();
        (
            read.select(&[a.alias("kept").unwrap()]).unwrap(),
            read.select(&[read.column("b").unwrap()]).unwrap(),
        )
    };
    let first = bound(&root, &assignments, &schema);
    let second = bound(&root, &assignments, &schema);
    assert!(first.semantically_equivalent(&second));
    let missing = SchemaSnapshot::default();
    assert!(matches!(
        error(&root, &assignments, &missing),
        DataFrameError::Assignment {
            cause: AssignmentError::MissingDeclaration,
            ..
        }
    ));
    assert!(first.semantically_equivalent(&bound(&root, &assignments, &schema)));
    schema.inputs[0].fields[0].id = FieldId(809);
    schema.inputs[0].fields[0].value_type = ValueType::float64(false);
    let changed = bound(&root, &assignments, &schema);
    assert_eq!(
        changed.graph().result.fields[0].value_type,
        ValueType::float64(false)
    );
    assert_eq!(
        changed.graph().relations[0].fields[0].lineage,
        FieldLineage::Input {
            input: "neutral_42".into(),
            field: FieldId(809)
        }
    );
    assert_eq!(
        bound(&sibling, &assignments, &schema).graph().result.fields[0].value_type,
        ValueType::text(false)
    );
    drop(root);
    drop(source);
    assert_eq!(first.graph().result.fields[0].name, "kept");
}

#[test]
fn source_keys_occurrences_and_first_use_are_independent_of_path_spelling() {
    let a = source("same.parquet");
    let b = source("same.parquet");
    assert_ne!(a.key(), b.key());
    let ar = a.read().unwrap();
    let another = a.read().unwrap();
    let br = b.read().unwrap();
    assert_ne!(ar.scope(), another.scope());
    let root = ar
        .select(&[
            br.column("b").unwrap(),
            another.column("a").unwrap(),
            ar.column("a").unwrap(),
        ])
        .unwrap();
    assert!(matches!(
        reachable_sources(&root),
        Err(DataFrameError::SiblingReference { .. })
    ));
    let selected = ar
        .select(&[
            ar.column("a").unwrap(),
            ar.column("a").unwrap().alias("again").unwrap(),
        ])
        .unwrap();
    let requests = reachable_sources(&selected).unwrap();
    assert_eq!(
        requests.iter().map(|s| s.key()).collect::<Vec<_>>(),
        [a.key()]
    );
    let other = reachable_sources(&br).unwrap();
    assert_eq!(other[0].key(), b.key());
    let cugeo_geometry_execution::dataframe::SourceDescriptor::File(first) =
        requests[0].descriptor()
    else {
        panic!("expected file description");
    };
    let cugeo_geometry_execution::dataframe::SourceDescriptor::File(second) = other[0].descriptor()
    else {
        panic!("expected file description");
    };
    assert_eq!(first.path, second.path);
    let (schema, assignments) = fixture(&a);
    let foreign = another.select(&[ar.column("a").unwrap()]).unwrap();
    assert_eq!(
        error(&foreign, &assignments, &schema),
        DataFrameError::SiblingReference {
            scope: another.scope().clone(),
            defining: ar.scope().clone(),
            name: "a".into()
        }
    );
    let own = another.select(&[another.column("a").unwrap()]).unwrap();
    assert_eq!(
        bound(&own, &assignments, &schema).graph().result.fields[0].value_type,
        ValueType::int64(true)
    );
    assert_eq!(reachable_sources(&own).unwrap()[0].key(), a.key());
}

#[test]
fn reachable_snapshot_ignores_unused_failing_branches_and_declarations() {
    let a = source("a.parquet");
    let unused = source("unavailable.parquet").read().unwrap();
    let _bad = unused.select(&[unused.column("missing").unwrap()]).unwrap();
    let (mut schema, mut assignments) = fixture(&a);
    let read = a.read().unwrap();
    let root = read.select(&[read.column("a").unwrap()]).unwrap();
    let clean = bound(&root, &assignments, &schema);
    let mut poison = schema.inputs[0].clone();
    poison.name = "unused".into();
    poison.fields[1].id = poison.fields[0].id;
    schema.inputs.extend([poison.clone(), poison]);
    assignments.push(SourceAssignment {
        source: source("unused.parquet").key().clone(),
        ..assignments[0].clone()
    });
    let env = SemanticEnvironment::default();
    let result = cugeo_geometry_execution::dataframe::compile(
        &root,
        &assignments,
        &schema,
        &env,
        &CompilerLimits::default(),
    )
    .unwrap();
    assert_eq!(result.declarations.inputs.len(), 1);
    assert!(std::ptr::eq(result.environment, &env));
    let BindingOutcome::Bound { plan, .. } = result.outcome else {
        panic!()
    };
    assert!(plan.matches_declarations(&result.declarations, &env));
    assert!(clean.semantically_equivalent(&plan));
    assert_eq!(
        reachable_sources(&root)
            .unwrap()
            .iter()
            .map(|s| s.key().clone())
            .collect::<Vec<_>>(),
        [a.key().clone()]
    );
}

#[test]
fn request_assignments_are_explicit_and_consistent() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (schema, assignments) = fixture(&source);
    for (assignments, schema, cause) in [
        (vec![], schema.clone(), AssignmentError::Missing),
        (
            [assignments.clone(), assignments.clone()].concat(),
            schema.clone(),
            AssignmentError::Duplicate,
        ),
        (
            assignments.clone(),
            SchemaSnapshot::default(),
            AssignmentError::MissingDeclaration,
        ),
        (
            assignments.clone(),
            SchemaSnapshot {
                inputs: [schema.inputs.clone(), schema.inputs.clone()].concat(),
                ..schema.clone()
            },
            AssignmentError::AmbiguousDeclaration,
        ),
        (
            vec![SourceAssignment {
                row_domain: "wrong".into(),
                ..assignments[0].clone()
            }],
            schema.clone(),
            AssignmentError::RowDomain,
        ),
    ] {
        assert_eq!(
            error(&read, &assignments, &schema),
            DataFrameError::Assignment {
                source: source.key().clone(),
                cause
            }
        );
    }
    // The neutral declaration name differs from the physical locator.
    assert_eq!(
        bound(&read, &assignments, &schema).graph().result.fields[0].name,
        "a"
    );
}

#[test]
fn missing_and_ambiguous_exact_labels_report_the_defining_scope() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (mut schema, assignments) = fixture(&source);
    let missing = read.select(&[read.column("A").unwrap()]).unwrap();
    assert!(error(&missing, &assignments, &schema)
        .common_cause()
        .is_none());
    assert_eq!(
        error(&missing, &assignments, &schema),
        DataFrameError::MissingName {
            scope: read.scope().clone(),
            name: "A".into()
        }
    );
    schema.inputs[0].fields[1].name = "a".into();
    let ambiguous = read.select(&[read.column("a").unwrap()]).unwrap();
    assert_eq!(
        error(&ambiguous, &assignments, &schema),
        DataFrameError::AmbiguousName {
            scope: read.scope().clone(),
            name: "a".into()
        }
    );
}

#[test]
fn aliases_retain_lineage_dropped_and_sibling_fields_do_not_rebind_by_name() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (schema, assignments) = fixture(&source);
    let saved = read.column("a").unwrap();
    let alias = read.select(&[saved.alias("unique").unwrap()]).unwrap();
    let carried = alias.select(&[saved.clone()]).unwrap();
    assert_eq!(
        bound(&carried, &assignments, &schema).graph().result.fields[0].name,
        "a"
    );
    let replacement = read
        .select(&[read.column("b").unwrap().alias("a").unwrap()])
        .unwrap();
    let dropped = replacement.select(&[saved]).unwrap();
    assert_eq!(
        error(&dropped, &assignments, &schema),
        DataFrameError::DroppedReference {
            scope: replacement.scope().clone(),
            defining: read.scope().clone(),
            name: "a".into()
        }
    );
    let sibling = read.select(&[read.column("a").unwrap()]).unwrap();
    let rejected = alias.select(&[sibling.column("a").unwrap()]).unwrap();
    assert_eq!(
        error(&rejected, &assignments, &schema),
        DataFrameError::SiblingReference {
            scope: alias.scope().clone(),
            defining: sibling.scope().clone(),
            name: "a".into()
        }
    );
    assert_eq!(
        bound(&alias, &assignments, &schema).graph().result.fields[0].name,
        "unique"
    );
}

#[test]
fn duplicate_descendants_are_distinct_from_duplicate_output_labels() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (schema, assignments) = fixture(&source);
    let a = read.column("a").unwrap();
    let duplicate = read
        .select(&[a.clone(), a.alias("other").unwrap()])
        .unwrap();
    let ambiguous = duplicate.select(&[a.clone()]).unwrap();
    assert_eq!(
        error(&ambiguous, &assignments, &schema),
        DataFrameError::AmbiguousReference {
            scope: duplicate.scope().clone(),
            defining: read.scope().clone(),
            name: "a".into()
        }
    );
    let explicit = duplicate
        .select(&[duplicate.column("other").unwrap()])
        .unwrap();
    assert_eq!(
        bound(&explicit, &assignments, &schema)
            .graph()
            .result
            .fields[0]
            .name,
        "other"
    );
    let disambiguated = explicit.select(&[a.clone()]).unwrap();
    assert_eq!(
        bound(&disambiguated, &assignments, &schema)
            .graph()
            .result
            .fields[0]
            .name,
        "a"
    );
    let labels = read.select(&[a.clone(), a]).unwrap();
    assert_eq!(
        bound(&labels, &assignments, &schema)
            .graph()
            .result
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["a", "a"]
    );
    let missing = labels.select(&[labels.column("a").unwrap()]).unwrap();
    assert_eq!(
        error(&missing, &assignments, &schema),
        DataFrameError::AmbiguousName {
            scope: labels.scope().clone(),
            name: "a".into()
        }
    );
}

#[test]
fn engine_and_binder_causes_are_preserved_without_frontend_reclassification() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (mut schema, assignments) = fixture(&source);
    let env = SemanticEnvironment {
        profile: "unadmitted".into(),
        ..Default::default()
    };
    let result = cugeo_geometry_execution::dataframe::compile(
        &read,
        &assignments,
        &schema,
        &env,
        &CompilerLimits::default(),
    )
    .unwrap();
    let BindingOutcome::Invalid { diagnostics } = result.outcome else {
        panic!()
    };
    assert_eq!(diagnostics[0].code, DiagnosticCode::UnsupportedProfile);
    #[cfg(feature = "cudf-request")]
    {
        let failure = cugeo_geometry_execution::file_query::FileQueryError::dataframe_plan(
            BindingOutcome::Invalid {
                diagnostics: diagnostics.clone(),
            },
        )
        .unwrap_err();
        assert_eq!(failure.binding_diagnostic(), diagnostics.first());
        assert!(matches!(
            failure.dataframe_context(),
            Some(cugeo_geometry_execution::file_query::DataFrameContext::Invalid)
        ));
    }
    schema.inputs[0].fields[1].id = schema.inputs[0].fields[0].id;
    let project = read.select(&[read.column("a").unwrap()]).unwrap();
    assert_eq!(
        error(&project, &assignments, &schema),
        DataFrameError::Engine(EngineError::AmbiguousField)
    );
    let common = error(&project, &assignments, &schema)
        .common_cause()
        .unwrap();
    assert_eq!(
        common,
        cugeo_geometry_execution::failure::Cause::Builder(EngineError::AmbiguousField)
    );
    assert_eq!(
        common.outcome(),
        cugeo_geometry_execution::failure::Outcome::Error
    );
}

#[test]
fn incremental_retention_and_compile_limits_reject_without_damaging_roots() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (schema, assignments) = fixture(&source);
    let mut deep = read.clone();
    let mut rejected = 0;
    for _ in 0..10_000 {
        match deep.select(&[]) {
            Ok(next) => deep = next,
            Err(DataFrameError::LimitExceeded("depth")) => rejected += 1,
            other => panic!("{other:?}"),
        }
    }
    assert!(rejected > 0);
    assert_eq!(reachable_sources(&deep).unwrap()[0].key(), source.key());
    drop(deep);
    let a = read.column("a").unwrap();
    let root = read.select(&[a]).unwrap();
    for limits in [
        CompilerLimits {
            depth: 1,
            ..Default::default()
        },
        CompilerLimits {
            nodes: 1,
            ..Default::default()
        },
        CompilerLimits {
            fields: 1,
            ..Default::default()
        },
        CompilerLimits {
            payload_bytes: 1,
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
                | Err(DataFrameError::Engine(EngineError::LimitExceeded(_)))
        ));
    }
    assert_eq!(
        bound(&root, &assignments, &schema).graph().result.fields[0].name,
        "a"
    );
}

#[test]
fn independent_sources_do_not_share_scope_even_with_matching_source_ids() {
    let a = source("same.parquet");
    let b = source("same.parquet");
    let (mut schema, mut assignments) = fixture(&a);
    let mut declaration = schema.inputs[0].clone();
    declaration.name = "neutral_99".into();
    declaration.row_domain = "other-rows".into();
    schema.inputs.push(declaration);
    assignments.push(SourceAssignment {
        source: b.key().clone(),
        input: InputId::try_new("neutral_99").unwrap(),
        row_domain: "other-rows".into(),
        locator: FileRelation::new("other_locator").unwrap(),
    });
    let ar = a.read().unwrap();
    let br = b.read().unwrap();
    let root = ar.select(&[br.column("a").unwrap()]).unwrap();
    assert_eq!(
        error(&root, &assignments, &schema),
        DataFrameError::SiblingReference {
            scope: ar.scope().clone(),
            defining: br.scope().clone(),
            name: "a".into()
        }
    );
    assignments[1].input = assignments[0].input.clone();
    assignments[1].locator = assignments[0].locator.clone();
    assert_eq!(
        error(&root, &assignments, &schema),
        DataFrameError::SiblingReference {
            scope: ar.scope().clone(),
            defining: br.scope().clone(),
            name: "a".into()
        }
    );
}

#[test]
fn geometry_metadata_and_preserved_row_domain_come_from_canonical_binding() {
    let source = source("missing.parquet");
    let read = source.read().unwrap();
    let (mut schema, assignments) = fixture(&source);
    let geometry = ValueType::geometry([Family::Point, Family::Polygon], true);
    schema.inputs[0].fields[1].value_type = geometry.clone();
    schema.inputs[0].active_geometry = Some(FieldId(9));
    let root = read
        .select(&[read.column("b").unwrap().alias("shape").unwrap()])
        .unwrap();
    let plan = bound(&root, &assignments, &schema);
    assert_eq!(plan.graph().result.fields[0].value_type, geometry);
    let output = plan.graph().relations.last().unwrap();
    assert_eq!(
        output.active_geometry,
        Some(plan.graph().result.fields[0].id)
    );
    assert_eq!(
        output.row_identity,
        RowIdentity::Preserve {
            input: RelationId(0)
        }
    );
    assert_eq!(plan.graph().result.shape, Shape::Relation);
}

mod geometry;
mod grouped;
mod safety;

mod joins;
mod scalars;
