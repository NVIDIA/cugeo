// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    Axes, BoundRelationKind, CanonicalPlan, DataType, DiagnosticCode, Family, FieldId,
    FieldLineage, PropertyState, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, GeometryTypmod, SqlCatalog, SqlColumnSchema, SqlLimits,
    SqlRelationSchema,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn spatialbench() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:?}"),
    }
}

fn input_requirements(
    compiled: &CompiledSql,
    catalog: &SqlCatalog,
) -> Vec<cugeo_geometry_plan::InputRequirement> {
    cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &catalog.semantics,
    )
    .unwrap()
}

/// Source column names each Read of `input` binds, per Read.
fn reads(compiled: &CompiledSql, catalog: &SqlCatalog, input: &str) -> Vec<Vec<String>> {
    let table = catalog
        .tables
        .iter()
        .find(|table| table.declaration.name == input)
        .unwrap();
    let name = |source: FieldId| {
        table
            .declaration
            .fields
            .iter()
            .find(|field| field.id == source)
            .unwrap()
            .name
            .clone()
    };
    compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter(|relation| {
            matches!(&relation.kind, BoundRelationKind::Read { input: read, .. } if read == input)
        })
        .map(|relation| {
            relation
                .fields
                .iter()
                .map(|field| match &field.lineage {
                    FieldLineage::Input { field, .. } => name(*field),
                    other => panic!("Read lineage {other:?}"),
                })
                .collect()
        })
        .collect()
}

fn result_names(plan: &CanonicalPlan) -> Vec<String> {
    plan.graph()
        .result
        .fields
        .iter()
        .map(|field| field.name.clone())
        .collect()
}

fn projects(plan: &CanonicalPlan) -> usize {
    plan.graph()
        .relations
        .iter()
        .filter(|relation| matches!(relation.kind, BoundRelationKind::Project { .. }))
        .count()
}

#[test]
fn a_column_named_only_by_a_dropped_item_is_neither_read_nor_required() {
    let catalog = spatialbench();
    for (nested, flat, input, read) in [
        (
            "SELECT * FROM (SELECT f, k FROM (SELECT t_tripkey AS k, t_fare AS f, t_tip FROM trip) s) s2 ORDER BY k LIMIT 3",
            "SELECT * FROM (SELECT t_fare AS f, t_tripkey AS k FROM trip) s2 ORDER BY k LIMIT 3",
            "trip",
            &["t_tripkey", "t_fare"][..],
        ),
        (
            "SELECT f, k FROM (SELECT t_tripkey AS k, t_fare AS f, t_tip FROM trip) s",
            "SELECT t_fare AS f, t_tripkey AS k FROM trip",
            "trip",
            &["t_tripkey", "t_fare"][..],
        ),
        (
            "SELECT z.z_zonekey, s.bk FROM zone z LEFT JOIN (SELECT bk FROM (SELECT b_buildingkey AS bk, b_name FROM building) i) s ON s.bk = z.z_zonekey ORDER BY z.z_zonekey LIMIT 5",
            "SELECT z.z_zonekey, s.bk FROM zone z LEFT JOIN (SELECT b_buildingkey AS bk FROM building) s ON s.bk = z.z_zonekey ORDER BY z.z_zonekey LIMIT 5",
            "building",
            &["b_buildingkey"][..],
        ),
    ] {
        let nested_plan = compiled(nested, &catalog);
        assert_eq!(reads(&nested_plan, &catalog, input), [read], "{nested}");
        let flat_plan = compiled(flat, &catalog);
        assert_eq!(
            nested_plan.plan.plan_fingerprint(),
            flat_plan.plan.plan_fingerprint(),
            "{nested}"
        );
        let nested_plan_requirements = cugeo_geometry_plan::derive_input_requirements(
            &nested_plan.plan,
            &nested_plan.declarations,
            &catalog.semantics,
        ).unwrap();
        let flat_plan_requirements = cugeo_geometry_plan::derive_input_requirements(
            &flat_plan.plan,
            &flat_plan.declarations,
            &catalog.semantics,
        ).unwrap();
        assert_eq!(nested_plan_requirements, flat_plan_requirements);
    }
}

#[test]
fn positional_column_aliases_name_the_written_columns() {
    let catalog = spatialbench();
    let aliased = compiled(
        "SELECT b, t_fare FROM trip AS t(a, b) ORDER BY t_fare LIMIT 3",
        &catalog,
    );
    assert_eq!(reads(&aliased, &catalog, "trip"), [["t_custkey", "t_fare"]]);
    assert_eq!(result_names(&aliased.plan), ["b", "t_fare"]);
    let direct = compiled(
        "SELECT t_custkey AS b, t_fare FROM trip ORDER BY t_fare LIMIT 3",
        &catalog,
    );
    assert_eq!(
        aliased.plan.plan_fingerprint(),
        direct.plan.plan_fingerprint()
    );
    let only = compiled("SELECT b FROM trip AS t(a, b) LIMIT 3", &catalog);
    assert_eq!(reads(&only, &catalog, "trip"), [["t_custkey"]]);
}

#[test]
fn derived_aliases_preserve_source_identity_and_projected_reads() {
    let catalog = spatialbench();
    let aliased = compiled(
        "SELECT d.fare_alias, d.trip_alias FROM (SELECT t.t_tripkey AS trip_alias, \
         t.t_fare AS fare_alias, t.t_tip AS dropped FROM trip AS t) AS d \
         WHERE d.trip_alias > 7 ORDER BY d.trip_alias LIMIT 3",
        &catalog,
    );
    let direct = compiled(
        "SELECT t_fare AS fare_alias, t_tripkey AS trip_alias FROM trip \
         WHERE t_tripkey > 7 ORDER BY t_tripkey LIMIT 3",
        &catalog,
    );
    assert_eq!(reads(&aliased, &catalog, "trip"), [["t_tripkey", "t_fare"]]);
    assert_eq!(
        input_requirements(&aliased, &catalog),
        input_requirements(&direct, &catalog)
    );
    assert_eq!(result_names(&aliased.plan), ["fare_alias", "trip_alias"]);
}

#[test]
fn each_read_of_one_input_binds_only_the_columns_it_reads() {
    let catalog = spatialbench();
    let count = compiled("SELECT count(*) FROM trip", &catalog);
    assert_eq!(reads(&count, &catalog, "trip"), [Vec::<String>::new()]);
    let count_requirements = cugeo_geometry_plan::derive_input_requirements(
        &count.plan,
        &count.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert!(count_requirements[0].fields.is_empty());
    let joined = compiled(
        "SELECT a.t_fare, b.t_tip FROM trip a JOIN trip b ON a.t_tripkey = b.t_custkey",
        &catalog,
    );
    assert_eq!(
        reads(&joined, &catalog, "trip"),
        [["t_tripkey", "t_fare"], ["t_custkey", "t_tip"]]
    );
    let joined_requirements = cugeo_geometry_plan::derive_input_requirements(
        &joined.plan,
        &joined.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    let projected = joined_requirements
        .iter()
        .map(|projection| {
            let names = projection.fields.iter().map(|field| field.name.as_str());
            (projection.read, names.collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    let [(a, a_fields), (b, b_fields)] = &projected[..] else {
        panic!("one source projection per Read: {projected:?}");
    };
    assert_ne!(a, b);
    assert_eq!(
        (a_fields.as_slice(), b_fields.as_slice()),
        (
            ["t_tripkey", "t_fare"].as_slice(),
            ["t_custkey", "t_tip"].as_slice()
        )
    );
}

/// Two chains of `depth` CTEs, each CTE `nesting` derived tables deep, joined
/// on their key.
fn chains(depth: usize, nesting: usize) -> String {
    let mut ctes = Vec::new();
    for side in ["l", "r"] {
        ctes.push(format!("{side}0 AS (SELECT t_tripkey AS c FROM trip)"));
        for level in 1..=depth {
            let mut body = format!("SELECT c FROM {side}{}", level - 1);
            for q in 0..nesting {
                body = format!("SELECT c FROM ({body}) q{q}");
            }
            ctes.push(format!("{side}{level} AS ({body})"));
        }
    }
    format!(
        "WITH {} SELECT a.c AS x, b.c AS y FROM l{depth} a JOIN r{depth} b ON a.c = b.c LIMIT 3",
        ctes.join(", ")
    )
}

#[test]
fn derived_table_chains_merge_in_one_round() {
    let catalog = spatialbench();
    // More merges than the 128 rewrite rounds binding allows, within every
    // frontend budget.
    for (depth, nesting) in [(30, 2), (20, 4)] {
        let sql = chains(depth, nesting);
        let plan = compiled(&sql, &catalog).plan;
        // Each chain collapses into the one Project over its Read; the root
        // Project reads the join.
        assert_eq!(projects(&plan), 3, "depth {depth} nesting {nesting}");
        assert_eq!(
            plan.plan_fingerprint(),
            compiled(&chains(1, 0), &catalog).plan.plan_fingerprint()
        );
    }
}

fn shapes() -> SqlCatalog {
    let typmod = GeometryTypmod {
        family: Some(Family::Point),
        axes: Axes::XY,
        srid: 0,
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("id", ValueType::int64(false)),
                SqlColumnSchema::new("g", typmod.value_type(true)).with_geometry_typmod(typmod),
                SqlColumnSchema::new("f8", ValueType::float64(true)),
                SqlColumnSchema::new("g8", ValueType::float64(true)),
            ])
            .into_iter()
            .collect();
            let source_types = cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new(
                "public",
                "site",
                "local:site",
                "local:site:rows",
                columns,
                source_types,
            )
        }
        .with_active_geometry("g")])
        .unwrap();
    catalog
}

#[test]
fn unread_declared_active_geometry_is_absent_from_the_source_projection() {
    let catalog = shapes();
    let compiled = compiled("SELECT id FROM site", &catalog);
    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    let projection = &compiled_requirements[0];
    let declaration = &catalog.tables[0].declaration;
    assert_eq!(projection.input, declaration.name);
    assert_eq!(projection.row_domain, declaration.row_domain);
    assert_eq!(projection.fields, declaration.fields[..1]);
    assert_eq!(projection.active_geometry, None);
    assert_eq!(declaration.active_geometry, Some(FieldId(1)));
    let sorted = self::compiled("SELECT f8/g8 AS r FROM site ORDER BY id LIMIT 1", &catalog);
    let sorted_requirements = cugeo_geometry_plan::derive_input_requirements(
        &sorted.plan,
        &sorted.declarations,
        &catalog.semantics,
    )
    .unwrap();
    assert_eq!(
        sorted_requirements[0]
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["id", "f8", "g8"]
    );
    assert_eq!(sorted_requirements[0].active_geometry, None);
}

#[test]
fn selected_geometry_keeps_its_declared_per_value_property_carrier() {
    let mut geometry = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(detail) = &mut geometry.data else {
        unreachable!()
    };
    detail.properties[0].value = PropertyState::PerValue(FieldId(0));
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("interpretation", ValueType::int32(false)),
                SqlColumnSchema::new("geom", geometry),
                SqlColumnSchema::new("label", ValueType::text(true)),
                SqlColumnSchema::new("f8", ValueType::float64(true)),
                SqlColumnSchema::new("g8", ValueType::float64(true)),
            ])
            .into_iter()
            .collect();
            let source_types = cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new(
                "public",
                "observations",
                "local:observations",
                "local:observations:rows",
                columns,
                source_types,
            )
        }
        .with_active_geometry("geom")])
        .unwrap();

    let selected = compiled("SELECT interpretation, geom FROM observations", &catalog);
    let declaration = &catalog.tables[0].declaration;
    let selected_requirements = input_requirements(&selected, &catalog);
    let projection = &selected_requirements[0];
    assert_eq!(projection.input, declaration.name);
    assert_eq!(projection.row_domain, declaration.row_domain);
    assert_eq!(projection.fields, declaration.fields[..2]);
    assert_eq!(projection.active_geometry, declaration.active_geometry);
    assert!(projection.wkb_decodes.is_empty());
    assert!(projection.raw_wkb.is_empty());
    let result = &selected.plan.graph().result.fields;
    assert_eq!(result[0].value_type, declaration.fields[0].value_type);
    let DataType::Geometry(output) = &result[1].value_type.data else {
        panic!("geometry output required")
    };
    assert_eq!(output.properties[0].id, "spatial:crs");
    assert_eq!(
        output.properties[0].value,
        PropertyState::PerValue(result[0].id)
    );
    let mut expected_geometry = declaration.fields[1].value_type.clone();
    let DataType::Geometry(expected) = &mut expected_geometry.data else {
        unreachable!()
    };
    expected.properties[0].value = PropertyState::PerValue(result[0].id);
    assert_eq!(result[1].value_type, expected_geometry);

    let nested = compiled(
        "SELECT d.interpretation, d.geom FROM \
         (SELECT interpretation, geom, label AS unused FROM observations) AS d",
        &catalog,
    );
    assert_eq!(
        reads(&nested, &catalog, "local:observations"),
        [["interpretation", "geom"]]
    );
    assert_eq!(input_requirements(&nested, &catalog), selected_requirements);
    let nested_result = &nested.plan.graph().result.fields;
    let DataType::Geometry(detail) = &nested_result[1].value_type.data else {
        panic!("nested geometry output required")
    };
    assert_eq!(
        detail.properties[0].value,
        PropertyState::PerValue(nested_result[0].id)
    );

    let sorted = self::compiled(
        "SELECT interpretation, geom, f8/g8 AS r FROM observations ORDER BY label LIMIT 1",
        &catalog,
    );
    let sorted_requirements = cugeo_geometry_plan::derive_input_requirements(
        &sorted.plan,
        &sorted.declarations,
        &catalog.semantics,
    )
    .unwrap();
    assert_eq!(sorted_requirements[0].fields, declaration.fields);
    assert_eq!(&sorted.plan.graph().result.fields[..2], result.as_slice());

    for sql in [
        "SELECT geom FROM observations",
        "SELECT geom, f8/g8 AS r FROM observations ORDER BY label LIMIT 1",
    ] {
        let CompileOutcome::Invalid(diagnostic) = compile(sql, &catalog, &SqlLimits::default())
        else {
            panic!("missing property carrier must be refused")
        };
        assert_eq!(diagnostic.code, cugeo_geometry_sql::SqlCode::Binder);
        assert_eq!(
            diagnostic.binder.as_ref().map(|d| d.code),
            Some(DiagnosticCode::UnsupportedConstruct)
        );
    }
}

/// The active geometry of the result relation, by output name.
fn active_name(plan: &CanonicalPlan) -> Option<String> {
    let graph = plan.graph();
    let cugeo_geometry_plan::BoundRoot::Relation { relation } = &graph.root else {
        panic!("relation root");
    };
    let root = graph.relations.iter().find(|r| r.id == *relation).unwrap();
    root.active_geometry.map(|active| {
        root.fields
            .iter()
            .find(|field| field.field.id == active)
            .unwrap()
            .field
            .name
            .clone()
    })
}

#[test]
fn a_merge_that_would_move_the_active_geometry_is_declined() {
    let catalog = shapes();
    // The inner Project passes the active geometry as `x` (its first pass),
    // and the outer reads only `y`: the result has no active geometry. A
    // merged Project would pass it as `y`.
    let declined = compiled(
        "SELECT y FROM (SELECT g AS x, g AS y FROM site) s",
        &catalog,
    )
    .plan;
    assert_eq!(active_name(&declined), None);
    assert_eq!(projects(&declined), 2);
    // Reading `x` keeps it active either way, so that merge proceeds.
    let merged = compiled(
        "SELECT x FROM (SELECT g AS x, g AS y FROM site) s",
        &catalog,
    )
    .plan;
    assert_eq!(active_name(&merged).as_deref(), Some("x"));
    assert_eq!(projects(&merged), 1);
    let flat = compiled("SELECT g AS x FROM site", &catalog).plan;
    assert_eq!(merged.plan_fingerprint(), flat.plan_fingerprint());
}

fn demand_catalog() -> SqlCatalog {
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new("k", ValueType::int32(true)),
        SqlColumnSchema::new("a", ValueType::int32(true)),
        SqlColumnSchema::new("b", ValueType::int32(true)),
    ];
    let types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public", "qa", "local:qa", "qa:rows", columns, types,
        )])
        .unwrap();
    catalog
}

#[test]
fn source_guard_narrows_select_list_after_completed_frontiers() {
    let catalog = demand_catalog();
    let queries = [
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa ORDER BY id) AS d WHERE b <> 0 ORDER BY id",
        "SELECT k, q FROM (SELECT k, count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa GROUP BY k) AS d WHERE n <> 2 ORDER BY k",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn FROM qa) AS d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn, other FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn, row_number() OVER (PARTITION BY b ORDER BY id DESC) AS other FROM qa) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn FROM qa ORDER BY k) d WHERE b <> 0 ORDER BY id",
    ];
    let plans: Vec<_> = queries.iter().map(|sql| compiled(sql, &catalog)).collect();
    for plan in plans {
        let graph = plan.plan.graph();
        let division = graph
            .expressions
            .iter()
            .find(|expression| {
                matches!(
                    &expression.kind, cugeo_geometry_plan::BoundExprKind::Call { operation, .. }
                        if operation.id() == "core:divide"
                )
            })
            .expect("selected division must remain demanded");
        let cugeo_geometry_plan::EvaluationDomain::Rows { relation } = division.domain else {
            panic!("select-list evaluation must be row-local")
        };
        let producer = graph.relations.iter().find(|r| r.id == relation).unwrap();
        assert!(
            matches!(producer.kind, BoundRelationKind::Filter { .. }),
            "select-list division must see only guarded rows: {}",
            plan.plan.explain()
        );
        let wire = plan.plan.to_wire();
        let cugeo_geometry_plan::BindingOutcome::Bound { plan: restored, .. } =
            cugeo_geometry_plan::restore(
                &wire,
                &plan.declarations,
                &catalog.semantics,
                &cugeo_geometry_plan::CompilerLimits::default(),
            )
        else {
            panic!("same-head restore must rebind")
        };
        assert_eq!(restored.graph(), graph);
    }
}

#[test]
fn source_guard_keeps_completed_groups_and_demanded_error_domains() {
    let catalog = demand_catalog();
    for sql in [
        "SELECT k, q FROM (SELECT k, count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa WHERE id < 0 GROUP BY k) d WHERE n <> 2 ORDER BY k",
        "SELECT n, q FROM (SELECT count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa WHERE id < 0) d WHERE n <> 2",
    ] {
        let compiled = compiled(sql, &catalog);
        let graph = compiled.plan.graph();
        let completed = graph.relations.iter().find(|r| matches!(r.kind,
            BoundRelationKind::Window { .. } | BoundRelationKind::Aggregate { .. }
        )).unwrap();
        assert!(graph.relations.iter().any(|r| matches!(r.kind,
            BoundRelationKind::Filter { input, .. } if input == completed.id
        )), "guard must consume the completed producer");

    }
    for sql in [
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY k ORDER BY id) AS rn FROM qa ORDER BY k) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (ORDER BY id) AS rn FROM qa ORDER BY k) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn FROM qa ORDER BY k) d WHERE rn > 1 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY k ORDER BY id) AS rn FROM qa) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn FROM qa) d WHERE rn > 1 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (ORDER BY id) AS rn FROM qa ORDER BY id) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn, other FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b ORDER BY id) AS rn, row_number() OVER (PARTITION BY k ORDER BY id) AS other FROM qa) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn, other FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY k ORDER BY id) AS rn, row_number() OVER (PARTITION BY b ORDER BY id) AS other FROM qa) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, row_number() OVER (PARTITION BY b + 0 ORDER BY id) AS rn FROM qa) d WHERE b <> 0 ORDER BY id",
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa LIMIT 12) d WHERE b <> 0",
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa ORDER BY b, id LIMIT 12) d WHERE b <> 0",
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa) d WHERE q > 0",
    ] {
        let compiled = compiled(sql, &catalog);
        let graph = compiled.plan.graph();
        let division = graph.expressions.iter().find(|e| matches!(e.kind,
            cugeo_geometry_plan::BoundExprKind::Call { operation: cugeo_geometry_plan::catalog::Operation::Divide, .. }
        )).unwrap();
        let cugeo_geometry_plan::EvaluationDomain::Rows { relation } = division.domain else { panic!("row-local division") };
        assert!(!graph.relations.iter().any(|r| r.id == relation && matches!(r.kind, BoundRelationKind::Filter { .. })),
            "this guard must not cross its immediate evaluation frontier: {sql}");
    }
}

#[test]
fn source_guard_computed_sort_and_plain_distinct_are_placement_gaps() {
    let catalog = demand_catalog();
    for sql in [
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa ORDER BY q) d WHERE b <> 0",
        "SELECT id, q FROM (SELECT DISTINCT id, b, a / b AS q FROM qa) d WHERE b <> 0",
    ] {
        let compiled = compiled(sql, &catalog);
        let graph = compiled.plan.graph();
        let division = graph
            .expressions
            .iter()
            .find(|e| {
                matches!(
                    e.kind,
                    cugeo_geometry_plan::BoundExprKind::Call {
                        operation: cugeo_geometry_plan::catalog::Operation::Divide,
                        ..
                    }
                )
            })
            .unwrap();
        let cugeo_geometry_plan::EvaluationDomain::Rows { relation } = division.domain else {
            panic!("row-local division")
        };
        assert!(
            !graph
                .relations
                .iter()
                .any(|r| r.id == relation && matches!(r.kind, BoundRelationKind::Filter { .. })),
            "computed-key/plain-DISTINCT placement gap: {sql}"
        );
    }
}
