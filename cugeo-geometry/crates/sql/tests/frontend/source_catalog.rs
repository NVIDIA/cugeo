// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{Axes, Family, FieldId, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, GeometryTypmod, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema, SqlSubject,
};

const Q8: &str = "SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count \
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
ST_GeomFromWKB(b.b_boundary), 0.0045) \
GROUP BY b.b_buildingkey, b.b_name \
ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC LIMIT 100";

const Q2: &str = r#"
-- Q2: Count trips starting within Coconino County (Arizona) zone
SELECT COUNT(*) AS trip_count_in_coconino_county
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1))
               "#;

const Q4: &str = r#"
SELECT
    z.z_zonekey,
    z.z_name,
    COUNT(*) AS trip_count
FROM
    zone z
    JOIN (
        SELECT t.t_pickuploc
        FROM trip t
        ORDER BY t.t_tip DESC, t.t_tripkey ASC
        LIMIT 1000
    ) top_trips
    ON ST_Within(
        ST_GeomFromWKB(top_trips.t_pickuploc),
        ST_GeomFromWKB(z.z_boundary)
    )
GROUP BY z.z_zonekey, z.z_name
ORDER BY trip_count DESC, z.z_zonekey ASC
"#;

fn geometry(name: &str, family: Family) -> SqlColumnSchema {
    let typmod = GeometryTypmod {
        family: Some(family),
        axes: Axes::XY,
        srid: 0,
    };
    SqlColumnSchema::new(name, typmod.value_type(true)).with_geometry_typmod(typmod)
}

fn wkb(name: &str) -> SqlColumnSchema {
    SqlColumnSchema::new(name, ValueType::binary(false))
}

fn relation(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new(
        "public",
        name,
        format!("local:{name}"),
        format!("local:{name}:rows"),
        columns,
        source_types,
    )
}

fn q8_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                [
                    SqlColumnSchema::new("trip_id", ValueType::int64(false)),
                    wkb("t_pickuploc"),
                    SqlColumnSchema::new("fare", ValueType::int64(true)),
                ],
            ),
            relation(
                "building",
                [
                    wkb("b_boundary"),
                    SqlColumnSchema::new("city", ValueType::text(true)),
                    SqlColumnSchema::new("b_buildingkey", ValueType::int64(false)),
                    SqlColumnSchema::new("b_name", ValueType::text(false)),
                    SqlColumnSchema::new("height", ValueType::int64(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn q2_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation("trip", [wkb("t_pickuploc")]),
            relation(
                "zone",
                [
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn q4_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_tip", ValueType::float64(true)),
                    wkb("t_pickuploc"),
                ],
            ),
            relation(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    wkb("z_boundary"),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> cugeo_geometry_sql::CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("SQL did not compile: {other:?}"),
    }
}

#[test]
fn discovered_relations_compile_unchanged_q8_and_project_only_bound_source_fields() {
    let compiled = compiled(Q8, &q8_catalog());
    let projections = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 2);

    assert_eq!(projections[0].input, "local:trip");
    assert_eq!(projections[0].row_domain, "local:trip:rows");
    assert_eq!(projections[0].active_geometry, None);
    assert_eq!(
        projections[0]
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>(),
        [(FieldId(1), "t_pickuploc")]
    );
    assert_eq!(
        projections[0].fields[0].value_type,
        ValueType::binary(false)
    );
    assert_eq!(projections[0].wkb_decodes.len(), 1);
    assert_eq!(projections[0].wkb_decodes[0].source_field, FieldId(1));
    assert!(matches!(
        projections[0].wkb_decodes[0].target_type.data,
        cugeo_geometry_plan::DataType::Geometry(_)
    ));

    assert_eq!(projections[1].input, "local:building");
    assert_eq!(projections[1].active_geometry, None);
    assert_eq!(
        projections[1]
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>(),
        [
            (FieldId(0), "b_boundary"),
            (FieldId(2), "b_buildingkey"),
            (FieldId(3), "b_name"),
        ]
    );
    assert_eq!(projections[1].fields[1].value_type, ValueType::int64(false));
    assert_eq!(projections[1].fields[2].value_type, ValueType::text(false));
    assert_eq!(projections[1].wkb_decodes.len(), 1);
    assert_eq!(projections[1].wkb_decodes[0].source_field, FieldId(0));
}

#[test]
fn exact_spatialbench_q2_compiles_to_canonical_scalarize() {
    let compiled = compiled(Q2, &q2_catalog());
    let scalar = compiled
        .plan
        .graph()
        .relations
        .iter()
        .find(|relation| {
            matches!(
                relation.kind,
                cugeo_geometry_plan::BoundRelationKind::Scalarize { .. }
            )
        })
        .expect("Q2 scalar subquery must be canonicalized");
    assert_eq!(scalar.fields.len(), 1);
    assert!(scalar.fields[0].field.value_type.nullable);
    assert!(matches!(
        scalar.fields[0].field.value_type.data,
        cugeo_geometry_plan::DataType::Geometry(_)
    ));
    assert!(compiled.plan.graph().relations.iter().any(|relation| {
        matches!(
            relation.kind,
            cugeo_geometry_plan::BoundRelationKind::Limit { count: 1, .. }
        )
    }));

    let projections = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 2);
    assert_eq!(projections[0].input, "local:trip");
    assert_eq!(projections[0].fields[0].name, "t_pickuploc");
    assert_eq!(projections[0].wkb_decodes.len(), 1);
    assert_eq!(projections[1].input, "local:zone");
    assert_eq!(
        projections[1]
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["z_name", "z_boundary"]
    );
    assert_eq!(projections[1].wkb_decodes.len(), 1);

    #[cfg(feature = "reference")]
    {
        let sql = cugeo_geometry_sql::reference::emit_compiled(&compiled, &q2_catalog(), 1 << 20)
            .expect("Q2 canonical scalar subquery must remain reference-emittable");
        assert!(sql.contains("SELECT (SELECT"));
        assert!(sql.contains("'Coconino County'"));
    }
}

#[test]
fn exact_spatialbench_q4_preserves_topk_lineage_and_wkb_decode_intent() {
    let compiled = compiled(Q4, &q4_catalog());
    let graph = compiled.plan.graph();

    let sorts = graph
        .relations
        .iter()
        .filter_map(|relation| match &relation.kind {
            cugeo_geometry_plan::BoundRelationKind::Sort { input, keys } => {
                Some((relation.id, *input, keys.as_slice()))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(sorts.len(), 2);
    let inner_limit = graph
        .relations
        .iter()
        .find_map(|relation| match relation.kind {
            cugeo_geometry_plan::BoundRelationKind::Limit { input, count: 1000 } => {
                Some((relation.id, input))
            }
            _ => None,
        })
        .expect("Q4 must retain its inner top-1000 relation");
    assert_eq!(inner_limit.1, sorts[0].0);
    assert_eq!(sorts[0].2.len(), 2);
    assert_eq!(
        graph
            .expressions
            .iter()
            .find(|expression| expression.id == sorts[0].2[0].expression)
            .unwrap()
            .value_type,
        ValueType::float64(true)
    );
    assert_eq!(
        sorts[0].2[0].direction,
        cugeo_geometry_plan::SortDirection::Descending
    );
    assert_eq!(
        sorts[0].2[0].nulls,
        cugeo_geometry_plan::NullPlacement::First
    );
    assert_eq!(
        sorts[0].2[1].direction,
        cugeo_geometry_plan::SortDirection::Ascending
    );
    assert_eq!(
        sorts[0].2[1].nulls,
        cugeo_geometry_plan::NullPlacement::Last
    );

    let top_trip_projection = graph
        .relations
        .iter()
        .find(|relation| {
            matches!(
                relation.kind,
                cugeo_geometry_plan::BoundRelationKind::Project { input, .. }
                    if input == inner_limit.0
            )
        })
        .expect("Q4 derived table must project only after applying TopK");
    assert_eq!(top_trip_projection.fields.len(), 1);
    assert_eq!(top_trip_projection.fields[0].field.name, "t_pickuploc");
    assert_eq!(
        sorts[1].0,
        match graph.root {
            cugeo_geometry_plan::BoundRoot::Relation { relation } => relation,
            _ => panic!("Q4 result must be relational"),
        }
    );
    assert_eq!(
        graph.result.order,
        "relation-defined lexicographic order; ties unspecified"
    );

    let projections = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 2);
    assert_eq!(
        projections[0]
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["t_tripkey", "t_tip", "t_pickuploc"]
    );
    assert_eq!(projections[0].wkb_decodes.len(), 1);
    assert_eq!(projections[0].wkb_decodes[0].source_field, FieldId(2));
    assert_eq!(
        projections[1]
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["z_zonekey", "z_name", "z_boundary"]
    );
    assert_eq!(projections[1].wkb_decodes.len(), 1);
    assert_eq!(projections[1].wkb_decodes[0].source_field, FieldId(2));
}

#[test]
fn derived_table_alias_is_a_real_scope_boundary() {
    let catalog = q4_catalog();
    compiled(
        "SELECT top_trips.t_pickuploc FROM (SELECT t.t_pickuploc FROM trip t ORDER BY t.t_tip DESC LIMIT 3) top_trips",
        &catalog,
    );
    let CompileOutcome::Invalid(hidden_source) = compile(
        "SELECT t.t_pickuploc FROM (SELECT t.t_pickuploc FROM trip t ORDER BY t.t_tip DESC LIMIT 3) top_trips",
        &catalog,
        &SqlLimits::default(),
    ) else {
        panic!("a derived table must not leak its input qualifier")
    };
    assert_eq!(hidden_source.code, SqlCode::InvalidName);

    compiled(
        "SELECT x.t_pickuploc FROM trip t JOIN LATERAL (SELECT t.t_pickuploc) x ON true",
        &catalog,
    );
}

#[test]
fn scalar_subquery_is_general_and_rejects_non_scalar_or_correlated_shapes() {
    let catalog = q2_catalog();
    compiled(
        "SELECT (SELECT z.z_boundary FROM zone z LIMIT 1) FROM trip t",
        &catalog,
    );
    assert!(matches!(
        compile(
            "SELECT (SELECT z.z_name, z.z_boundary FROM zone z LIMIT 1) FROM trip t",
            &catalog,
            &SqlLimits::default()
        ),
        CompileOutcome::Invalid(_)
    ));
    let CompileOutcome::Invalid(correlated) = compile(
        "SELECT (SELECT z.z_boundary FROM zone z WHERE z.z_name = t.t_pickuploc LIMIT 1) FROM trip t",
        &catalog,
        &SqlLimits::default(),
    ) else {
        panic!("outer references must not enter an uncorrelated subquery scope")
    };
    // A name that resolves in the enclosing query is valid SQL whose
    // correlation is not admitted, not an unknown name.
    assert_eq!(correlated.code, SqlCode::Unsupported);
    assert!(
        correlated
            .detail
            .contains("correlated scalar subqueries are not admitted"),
        "{correlated:#?}"
    );
}

#[test]
fn identical_scalar_subquery_text_keeps_distinct_sql_occurrences() {
    let compiled = compiled(
        "SELECT (SELECT z.z_boundary FROM zone z LIMIT 1), \
         (SELECT z.z_boundary FROM zone z LIMIT 1) FROM trip t",
        &q2_catalog(),
    );
    assert_eq!(
        compiled
            .plan
            .graph()
            .relations
            .iter()
            .filter(|relation| {
                matches!(
                    relation.kind,
                    cugeo_geometry_plan::BoundRelationKind::Scalarize { .. }
                )
            })
            .count(),
        2
    );
}

#[test]
fn projections_are_lineage_based_and_retain_zero_column_reads() {
    let catalog = q8_catalog();
    let counted = compiled("SELECT count(*) FROM trip", &catalog);
    let counted_requirements = cugeo_geometry_plan::derive_input_requirements(
        &counted.plan,
        &counted.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(counted_requirements.len(), 1);
    assert_eq!(counted_requirements[0].input, "local:trip");
    assert!(counted_requirements[0].fields.is_empty());
    assert_eq!(counted_requirements[0].active_geometry, None);
    assert!(counted_requirements[0].wkb_decodes.is_empty());

    let self_joined = compiled(
        "SELECT a.trip_id FROM trip a JOIN trip b ON a.trip_id = b.trip_id",
        &catalog,
    );
    // One projection per Read of the self join, each with its own Read.
    let projections = cugeo_geometry_plan::derive_input_requirements(
        &self_joined.plan,
        &self_joined.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 2);
    assert_ne!(projections[0].read, projections[1].read);
    for projection in projections {
        assert_eq!(projection.input, "local:trip");
        assert_eq!(
            projection
                .fields
                .iter()
                .map(|field| (field.id, field.name.as_str()))
                .collect::<Vec<_>>(),
            [(FieldId(0), "trip_id")]
        );
    }

    let decoded_self_join = compiled(
        "SELECT ST_GeomFromWKB(a.t_pickuploc) FROM trip a JOIN trip b \
         ON ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), \
         ST_GeomFromWKB(b.t_pickuploc), 0.0045)",
        &catalog,
    );
    let decoded_self_join_requirements = cugeo_geometry_plan::derive_input_requirements(
        &decoded_self_join.plan,
        &decoded_self_join.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(decoded_self_join_requirements.len(), 2);
    for projection in decoded_self_join_requirements {
        assert_eq!(projection.fields.len(), 1);
        assert_eq!(projection.fields[0].id, FieldId(1));
        assert_eq!(projection.wkb_decodes.len(), 1);
        assert_eq!(projection.wkb_decodes[0].source_field, FieldId(1));
    }
}

#[cfg(feature = "reference")]
#[test]
fn postgis_reference_retains_binary_wkb_decode() {
    let catalog = q8_catalog();
    let compiled = compiled(Q8, &catalog);
    let sql = cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20).unwrap();
    assert!(sql.contains("\"public\".\"st_geomfromwkb\""));
}

#[test]
fn semantic_geoparquet_geometry_remains_direct_geometry_without_wkb_decode() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation("trip_geo", [geometry("geom", Family::Point)]).with_active_geometry("geom"),
            relation("building_geo", [geometry("geom", Family::Polygon)])
                .with_active_geometry("geom"),
        ])
        .unwrap();
    let direct = compiled(
        "SELECT count(*) FROM trip_geo t JOIN building_geo b ON ST_DWithin(t.geom, b.geom, 0.0045)",
        &catalog,
    );
    let direct_requirements = cugeo_geometry_plan::derive_input_requirements(
        &direct.plan,
        &direct.declarations,
        &catalog.semantics,
    )
    .unwrap();
    assert!(direct_requirements
        .iter()
        .all(|projection| projection.wkb_decodes.is_empty()));

    let wrapped = compiled(
        "SELECT count(*) FROM trip_geo t JOIN building_geo b ON ST_DWithin(ST_GeomFromWKB(t.geom), b.geom, 0.0045)",
        &catalog,
    );
    let wrapped_requirements = cugeo_geometry_plan::derive_input_requirements(
        &wrapped.plan,
        &wrapped.declarations,
        &catalog.semantics,
    )
    .unwrap();
    assert!(wrapped_requirements
        .iter()
        .all(|p| p.wkb_decodes.is_empty()));
    assert!(wrapped.plan.semantically_equivalent(&direct.plan));
}

#[test]
fn source_registration_is_atomic_and_rejects_ambiguous_or_unknown_inputs() {
    let mut catalog = SqlCatalog::default();
    let error = catalog
        .register_relations([
            relation(
                "first",
                [SqlColumnSchema::new("id", ValueType::int64(false))],
            ),
            {
                let columns: Vec<_> = ([SqlColumnSchema::new("id", ValueType::int64(false))])
                    .into_iter()
                    .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "second",
                    "local:first",
                    "local:second:rows",
                    columns,
                    source_types,
                )
            },
        ])
        .unwrap_err();
    assert_eq!(error.code, SqlCode::Namespace);
    assert!(error.detail.contains("canonical input identity"));
    assert!(catalog.tables.is_empty());

    let missing_active = relation(
        "broken",
        [SqlColumnSchema::new("id", ValueType::int64(false))],
    )
    .with_active_geometry("geom");
    let error = catalog.register_relations([missing_active]).unwrap_err();
    assert_eq!(error.code, SqlCode::Namespace);
    assert!(error
        .detail
        .contains("active geometry column does not exist"));
    assert!(catalog.tables.is_empty());

    match compile(
        "SELECT id FROM unknown_relation",
        &catalog,
        &SqlLimits::default(),
    ) {
        CompileOutcome::NeedsBindings(diagnostic) => {
            assert_eq!(diagnostic.code, SqlCode::MissingDeclaration);
            assert_eq!(
                diagnostic.subject,
                SqlSubject::Text("unknown_relation".into())
            );
        }
        other => panic!("missing relation did not request a binding: {other:?}"),
    }
}

fn declaration_catalog() -> SqlCatalog {
    use cugeo_geometry_plan::TimeUnit::{Microsecond, Millisecond};
    use cugeo_geometry_sql::SqlTypeKey;
    let declarations = [
        ("b", ValueType::boolean(true), "bool"),
        ("i4", ValueType::int32(false), "int4"),
        ("i8", ValueType::int64(true), "int8"),
        ("f", ValueType::float64(true), "float8"),
        ("t", ValueType::text(true), "text"),
        ("v", ValueType::text(true), "varchar"),
        ("bytes", ValueType::binary(true), "bytea"),
        ("fixed", ValueType::decimal(15, 5, true), "numeric"),
        ("n", ValueType::numeric(true), "numeric"),
        ("ms", ValueType::timestamp(Millisecond, true), "timestamp"),
        ("us", ValueType::timestamp(Microsecond, true), "timestamp"),
        ("d", ValueType::date(true), "date"),
        ("ims", ValueType::duration(Millisecond, true), "interval"),
        ("ius", ValueType::duration(Microsecond, true), "interval"),
    ];
    let mut columns: Vec<_> = declarations
        .iter()
        .map(|(name, ty, _)| SqlColumnSchema::new(*name, ty.clone()))
        .collect();
    let mut source_types: std::collections::BTreeMap<_, _> = declarations
        .iter()
        .map(|(name, _, base)| ((*name).into(), SqlTypeKey::new("pg_catalog", *base)))
        .collect();
    columns.push(geometry("geom", Family::Point));
    source_types.insert("geom".into(), SqlTypeKey::new("spatial_ext", "geometry"));
    columns.push(SqlColumnSchema::new(
        "opaque",
        ValueType {
            data: cugeo_geometry_plan::DataType::Opaque {
                namespace: "input".into(),
                name: "nested".into(),
                version: 1,
            },
            nullable: true,
        },
    ));
    let mut catalog = SqlCatalog::default();
    catalog
        .types
        .iter_mut()
        .find(|t| t.meaning == cugeo_geometry_sql::SqlTypeMeaning::Geometry)
        .unwrap()
        .schema = "spatial_ext".into();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "declared",
            "declared-input",
            "declared-rows",
            columns,
            source_types,
        )
        .with_active_geometry("geom")])
        .unwrap();
    catalog.parameters.insert(1, ValueType::text(true));
    catalog.parameters.insert(2, ValueType::text(true));
    catalog
        .parameter_types
        .insert(1, SqlTypeKey::new("pg_catalog", "text"));
    catalog
        .parameter_types
        .insert(2, SqlTypeKey::new("pg_catalog", "varchar"));
    catalog
}

fn declaration_refusal(catalog: &SqlCatalog) -> SqlCode {
    match compile("SELECT 1", catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) => diagnostic.code,
        other => panic!("invalid declaration was admitted: {other:?}"),
    }
}

fn column_name_catalog(names: &[&str]) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog.tables.push(cugeo_geometry_sql::SqlTable {
        schema: "public".into(),
        name: "unused".into(),
        declaration: cugeo_geometry_plan::InputSchema {
            name: "unused-input".into(),
            fields: names
                .iter()
                .enumerate()
                .map(|(index, name)| cugeo_geometry_plan::Field {
                    id: FieldId(index as u32),
                    name: (*name).into(),
                    value_type: ValueType::text(true),
                })
                .collect(),
            shape: cugeo_geometry_plan::Shape::Relation,
            row_domain: "unused-rows".into(),
            active_geometry: None,
            host: None,
        },
        source_types: (0..names.len())
            .map(|index| {
                (
                    FieldId(index as u32),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                )
            })
            .collect(),
        plain_relation: true,
        geometry_typmods: Default::default(),
    });
    catalog
}

fn column_name_diagnostic(
    catalog: &SqlCatalog,
    limits: &SqlLimits,
) -> cugeo_geometry_sql::SqlDiagnostic {
    match compile("SELECT 1", catalog, limits) {
        CompileOutcome::Invalid(diagnostic) => diagnostic,
        other => panic!("invalid unused declaration was admitted: {other:?}"),
    }
}

fn check_column_name_permutations(cases: &[&[&str]]) {
    for original in cases {
        for reverse in [false, true] {
            for rotation in 0..original.len().max(1) {
                let mut names = original.to_vec();
                if !names.is_empty() {
                    names.rotate_left(rotation);
                }
                if reverse {
                    names.reverse();
                }
                let unique = names
                    .iter()
                    .enumerate()
                    .all(|(index, name)| names[..index].iter().all(|prior| prior != name));
                let catalog = column_name_catalog(&names);
                let before = serde_json::to_vec(&catalog).unwrap();
                match compile("SELECT 1", &catalog, &SqlLimits::default()) {
                    CompileOutcome::Compiled(value) if unique => {
                        assert!(value.metadata_is_current(&catalog));
                        assert_eq!(value.declarations.inputs[0], catalog.tables[0].declaration);
                    }
                    CompileOutcome::Invalid(diagnostic) if !unique => {
                        assert_eq!(diagnostic.code, SqlCode::Namespace);
                        assert_eq!(diagnostic.subject, SqlSubject::Text("catalog".into()));
                        assert_eq!(diagnostic.offset, None);
                        assert_eq!(diagnostic.binder, None);
                    }
                    other => panic!("name uniqueness {unique} for {names:?}: {other:?}"),
                }
                assert_eq!(serde_json::to_vec(&catalog).unwrap(), before);
            }
        }
    }
}

#[test]
fn column_name_uniqueness_accepts_unused_distinct_names() {
    let boundary = "x".repeat(63);
    check_column_name_permutations(&[
        &[],
        &["single"],
        &["z", "a", "m"],
        &["Case", "case"],
        &[
            "Case", "case", "雪", "é", "e\u{301}", "a.b", "a b", "a\"b", "a\\b",
        ],
        &[boundary.as_str(), "x"],
    ]);
}

#[test]
fn column_name_uniqueness_rejects_unused_duplicates() {
    check_column_name_permutations(&[
        &["a", "a"],
        &["a", "b", "a"],
        &["b", "a", "b", "a"],
        &["雪", "x", "雪"],
        &["a.b", "a\"b", "a.b"],
    ]);
}

#[test]
fn column_name_registration_rejection_preserves_the_full_catalog() {
    let mut catalog = column_name_catalog(&["existing"]);
    catalog.tables[0].name = "existing".into();
    let before = serde_json::to_vec(&catalog).unwrap();
    for names in [["a", "b", "a"], ["b", "a", "b"]] {
        let expected = column_name_diagnostic(&column_name_catalog(&names), &SqlLimits::default());
        let error = catalog
            .register_relations([
                relation(
                    "valid",
                    [SqlColumnSchema::new("id", ValueType::int64(false))],
                ),
                relation(
                    "duplicate",
                    names.map(|name| SqlColumnSchema::new(name, ValueType::text(true))),
                ),
            ])
            .unwrap_err();
        assert_eq!(error, expected);
        assert_eq!(serde_json::to_vec(&catalog).unwrap(), before);
    }
    catalog
        .register_relations([relation(
            "valid",
            [SqlColumnSchema::new("id", ValueType::int64(false))],
        )])
        .unwrap();
    compiled("SELECT 1", &catalog);
}

#[test]
fn column_name_diagnostics_preserve_validation_precedence() {
    let limits = SqlLimits::default();
    let duplicate = column_name_catalog(&["a", "b", "a"]);
    let unique = column_name_catalog(&["a", "b", "c"]);
    let expected = column_name_diagnostic(&duplicate, &limits);

    let mut bounded = limits.clone();
    bounded.compiler.wire_bytes = serde_json::to_vec(&duplicate).unwrap().len() - 1;
    let limit_error = column_name_diagnostic(&unique, &bounded);
    assert_eq!(limit_error.code, SqlCode::LimitExceeded);
    assert_eq!(column_name_diagnostic(&duplicate, &bounded), limit_error);

    let mut conflict = duplicate.clone();
    conflict.tables[0].source_types.insert(
        FieldId(0),
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"),
    );
    let mut single_conflict = conflict.clone();
    single_conflict.tables[0].declaration.fields[2].name = "c".into();
    let source_error = column_name_diagnostic(&single_conflict, &limits);
    assert_eq!(source_error.code, SqlCode::Namespace);
    assert_ne!(source_error, expected);
    assert_eq!(column_name_diagnostic(&conflict, &limits), source_error);

    let mut later = duplicate.clone();
    let mut invalid_table = unique.tables[0].clone();
    invalid_table.name = "later".into();
    invalid_table.declaration.name = "later-input".into();
    invalid_table.declaration.fields[0].name.clear();
    later.tables.push(invalid_table);
    assert_eq!(column_name_diagnostic(&later, &limits), expected);
    later.tables[0] = unique.tables[0].clone();
    assert_ne!(column_name_diagnostic(&later, &limits), expected);

    let mut parameter = duplicate;
    parameter.parameters.insert(0, ValueType::text(true));
    parameter
        .parameter_types
        .insert(0, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"));
    assert_eq!(column_name_diagnostic(&parameter, &limits), expected);
    parameter.tables[0] = unique.tables[0].clone();
    assert_ne!(column_name_diagnostic(&parameter, &limits), expected);
}

#[test]
fn paired_source_identity_survives_relations_and_canonical_identity_casts() {
    let catalog = declaration_catalog();
    let opaque = compiled("SELECT opaque FROM declared", &catalog);
    assert_eq!(opaque.result_columns()[0].sql_type, None);
    for sql in [
        "SELECT v FROM declared",
        "SELECT d.v FROM (SELECT v FROM declared) d JOIN (SELECT 1 AS id) r ON true",
        "SELECT DISTINCT v FROM declared",
        "SELECT v FROM declared GROUP BY v",
    ] {
        let value = compiled(sql, &catalog);
        assert_eq!(
            value.result_columns()[0].sql_type,
            Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "varchar")),
            "{sql}"
        );
        assert_eq!(value.result_columns()[0].typmod, -1, "{sql}");
    }
    let text = compiled("SELECT v::text AS v FROM declared", &catalog);
    let varchar = compiled("SELECT v::varchar AS v FROM declared", &catalog);
    assert!(text.plan.semantically_equivalent(&varchar.plan));
    assert_ne!(text.result_columns(), varchar.result_columns());
    let grouped = compiled(
        "SELECT v::text AS a,v::varchar AS b FROM declared GROUP BY v",
        &catalog,
    );
    assert_eq!(
        grouped.result_columns(),
        &[
            text.result_columns()[0].clone(),
            varchar.result_columns()[0].clone()
        ]
    );
    let geometry = compiled("SELECT geom FROM declared", &catalog);
    assert_eq!(
        geometry.result_columns()[0].sql_type,
        Some(cugeo_geometry_sql::SqlTypeKey::new(
            "spatial_ext",
            "geometry"
        ))
    );
}

#[test]
fn qualified_identity_coverage_uses_field_ids_and_exact_namespace_keys() {
    use cugeo_geometry_sql::SqlTypeKey;
    for opaque_is_text in [false, true] {
        let mut catalog = declaration_catalog();
        let table = &mut catalog.tables[0];
        let remap = |id: FieldId| FieldId(10 + 2 * id.0);
        for field in &mut table.declaration.fields {
            field.id = remap(field.id);
            if opaque_is_text && field.name == "opaque" {
                field.value_type = ValueType::text(true);
                table
                    .source_types
                    .insert(FieldId(15), SqlTypeKey::new("pg_catalog", "text"));
            }
        }
        table.source_types = std::mem::take(&mut table.source_types)
            .into_iter()
            .map(|(id, key)| (remap(id), key))
            .collect();
        table.geometry_typmods = std::mem::take(&mut table.geometry_typmods)
            .into_iter()
            .map(|(id, modifier)| (remap(id), modifier))
            .collect();
        table.declaration.active_geometry = table.declaration.active_geometry.map(remap);
        table.declaration.fields.reverse();
        assert!(matches!(
            compile("SELECT 1", &catalog, &SqlLimits::default()),
            CompileOutcome::Compiled(_)
        ));
        for orphan in [FieldId(0), FieldId(11), FieldId(99)] {
            assert!(!catalog.tables[0]
                .declaration
                .fields
                .iter()
                .any(|f| f.id == orphan));
            for remove_identity in [false, true] {
                let mut invalid = catalog.clone();
                invalid.tables[0]
                    .source_types
                    .insert(orphan, SqlTypeKey::new("pg_catalog", "text"));
                if remove_identity {
                    invalid.tables[0].source_types.remove(&FieldId(10));
                }
                assert_eq!(declaration_refusal(&invalid), SqlCode::Namespace);
            }
        }
        let mut duplicate = catalog.clone();
        duplicate.types.push(duplicate.types[0].clone());
        assert_eq!(declaration_refusal(&duplicate), SqlCode::Namespace);
        let mut duplicate = catalog.clone();
        let mut field = duplicate.tables[0]
            .declaration
            .fields
            .iter()
            .find(|f| f.id == FieldId(12))
            .unwrap()
            .clone();
        field.name.push_str("_conflict");
        field.value_type = ValueType::text(true);
        duplicate.tables[0].declaration.fields.insert(0, field);
        assert_eq!(declaration_refusal(&duplicate), SqlCode::Namespace);
    }
}

#[test]
fn qualified_base_declarations_roundtrip_without_changing_canonical_types() {
    use cugeo_geometry_sql::SqlTypeKey;
    let catalog = declaration_catalog();
    let saved = serde_json::to_vec(&catalog).unwrap();
    let restored: SqlCatalog = serde_json::from_slice(&saved).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), saved);
    let table = &restored.tables[0];
    assert_eq!(
        table.source_types[&FieldId(4)],
        SqlTypeKey::new("pg_catalog", "text")
    );
    assert_eq!(
        table.source_types[&FieldId(5)],
        SqlTypeKey::new("pg_catalog", "varchar")
    );
    assert_eq!(
        table.declaration.fields[4].value_type,
        table.declaration.fields[5].value_type
    );
    assert!(!table.source_types.contains_key(&FieldId(15)));
    for (id, base) in [
        (0, "bool"),
        (1, "int4"),
        (2, "int8"),
        (3, "float8"),
        (6, "bytea"),
        (7, "numeric"),
        (8, "numeric"),
        (9, "timestamp"),
        (10, "timestamp"),
        (11, "date"),
        (12, "interval"),
        (13, "interval"),
    ] {
        assert_eq!(
            table.source_types[&FieldId(id)],
            SqlTypeKey::new("pg_catalog", base)
        );
    }
    assert_eq!(
        table.source_types[&FieldId(14)],
        SqlTypeKey::new("spatial_ext", "geometry")
    );
    assert_eq!(
        table.geometry_typmods[&FieldId(14)].family,
        Some(Family::Point)
    );
    assert_eq!(
        restored.parameter_types[&1],
        SqlTypeKey::new("pg_catalog", "text")
    );
    assert_eq!(
        restored.parameter_types[&2],
        SqlTypeKey::new("pg_catalog", "varchar")
    );
    for sql in [
        "SELECT t,v,bytes,fixed,ms,us,d,ims,ius FROM declared",
        "SELECT $1,$2",
    ] {
        compiled(sql, &restored);
    }
    assert!(
        matches!(compile("SELECT bytes::bytea FROM declared", &restored, &SqlLimits::default()),
        CompileOutcome::Invalid(d) if d.code == SqlCode::UnadmittedType)
    );
    let opaque = compile(
        "SELECT opaque=opaque FROM declared",
        &restored,
        &SqlLimits::default(),
    );
    assert!(
        matches!(&opaque, CompileOutcome::Invalid(d) if d.code == SqlCode::Unsupported),
        "{opaque:?}"
    );
    assert!(
        matches!(compile("SELECT opaque<opaque FROM declared", &restored, &SqlLimits::default()),
        CompileOutcome::Invalid(d) if d.code == SqlCode::UnadmittedType)
    );
}

#[test]
fn required_declaration_maps_and_exact_coverage_fail_closed() {
    use cugeo_geometry_sql::SqlTypeKey;
    let original = declaration_catalog();
    let serialized_relation = relation(
        "serialized",
        [SqlColumnSchema::new("id", ValueType::int64(false))],
    );
    let mut missing_relation = serde_json::to_value(serialized_relation).unwrap();
    missing_relation
        .as_object_mut()
        .unwrap()
        .remove("source_types");
    assert!(serde_json::from_value::<SqlRelationSchema>(missing_relation).is_err());
    let json = serde_json::to_value(&original).unwrap();
    for path in ["parameter_types", "source_types"] {
        let mut missing = json.clone();
        if path == "parameter_types" {
            missing.as_object_mut().unwrap().remove(path);
        } else {
            missing["tables"][0].as_object_mut().unwrap().remove(path);
        }
        assert!(
            serde_json::from_value::<SqlCatalog>(missing).is_err(),
            "{path}"
        );
    }
    for mutation in 0..12 {
        let mut catalog = original.clone();
        let table = &mut catalog.tables[0];
        match mutation {
            0 => {
                table.source_types.remove(&FieldId(4));
            }
            1 => {
                table
                    .source_types
                    .insert(FieldId(99), SqlTypeKey::new("pg_catalog", "text"));
            }
            2 => {
                table
                    .source_types
                    .insert(FieldId(15), SqlTypeKey::new("pg_catalog", "text"));
            }
            3 => {
                table
                    .source_types
                    .insert(FieldId(4), SqlTypeKey::new("elsewhere", "text"));
            }
            4 => {
                table
                    .source_types
                    .insert(FieldId(4), SqlTypeKey::new("pg_catalog", "int8"));
            }
            5 => {
                table
                    .source_types
                    .insert(FieldId(4), SqlTypeKey::new("pg_catalog", "bpchar"));
            }
            6 => {
                catalog.parameter_types.remove(&1);
            }
            7 => {
                catalog
                    .parameter_types
                    .insert(3, SqlTypeKey::new("pg_catalog", "text"));
            }
            8 => {
                catalog
                    .parameter_types
                    .insert(1, SqlTypeKey::new("pg_catalog", "int8"));
            }
            9 => {
                catalog.parameters.insert(0, ValueType::text(true));
                catalog
                    .parameter_types
                    .insert(0, SqlTypeKey::new("pg_catalog", "text"));
            }
            10 => {
                catalog.parameters.insert(65536, ValueType::text(true));
                catalog
                    .parameter_types
                    .insert(65536, SqlTypeKey::new("pg_catalog", "text"));
            }
            _ => {
                catalog
                    .types
                    .iter_mut()
                    .find(|t| t.name == "varchar")
                    .unwrap()
                    .meaning = cugeo_geometry_sql::SqlTypeMeaning::Unsupported;
            }
        }
        assert_eq!(
            declaration_refusal(&catalog),
            SqlCode::Namespace,
            "mutation {mutation}"
        );
    }
    let mut catalog = original.clone();
    let before = serde_json::to_vec(&catalog).unwrap();
    for extra in [false, true] {
        let mut invalid = relation(
            "additional",
            [SqlColumnSchema::new("id", ValueType::int64(false))],
        );
        if extra {
            invalid
                .source_types
                .insert("nonexistent".into(), SqlTypeKey::new("pg_catalog", "int8"));
        } else {
            invalid.source_types.clear();
        }
        assert_eq!(
            catalog
                .register_relations([
                    relation(
                        "valid",
                        [SqlColumnSchema::new("id", ValueType::int64(false))]
                    ),
                    invalid,
                ])
                .unwrap_err()
                .code,
            SqlCode::Namespace
        );
        assert_eq!(serde_json::to_vec(&catalog).unwrap(), before);
    }
    compiled("SELECT t,v FROM declared", &catalog);
    catalog.parameters.clear();
    catalog.parameter_types.clear();
    catalog.parameters.insert(65535, ValueType::int64(true));
    catalog
        .parameter_types
        .insert(65535, SqlTypeKey::new("pg_catalog", "int8"));
    compiled("SELECT $65535", &catalog);
}

#[cfg(feature = "reference")]
#[test]
fn reference_preserves_source_and_positional_parameter_boundaries() {
    let catalog = declaration_catalog();
    let source = compiled("SELECT t,v FROM declared", &catalog);
    let sql = cugeo_geometry_sql::reference::emit_compiled(&source, &catalog, 100_000).unwrap();
    assert!(
        sql.contains("\"t\" AS") && sql.contains("\"v\" AS"),
        "{sql}"
    );
    assert!(
        !sql.rsplit_once(" SELECT ")
            .unwrap()
            .0
            .contains("::pg_catalog.text")
            && !sql
                .rsplit_once(" SELECT ")
                .unwrap()
                .0
                .contains("::pg_catalog.varchar"),
        "{sql}"
    );
    let parameters = compiled("SELECT $1,$2", &catalog);
    let sql = cugeo_geometry_sql::reference::emit_compiled(&parameters, &catalog, 100_000).unwrap();
    assert!(sql.contains("$1") && sql.contains("$2"), "{sql}");
    assert!(
        !sql.rsplit_once(" SELECT ")
            .unwrap()
            .0
            .contains("::pg_catalog.text")
            && !sql
                .rsplit_once(" SELECT ")
                .unwrap()
                .0
                .contains("::pg_catalog.varchar"),
        "{sql}"
    );
    for value in [&source, &parameters] {
        assert_eq!(
            value
                .result_columns()
                .iter()
                .map(|column| column.sql_type.clone())
                .collect::<Vec<_>>(),
            [
                Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text")),
                Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "varchar"))
            ]
        );
        assert_eq!(value.result_typmods().collect::<Vec<_>>(), [-1, -1]);
    }
    let undeclared = SqlCatalog::default();
    let mut changed = catalog.clone();
    changed.tables[0].source_types.insert(
        FieldId(5),
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
    );
    assert_eq!(changed.tables[0].declaration, catalog.tables[0].declaration);
    assert_eq!(
        cugeo_geometry_sql::reference::emit_compiled(&source, &changed, 100_000)
            .unwrap_err()
            .code,
        SqlCode::Unsupported
    );
    compiled("SELECT $1::text,$1", &undeclared);
    assert!(undeclared.parameters.is_empty() && undeclared.parameter_types.is_empty());
    assert!(
        matches!(compile("SELECT $1,$1::text", &undeclared, &SqlLimits::default()),
        CompileOutcome::NeedsBindings(d) if d.code == SqlCode::MissingDeclaration)
    );
}

#[test]
fn metadata_seal_covers_unreferenced_qualified_declarations() {
    let original = declaration_catalog();
    let saved = compiled("SELECT 1", &original);
    assert!(saved.metadata_is_current(&original));
    for source in [true, false] {
        let mut changed = original.clone();
        if source {
            changed.tables[0].source_types.insert(
                FieldId(5),
                cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            );
        } else {
            changed
                .parameter_types
                .insert(2, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"));
        }
        assert!(!saved.metadata_is_current(&changed));
        assert!(compiled("SELECT 1", &changed).metadata_is_current(&changed));
        assert!(saved.metadata_is_current(&original));
    }
}

#[test]
fn catalog_wire_limit_and_invalid_declaration_precedence() {
    let catalog = declaration_catalog();
    let bytes = serde_json::to_vec(&catalog).unwrap().len();
    let mut limits = SqlLimits::default();
    limits.compiler.wire_bytes = bytes;
    assert!(matches!(
        compile("SELECT 1", &catalog, &limits),
        CompileOutcome::Compiled(_)
    ));
    limits.compiler.wire_bytes = bytes - 1;
    assert!(
        matches!(compile("SELECT 1", &catalog, &limits), CompileOutcome::Invalid(d) if d.code == SqlCode::LimitExceeded)
    );
    let mut invalid = catalog;
    invalid.tables[0].source_types.remove(&FieldId(5));
    limits.compiler.wire_bytes = serde_json::to_vec(&invalid).unwrap().len() - 1;
    assert!(
        matches!(compile("SELECT FROM", &invalid, &limits), CompileOutcome::Invalid(d) if d.code == SqlCode::LimitExceeded)
    );
    limits.compiler.wire_bytes += 1;
    assert!(
        matches!(compile("SELECT FROM", &invalid, &limits), CompileOutcome::Invalid(d) if d.code == SqlCode::Namespace)
    );
}

#[test]
fn wkb_source_nullability_is_independent_of_join_null_extension() {
    for nullable in [false, true] {
        let mut catalog = SqlCatalog::default();
        catalog
            .register_relations([relation(
                "items",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("geom", ValueType::binary(nullable)),
                ],
            )])
            .unwrap();
        for (from, operand, extended) in [
            ("items a", "a", false),
            ("items a JOIN items b ON a.id = b.id", "b", false),
            ("items a LEFT JOIN items b ON a.id = b.id", "b", true),
            ("items a RIGHT JOIN items b ON a.id = b.id", "a", true),
        ] {
            let query = format!("SELECT ST_GeomFromWKB({operand}.geom) AS g FROM {from}");
            let plan = compiled(&query, &catalog);
            let projections = cugeo_geometry_plan::derive_input_requirements(
                &plan.plan,
                &plan.declarations,
                &cugeo_geometry_plan::SemanticEnvironment::default(),
            )
            .unwrap();
            let source = projections
                .iter()
                .find(|source| !source.wkb_decodes.is_empty())
                .expect("the operand's Read decodes geom");
            let field = source
                .fields
                .iter()
                .find(|field| field.id == FieldId(1))
                .unwrap();
            assert_eq!(field.value_type, ValueType::binary(nullable));
            assert_eq!(source.wkb_decodes[0].source_field, FieldId(1));
            assert_eq!(source.wkb_decodes[0].target_type.nullable, nullable);
            assert_eq!(
                plan.plan.graph().result.fields[0].value_type.nullable,
                nullable || extended
            );
        }
    }
}

fn exact_ordering_cases(cases: &[(&str, Option<SqlCode>)]) {
    exact_ordering_catalog(&declaration_catalog(), cases);
}

fn exact_ordering_catalog(catalog: &SqlCatalog, cases: &[(&str, Option<SqlCode>)]) {
    let failures: Vec<_> = cases
        .iter()
        .filter_map(|(sql, expected)| {
            let actual = match compile(sql, catalog, &SqlLimits::default()) {
                CompileOutcome::Compiled(_) => None,
                CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => Some(d.code),
            };
            (actual != *expected).then_some((sql, expected, actual))
        })
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn exact_ordering_source_and_parameter_casts() {
    use SqlCode::{AmbiguousName, InvalidName};
    exact_ordering_cases(&[
        (
            "SELECT DISTINCT t FROM declared ORDER BY declared.t::text",
            None,
        ),
        (
            "SELECT DISTINCT v FROM declared ORDER BY declared.v::varchar",
            None,
        ),
        (
            "SELECT DISTINCT t FROM declared ORDER BY declared.t::varchar",
            Some(InvalidName),
        ),
        (
            "SELECT DISTINCT v FROM declared ORDER BY declared.v::text",
            Some(InvalidName),
        ),
        ("SELECT t AS x,t::text AS x FROM declared ORDER BY x", None),
        (
            "SELECT v AS x,v::varchar AS x FROM declared ORDER BY x",
            None,
        ),
        (
            "SELECT t AS x,t::varchar AS x FROM declared ORDER BY x",
            Some(AmbiguousName),
        ),
        (
            "SELECT DISTINCT v AS x,v::text AS x FROM declared ORDER BY x LIMIT 2",
            Some(AmbiguousName),
        ),
        (
            "SELECT t AS x,t::varchar AS x FROM declared GROUP BY x",
            Some(AmbiguousName),
        ),
        ("SELECT DISTINCT $1 ORDER BY $1::text", None),
        ("SELECT DISTINCT $2 ORDER BY $2::varchar", None),
        ("SELECT DISTINCT $1 ORDER BY $1::varchar", Some(InvalidName)),
        ("SELECT DISTINCT $2 ORDER BY $2::text", Some(InvalidName)),
        (
            "SELECT $1 AS x,$1::varchar AS x ORDER BY x",
            Some(AmbiguousName),
        ),
        (
            "SELECT $2 AS x,$2::text AS x ORDER BY x",
            Some(AmbiguousName),
        ),
    ]);
}

#[test]
fn exact_ordering_nested_casts_and_modifiers() {
    use SqlCode::{AmbiguousName, InvalidName};
    exact_ordering_cases(&[
        ("SELECT DISTINCT t FROM declared ORDER BY (declared.t::text)::text", None),
        ("SELECT DISTINCT v FROM declared ORDER BY (declared.v::varchar)::varchar", None),
        ("SELECT DISTINCT t FROM declared ORDER BY (declared.t::varchar)::text", Some(InvalidName)),
        ("SELECT DISTINCT v FROM declared ORDER BY (declared.v::text)::varchar", Some(InvalidName)),
        ("SELECT t AS x,(t::varchar)::text AS x FROM declared ORDER BY x", Some(AmbiguousName)),
        ("SELECT DISTINCT t::varchar FROM declared ORDER BY (declared.t::varchar)::varchar", None),
        ("SELECT DISTINCT 'z'::varchar(5) ORDER BY ('z'::varchar(5))::varchar", Some(InvalidName)),
        ("SELECT DISTINCT 'z'::varchar(5) ORDER BY ('z'::varchar(5))::varchar(5)", None),
        ("SELECT x AS y,x::varchar(5) AS y FROM (SELECT 'z'::varchar(5) AS x) d ORDER BY y", None),
        ("SELECT DISTINCT '2020-01-01'::timestamp(3) ORDER BY ('2020-01-01'::timestamp(3))::timestamp", Some(InvalidName)),
        ("SELECT DISTINCT '2020-01-01'::timestamp(3) ORDER BY ('2020-01-01'::timestamp(3))::timestamp(3)", None),
        ("SELECT DISTINCT sum(i8) FROM declared ORDER BY sum(declared.i8)::numeric", None),
        ("SELECT DISTINCT ms FROM declared ORDER BY declared.ms::timestamp", None),
    ]);
}

#[test]
fn exact_ordering_derived_cte_and_null_extended_fields() {
    use SqlCode::{AmbiguousName, InvalidName};
    exact_ordering_cases(&[
        ("SELECT DISTINCT x FROM (SELECT t::varchar AS x FROM declared) d ORDER BY d.x::varchar", None),
        ("SELECT DISTINCT x FROM (SELECT t::varchar AS x FROM declared) d ORDER BY d.x::text", Some(InvalidName)),
        ("WITH c AS (SELECT t::varchar AS x FROM declared) SELECT DISTINCT x FROM c ORDER BY c.x::varchar", None),
        ("WITH c AS (SELECT t::varchar AS x FROM declared) SELECT DISTINCT x FROM c ORDER BY c.x::text", Some(InvalidName)),
        ("WITH c AS (SELECT t::varchar AS x FROM declared) SELECT DISTINCT a.x,b.x FROM c a,c b ORDER BY b.x::varchar", None),
        ("WITH c AS (SELECT t::varchar AS x FROM declared) SELECT a.x AS z,b.x AS z FROM c a,c b ORDER BY z", Some(AmbiguousName)),
        ("SELECT DISTINCT q FROM (SELECT t::varchar FROM declared) d(q) ORDER BY d.q::varchar", None),
        ("SELECT DISTINCT d.v FROM declared a LEFT JOIN declared d ON a.i4=d.i4 ORDER BY d.v::varchar", None),
        ("SELECT DISTINCT a.v FROM declared a RIGHT JOIN declared d ON a.i4=d.i4 ORDER BY a.v::text", Some(InvalidName)),
        ("SELECT DISTINCT x FROM (SELECT 'z' AS x) d ORDER BY d.x::text", None),
        ("SELECT DISTINCT x FROM (SELECT 'z'::varchar(5) AS x) d ORDER BY d.x::varchar", Some(InvalidName)),
    ]);
}

#[test]
fn exact_ordering_construct_result_types() {
    use SqlCode::InvalidName;
    for (expression, base) in [
        ("min(v)", "text"),
        ("max(v)", "text"),
        ("NULLIF(v,t)", "text"),
        ("COALESCE(v,t)", "varchar"),
        ("COALESCE(t,v)", "text"),
        ("CASE WHEN b THEN t ELSE v END", "varchar"),
        ("CASE WHEN b THEN v ELSE t END", "text"),
        ("CASE WHEN b THEN v END", "varchar"),
        ("lag(v) OVER ()", "varchar"),
        ("first_value(v) OVER ()", "varchar"),
        ("last_value(v) OVER ()", "varchar"),
        ("lag(v,1,t) OVER ()", "varchar"),
        ("lead(t,1,v) OVER ()", "text"),
        ("min(v) OVER ()", "text"),
    ] {
        let same = format!("SELECT DISTINCT x FROM (SELECT {expression} AS x FROM declared) d ORDER BY d.x::{base}");
        let other = if base == "text" { "varchar" } else { "text" };
        let different = format!("SELECT DISTINCT x FROM (SELECT {expression} AS x FROM declared) d ORDER BY d.x::{other}");
        exact_ordering_cases(&[(&same, None), (&different, Some(InvalidName))]);
    }
}

#[test]
fn exact_ordering_inferred_parameter_types() {
    use SqlCode::{InvalidName, MissingDeclaration};
    exact_ordering_cases(&[
        ("SELECT DISTINCT $3::varchar ORDER BY $3", None),
        ("SELECT DISTINCT $3::varchar ORDER BY $3::varchar", None),
        ("SELECT DISTINCT $3::varchar ORDER BY $3::text", Some(InvalidName)),
        ("SELECT $3,$3::text", Some(MissingDeclaration)),
        ("SELECT DISTINCT COALESCE('x',$3) AS x,$3 ORDER BY $3::text", None),
        ("SELECT DISTINCT v=$3 AS x,$3 FROM declared ORDER BY $3::text", None),
        ("SELECT DISTINCT NULLIF(v,$3) AS x,$3 FROM declared ORDER BY $3::text", None),
        ("SELECT DISTINCT COALESCE(v,$3) AS x,$3 FROM declared ORDER BY $3::varchar", None),
        ("SELECT DISTINCT CASE WHEN b THEN $3 ELSE v END AS x,$3 FROM declared ORDER BY $3::varchar", None),
        ("SELECT DISTINCT lag(v,1,$3) OVER () AS x,$3 FROM declared ORDER BY $3::varchar", None),
    ]);
}

#[test]
fn reserved_nullif_resolved_comparison_operand_identity() {
    use SqlCode::{AmbiguousName, InvalidName};
    exact_ordering_cases(&[
        ("SELECT DISTINCT NULLIF(1,1.0) ORDER BY NULLIF(1,1.0)::int4", Some(InvalidName)),
        ("SELECT DISTINCT NULLIF(1,1.0) ORDER BY NULLIF(1,1.0)::int4::int8", Some(InvalidName)),
        ("SELECT DISTINCT NULLIF(1,1.0) ORDER BY NULLIF(missing,1.0)::int4", Some(InvalidName)),
        ("SELECT NULLIF(1,1.0) AS x,NULLIF(1,1.0)::int4 AS x ORDER BY x", Some(AmbiguousName)),
        ("SELECT DISTINCT NULLIF(1,2.0) ORDER BY NULLIF(1,2.0)::numeric", None),
        ("SELECT NULLIF('z','y') AS x,NULLIF('z','y')::text AS x ORDER BY x", None),
        ("SELECT DISTINCT NULLIF(NULL,NULL) ORDER BY NULLIF(NULL,NULL)::text", None),
        ("SELECT DISTINCT x FROM (SELECT NULLIF(i4,n) AS x FROM declared) d ORDER BY d.x::int4", Some(InvalidName)),
        ("WITH d AS (SELECT NULLIF(i4,n) AS x FROM declared) SELECT x,x::numeric AS x FROM d ORDER BY x", None),
        ("SELECT DISTINCT NULLIF(i4,i8) FROM declared ORDER BY NULLIF(i4,i8)::int4", None),
        ("SELECT DISTINCT NULLIF(d,us) FROM declared ORDER BY NULLIF(d,us)::date", None),
        ("SELECT DISTINCT NULLIF($3,1.0) ORDER BY NULLIF($3,1.0)::int4", Some(InvalidName)),
        ("SELECT NULLIF(1,1.0) AS x,NULLIF(1,1.0)::int4 AS x GROUP BY x", Some(AmbiguousName)),
        ("SELECT DISTINCT NULLIF(1::numeric(5),2) ORDER BY NULLIF(1::numeric(5),2)::numeric(5,0)", None),
    ]);
    let plan = compiled("SELECT NULLIF(1,2.0)", &SqlCatalog::default());
    assert!(matches!(
        plan.plan.graph().result.fields[0].value_type.data,
        cugeo_geometry_plan::DataType::Decimal { .. } | cugeo_geometry_plan::DataType::Numeric
    ));
}

#[test]
fn reserved_effective_cast_modifiers_share_identity() {
    use SqlCode::{AmbiguousName, InvalidName};
    exact_ordering_cases(&[
        ("SELECT DISTINCT 1::numeric(5) ORDER BY 1::numeric(5,0)", None),
        ("SELECT 1::numeric(5) AS x,1::numeric(5,0) AS x ORDER BY x", None),
        ("SELECT 1::numeric(5) AS x,1::numeric(5,0) AS x GROUP BY x", None),
        ("SELECT first_value(1::numeric(5)) OVER () AS x,first_value(1::numeric(5,0)) OVER () AS x ORDER BY x", None),
        ("SELECT DISTINCT NULL::numeric(5) ORDER BY NULL::numeric(5,0)", None),
        ("SELECT DISTINCT 1::numeric(5) ORDER BY 1::numeric(6,0)", Some(InvalidName)),
        ("SELECT 1::numeric(5) AS x,1::numeric(6) AS x ORDER BY x", Some(AmbiguousName)),
        ("SELECT DISTINCT x FROM (SELECT '2020-01-01'::timestamp(7) AS x) d ORDER BY d.x::timestamp(6)", None),
        ("SELECT '2020-01-01'::timestamp(7) AS x,'2020-01-01'::timestamp(6) AS x ORDER BY x", None),
        ("SELECT NULL::interval(7) AS x,NULL::interval(6) AS x ORDER BY x", None),
        ("SELECT x,x::interval(6) AS x FROM (SELECT NULL::interval(7) AS x) d ORDER BY x", None),
        ("SELECT DISTINCT '2020-01-01'::timestamp(3) ORDER BY '2020-01-01'::timestamp(6)", Some(InvalidName)),
    ]);
}

#[test]
fn reserved_computed_geometry_preserves_qualified_identity() {
    let catalog = SqlCatalog::default();
    exact_ordering_catalog(&catalog, &[
        ("SELECT ST_MakePoint(1,2) AS x,ST_MakePoint(1,2)::geometry AS x ORDER BY x", None),
        ("WITH d AS (SELECT ST_MakePoint(1,2) AS x) SELECT x,x::geometry AS x FROM d ORDER BY x", None),
        ("SELECT x,x::geometry AS x FROM (SELECT ST_MakePoint(1,2) AS x) d ORDER BY x", None),
        ("SELECT ST_Collect(ST_MakePoint(1,2)) AS x,ST_Collect(ST_MakePoint(1,2))::geometry AS x ORDER BY x", None),
        ("SELECT ST_MakePoint(1,2) AS x,ST_MakePoint(1,3) AS x ORDER BY x", Some(SqlCode::AmbiguousName)),
    ]);
    exact_ordering_cases(&[
        ("SELECT ST_MakePoint(1,2) AS x,ST_MakePoint(1,2)::spatial_ext.geometry AS x ORDER BY x", None),
        ("SELECT x,x::spatial_ext.geometry AS x FROM (SELECT ST_MakePoint(1,2) AS x) d ORDER BY x", None),
    ]);
}

#[test]
fn reserved_identity_keeps_existing_capability_boundaries() {
    exact_ordering_catalog(
        &SqlCatalog::default(),
        &[
            (
                "SELECT DISTINCT ST_MakePoint(1,2) ORDER BY 1",
                Some(SqlCode::Unsupported),
            ),
            (
                "SELECT DISTINCT ST_MakePoint(1,2) ORDER BY ST_MakePoint(1,2)::geometry",
                Some(SqlCode::Unsupported),
            ),
            (
                "SELECT ST_MakePoint(1,2) AS x,ST_MakePoint(1,2)::geometry AS x GROUP BY 1",
                Some(SqlCode::Unsupported),
            ),
            (
                "SELECT DISTINCT NULL::interval(7) ORDER BY 1",
                Some(SqlCode::Unsupported),
            ),
            ("SELECT NULLIF(1,2.0)::int4", Some(SqlCode::Unsupported)),
        ],
    );
}

#[test]
fn reserved_numeric_literal_type_facts() {
    exact_ordering_catalog(
        &SqlCatalog::default(),
        &[
            ("SELECT DISTINCT 1.5 ORDER BY 1.5::numeric", None),
            ("SELECT 1.5 AS x,1.5::numeric AS x ORDER BY x", None),
            ("SELECT DISTINCT -1.5 ORDER BY (-1.5)::numeric", None),
            (
                "SELECT 1 AS x,2.5 AS x ORDER BY x",
                Some(SqlCode::AmbiguousName),
            ),
        ],
    );
}
