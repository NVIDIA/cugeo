// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_cases::native_stage_strategies;
use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    engine::geometry::{compile, GeometryRequest},
    file_query::{prepare_bound_query, BoundQuery, BoundQueryOptions},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions},
};
use cugeo_geometry_plan::{catalog::Operation, *};

struct Sources;
impl GroupedSourceCatalog for Sources {
    type Source = ();
    fn resolve(&self, _: &InputId) -> Option<()> {
        Some(())
    }
}

fn fixture(family: Family, names: [&str; 2], operation: Operation) -> BoundQuery {
    let declarations = SchemaSnapshot {
        inputs: names
            .iter()
            .enumerate()
            .map(|(i, name)| InputSchema {
                name: (*name).into(),
                fields: vec![Field {
                    id: FieldId(i as u32),
                    name: format!("shape{i}"),
                    value_type: ValueType::geometry([family], true),
                }],
                shape: Shape::Relation,
                row_domain: format!("domain{i}"),
                active_geometry: None,
                host: None,
            })
            .collect(),
        ..Default::default()
    };
    let semantics = SemanticEnvironment::default();
    let outcome = compile(
        &GeometryRequest::Paired {
            operation,
            left: "shape0".into(),
            right: "shape1".into(),
        },
        names[0],
        names[1],
        &Default::default(),
        &declarations,
        &semantics,
        &CompilerLimits::default(),
    )
    .unwrap();
    let BindingOutcome::Bound { plan, .. } = outcome else {
        panic!("{outcome:?}")
    };
    BoundQuery {
        plan,
        declarations,
        semantics,
        options: BoundQueryOptions::default(),
        parameters: vec![],
    }
}

const POSITIONAL: [(&str, &str); 4] = [
    ("WINDOW", "ORDINAL_RANKS"),
    ("WINDOW", "ORDINAL_RANKS"),
    ("EQUI_JOIN", "POSITIONAL_RANK_JOIN"),
    ("SORT", "PRESORTED"),
];

/// Plans `query` on both routes, which select the same generic stages, and
/// checks the strategies native admission chooses for the WINDOW, EQUI_JOIN
/// and SORT stages, as a sorted list.
fn check(mut query: BoundQuery, expected: &[(&str, &str)]) {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        query.options.select = SelectOptions::stage_route(fusion);
        let plan = prepare_bound_query(
            &query,
            &Sources,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap();
        cugeo_geometry_cases::assert_native_admits("typed positional geometry", &plan);
        cugeo_geometry_cases::result_stream_agreement(&plan).unwrap();
        let stages = &plan.selection().stage_plan().unwrap().stages;
        assert!(
            !stages.iter().any(|s| s.implementation.is_fused()),
            "{stages:#?}"
        );
        let strategies = native_stage_strategies(&plan.descriptor().descriptor()).unwrap();
        let mut chosen: Vec<_> = strategies
            .iter()
            .filter(|s| matches!(s.implementation.as_str(), "WINDOW" | "EQUI_JOIN" | "SORT"))
            .map(|s| (s.implementation.as_str(), s.strategy.as_str()))
            .collect();
        chosen.sort_unstable();
        let mut expected = expected.to_vec();
        expected.sort_unstable();
        assert_eq!(chosen, expected, "{fusion:?}: {strategies:#?}");
    }
}

#[test]
fn whole_occurrence_pairs_pair_ranks_by_position() {
    for family in [Family::Point, Family::Polygon, Family::MultiPolygon] {
        for names in [["rows", "scalar"], ["parcels", "surveys"]] {
            check(fixture(family, names, Operation::Intersects), &POSITIONAL);
        }
    }
}

#[test]
fn any_projected_value_pairs_ranks_by_position() {
    check(
        fixture(Family::Point, ["rows", "scalar"], Operation::Distance),
        &POSITIONAL,
    );
}

/// Each change and the stages it returns to DEFAULT.
#[test]
fn rank_order_and_join_changes_decline_by_operator() {
    let window_default = [
        ("WINDOW", "DEFAULT"),
        ("WINDOW", "ORDINAL_RANKS"),
        ("EQUI_JOIN", "DEFAULT"),
        ("SORT", "DEFAULT"),
    ];
    let sort_default = [
        ("WINDOW", "ORDINAL_RANKS"),
        ("WINDOW", "ORDINAL_RANKS"),
        ("EQUI_JOIN", "POSITIONAL_RANK_JOIN"),
        ("SORT", "DEFAULT"),
    ];
    let join_default = [
        ("WINDOW", "ORDINAL_RANKS"),
        ("WINDOW", "ORDINAL_RANKS"),
        ("EQUI_JOIN", "DEFAULT"),
        ("SORT", "DEFAULT"),
    ];
    for (change, expected) in [
        ("rank", &window_default),
        ("partition", &window_default),
        ("descending", &sort_default),
        ("limit", &POSITIONAL),
        ("residual", &join_default),
        ("extra_output", &POSITIONAL),
        ("shared_read", &POSITIONAL),
    ] {
        let mut query = fixture(Family::Point, ["a", "b"], Operation::Intersects);
        let mut intent = query.plan.to_wire().normalized;
        match change {
            "rank" => {
                for r in &mut intent.relations {
                    if let RelationKind::Window { functions, .. } = &mut r.kind {
                        functions[0].function = WindowFunction::Rank;
                        break;
                    }
                }
            }
            "partition" => {
                for r in &mut intent.relations {
                    if let RelationKind::Window { partition, .. } = &mut r.kind {
                        let id = ExprId(intent.expressions.len() as u32);
                        intent.expressions.push(Expression {
                            id,
                            kind: ExprKind::Literal {
                                value: Literal::Int64(1),
                                value_type: ValueType::int64(false),
                            },
                            presentation: Default::default(),
                        });
                        partition.push(id);
                        break;
                    }
                }
            }
            "descending" => {
                for r in &mut intent.relations {
                    if let RelationKind::Sort { keys, .. } = &mut r.kind {
                        keys[0].direction = SortDirection::Descending;
                    }
                }
            }
            "residual" => {
                let (left, condition) = intent
                    .relations
                    .iter()
                    .find_map(|r| match r.kind {
                        RelationKind::Join {
                            left, condition, ..
                        } => Some((left, condition)),
                        _ => None,
                    })
                    .unwrap();
                let field = intent
                    .relations
                    .iter()
                    .find_map(|r| match &r.kind {
                        RelationKind::Project { expressions, .. } if r.id == left => {
                            Some(expressions[0].output)
                        }
                        _ => None,
                    })
                    .unwrap();
                let id = ExprId(intent.expressions.len() as u32);
                intent.expressions.push(Expression {
                    id,
                    kind: ExprKind::Field {
                        reference: FieldRef::Id { field },
                    },
                    presentation: Default::default(),
                });
                let null = ExprId(id.0 + 1);
                intent.expressions.push(Expression {
                    id: null,
                    kind: ExprKind::Call {
                        operation: "core:is_null".into(),
                        arguments: vec![id],
                    },
                    presentation: Default::default(),
                });
                let and = ExprId(id.0 + 2);
                intent.expressions.push(Expression {
                    id: and,
                    kind: ExprKind::Call {
                        operation: "core:and".into(),
                        arguments: vec![condition, null],
                    },
                    presentation: Default::default(),
                });
                for r in &mut intent.relations {
                    if let RelationKind::Join { condition, .. } = &mut r.kind {
                        *condition = and;
                    }
                }
            }
            "extra_output" => {
                let Root::Relation { relation } = intent.root else {
                    unreachable!()
                };
                if let RelationKind::Project { expressions, .. } = &mut intent
                    .relations
                    .iter_mut()
                    .find(|r| r.id == relation)
                    .unwrap()
                    .kind
                {
                    let mut extra = expressions[0].clone();
                    extra.output = FieldId(777);
                    extra.name = "duplicate".into();
                    expressions.push(extra);
                }
            }
            "shared_read" => {
                let reads: Vec<_> = intent
                    .relations
                    .iter()
                    .filter(|r| matches!(r.kind, RelationKind::Read { .. }))
                    .map(|r| r.id)
                    .collect();
                let field = match &intent
                    .relations
                    .iter()
                    .find(|r| r.id == reads[0])
                    .unwrap()
                    .kind
                {
                    RelationKind::Read { fields, .. } => fields[0].output,
                    _ => unreachable!(),
                };
                let old_field = match &intent
                    .relations
                    .iter()
                    .find(|r| r.id == reads[1])
                    .unwrap()
                    .kind
                {
                    RelationKind::Read { fields, .. } => fields[0].output,
                    _ => unreachable!(),
                };
                intent.relations.retain(|r| r.id != reads[1]);
                for r in &mut intent.relations {
                    if let RelationKind::Window { input, .. } = &mut r.kind {
                        if *input == reads[1] {
                            *input = reads[0];
                        }
                    }
                }
                for e in &mut intent.expressions {
                    if let ExprKind::Field {
                        reference: FieldRef::Id { field: f },
                    } = &mut e.kind
                    {
                        if *f == old_field {
                            *f = field;
                        }
                    }
                }
            }
            _ => {
                let Root::Relation { relation: input } = intent.root else {
                    unreachable!()
                };
                let id = RelationId(intent.relations.len() as u32);
                intent.relations.push(Relation {
                    id,
                    kind: RelationKind::Limit { input, count: 1 },
                    literal_boundary: false,
                    presentation: Default::default(),
                });
                intent.root = Root::Relation { relation: id };
            }
        }
        let outcome = bind(
            &intent,
            &query.declarations,
            &query.semantics,
            &CompilerLimits::default(),
        );
        let BindingOutcome::Bound { plan, .. } = outcome else {
            panic!("{change}: {outcome:?}")
        };
        query.plan = plan;
        check(query, expected);
    }
}
