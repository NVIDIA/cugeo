// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]
use cugeo_geometry_plan::*;
use std::collections::BTreeMap;

pub fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}
pub fn expression(id: u32, kind: ExprKind) -> Expression {
    Expression {
        id: ExprId(id),
        kind,
        presentation: Presentation {
            source: Some(Source {
                adapter: "fixture".into(),
                location: Location::Other(format!("expression:{id}")),
            }),
            ..Default::default()
        },
    }
}
pub fn reference(id: u32, f: u32) -> Expression {
    expression(
        id,
        ExprKind::Field {
            reference: FieldRef::Id { field: FieldId(f) },
        },
    )
}
pub fn call(id: u32, op: &str, args: &[u32]) -> Expression {
    expression(
        id,
        ExprKind::Call {
            operation: op.into(),
            arguments: args.iter().map(|id| ExprId(*id)).collect(),
        },
    )
}
pub fn relation(id: u32, kind: RelationKind) -> Relation {
    Relation {
        literal_boundary: false,
        id: RelationId(id),
        kind,
        presentation: Presentation::default(),
    }
}
pub fn read(id: u32, input: &str, mapping: &[(u32, u32)]) -> Relation {
    relation(
        id,
        RelationKind::Read {
            input: input.into(),
            fields: mapping
                .iter()
                .map(|(source, output)| ReadField {
                    source: FieldId(*source),
                    output: FieldId(*output),
                })
                .collect(),
        },
    )
}
pub fn named(output: u32, name: &str, expr: u32) -> NamedExpr {
    NamedExpr {
        output: FieldId(output),
        name: name.into(),
        expression: ExprId(expr),
    }
}
pub fn count(output: u32, argument: Option<u32>) -> AggregateExpr {
    AggregateExpr {
        output: FieldId(output),
        name: format!("count_{output}"),
        aggregate: argument
            .map(|e| AggregateKind::CountValid {
                expression: ExprId(e),
            })
            .unwrap_or(AggregateKind::CountRows),
        distinct: false,
        filter: None,
        order: vec![],
    }
}
pub fn schema(shape: Shape) -> SchemaSnapshot {
    SchemaSnapshot {
        version: "fixture:1".into(),
        inputs: vec![
            InputSchema {
                name: "points".into(),
                fields: vec![field(0, "geom", ValueType::geometry([Family::Point], true))],
                shape,
                row_domain: "point-rows".into(),
                active_geometry: Some(FieldId(0)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![
                    field(
                        0,
                        "geom",
                        ValueType::geometry([Family::Polygon, Family::MultiPolygon], true),
                    ),
                    field(1, "id", ValueType::int64(true)),
                ],
                shape,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(0)),
                host: None,
            },
        ],
        ..Default::default()
    }
}
pub fn paired(policy: PairPolicy) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10)]),
            read(1, "zones", &[(0, 20), (1, 21)]),
        ],
        expressions: vec![
            reference(0, 10),
            reference(1, 20),
            call(2, "spatial:intersects", &[0, 1]),
        ],
        root: Root::Evaluate {
            left: Some(RelationId(0)),
            right: Some(RelationId(1)),
            expression: ExprId(2),
            policy,
            nulls: NullConversion::Preserve,
        },
    }
}
pub fn joined(join: JoinKind, aggregate: bool) -> NormalizedPlan {
    let mut p = paired(PairPolicy::Positional);
    p.relations.push(relation(
        2,
        RelationKind::Join {
            left: RelationId(0),
            right: RelationId(1),
            join,
            condition: ExprId(2),
        },
    ));
    p.root = Root::Relation {
        relation: RelationId(2),
    };
    if aggregate {
        p.expressions.push(reference(3, 21));
        p.relations.push(relation(
            3,
            RelationKind::Aggregate {
                input: RelationId(2),
                keys: vec![named(30, "id", 3)],
                aggregates: vec![count(31, None), count(32, Some(3))],
            },
        ));
        p.root = Root::Relation {
            relation: RelationId(3),
        };
    }
    p
}
pub fn bound(p: &NormalizedPlan, s: &SchemaSnapshot) -> CanonicalPlan {
    bound_env(p, s, &SemanticEnvironment::default())
}
pub fn bound_env(p: &NormalizedPlan, s: &SchemaSnapshot, e: &SemanticEnvironment) -> CanonicalPlan {
    match bind(p, s, e, &CompilerLimits::default()) {
        BindingOutcome::Bound { plan, .. } => plan,
        outcome => panic!("expected Bound: {outcome:#?}"),
    }
}
pub fn code(outcome: BindingOutcome) -> DiagnosticCode {
    match outcome {
        BindingOutcome::Invalid { diagnostics } => {
            assert!(diagnostics.len() <= 100);
            diagnostics[0].code
        }
        _ => panic!("expected Invalid: {outcome:#?}"),
    }
}
/// A deliberately small budget for the hostile-input tests; the production
/// defaults are orders of magnitude larger.
pub fn hostile_limits() -> CompilerLimits {
    CompilerLimits {
        wire_bytes: 16 * 1024 * 1024,
        nodes: 10_000,
        depth: 128,
        fields: 100_000,
        environment_entries: 4096,
        payload_bytes: 1024 * 1024,
        diagnostics: 100,
    }
}
pub fn reject(p: &NormalizedPlan, s: &SchemaSnapshot) -> DiagnosticCode {
    code(bind(
        p,
        s,
        &SemanticEnvironment::default(),
        &hostile_limits(),
    ))
}
pub fn geometry(s: &mut SchemaSnapshot, input: usize) -> &mut GeometryType {
    let DataType::Geometry(g) = &mut s.inputs[input].fields[0].value_type.data else {
        panic!()
    };
    g
}
pub fn property(s: &mut SchemaSnapshot, input: usize, id: &str, value: PropertyState) {
    geometry(s, input)
        .properties
        .iter_mut()
        .find(|p| p.id == id)
        .unwrap()
        .value = value;
}
pub fn host(operation: &str, cardinality: Cardinality) -> HostBoundary {
    HostBoundary {
        token: format!("host:{operation}"),
        operation: operation.into(),
        dependencies: vec!["before-host".into()],
        effects: Effects::Effectful,
        evaluation_scope: "host-statement-occurrence:1".into(),
        cardinality,
        parent_row_domains: vec!["parent-rows".into()],
        preservation: None,
        fresh_version_domain: format!("after-{operation}"),
    }
}
pub fn external(s: &mut SchemaSnapshot, name: &str) {
    s.pairing_relations.push(PairingRelation {
        name: name.into(),
        contract: "host-supplied:test-map".into(),
        contract_version: 1,
        left_row_domain: "point-rows".into(),
        right_row_domain: "zone-rows".into(),
        missing_rows: true,
        duplicates: "supplied original row occurrences".into(),
        order: "supplied map order".into(),
        restoration: format!("restore:{name}"),
        attributes: vec![],
    });
}

/// Deliberately test-only. Geometry values reference an independently frozen
/// predicate truth table; the interpreter validates relational composition,
/// NULLs, counts, occurrence multiplicity and explicit host pair maps. It is not
/// a geometry implementation and never participates in binding.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Geometry(String),
    Empty,
    Text(String),
}
pub type Row = BTreeMap<FieldId, Value>;
pub type PairMap = Vec<(Option<usize>, Option<usize>)>;
pub struct Evaluator {
    pub inputs: BTreeMap<String, Vec<Row>>,
    pub predicate: BTreeMap<(String, String), bool>,
    pub pairings: BTreeMap<String, PairMap>,
    pub parameters: BTreeMap<String, Value>,
}
impl Evaluator {
    pub fn new(
        points: Vec<Value>,
        zones: Vec<(Value, Value)>,
        predicate: &[((&str, &str), bool)],
    ) -> Self {
        Self {
            inputs: BTreeMap::from([
                (
                    "points".into(),
                    points
                        .into_iter()
                        .map(|v| BTreeMap::from([(FieldId(0), v)]))
                        .collect(),
                ),
                (
                    "zones".into(),
                    zones
                        .into_iter()
                        .map(|(g, id)| BTreeMap::from([(FieldId(0), g), (FieldId(1), id)]))
                        .collect(),
                ),
            ]),
            predicate: predicate
                .iter()
                .map(|((a, b), v)| ((a.to_string(), b.to_string()), *v))
                .collect(),
            pairings: BTreeMap::new(),
            parameters: BTreeMap::new(),
        }
    }
    fn scalar(&self, graph: &PlanGraph, id: OccurrenceId, row: &Row) -> Value {
        use cugeo_geometry_plan::catalog::Operation::*;
        use Value::*;
        match &graph.expressions[id.0 as usize].kind {
            BoundExprKind::Field { field } => row[field].clone(),
            BoundExprKind::Literal { value } => match value {
                Literal::Null => Null,
                Literal::Boolean(v) => Bool(*v),
                Literal::Int64(v) => Int(*v),
                Literal::Int32(v) => Int(i64::from(*v)),
                Literal::Text(v) => Text(v.clone()),
                Literal::Float64(_)
                | Literal::Decimal(_)
                | Literal::Timestamp(_)
                | Literal::Date(_)
                | Literal::Duration(_) => {
                    panic!("float64, decimal and temporal cases use live PostgreSQL reference")
                }
                Literal::GeometryWkt { .. } => {
                    panic!("WKT geometry cases use live PostgreSQL reference")
                }
            },
            BoundExprKind::Parameter { name } => self.parameters[name].clone(),
            BoundExprKind::Call {
                operation,
                arguments,
                ..
            } => {
                let v: Vec<_> = arguments
                    .iter()
                    .map(|id| self.scalar(graph, *id, row))
                    .collect();
                match operation {
                    ToInt64 => v[0].clone(),
                    Contains | Within | Covers | CoveredBy | DWithin | Distance | X | Y
                    | MakeLine | Length | Perimeter | Intersection | Area | ConvexHull
                    | LessThan | ToFloat64 | Add | Subtract | Divide | NullIf | CaseWhen
                    | GeomFromWkb | SubtractTimestamp | DateTrunc | LessEqual | InList
                    | MakePoint | MakeEnvelope | SetSrid | Transform | GeomFromText | Modulo
                    | ToNumeric | Multiply | ToDecimal | Centroid | Envelope | Boundary
                    | Buffer | NPoints | GeometryType | StGeometryType | XMin | YMin | XMax
                    | YMax | Touches | Equals | Floor | Extract | DatePart | ToTimestamp
                    | AddDays | SubtractDays | SubtractDate | Difference | Union
                    | SymDifference | Greatest | Least | ToText | UnaryUnion
                    | CollectionExtract | AsText | AsEwkt | Srid | AsBinary | AsEwkb
                    | MakeValid | Coalesce | ToGeography | TextConcat | Replace
                    | DistanceSphere => {
                        panic!("this interpreter does not evaluate this operation")
                    }
                    IsNull => Bool(v[0] == Null),
                    IsEmpty => match &v[0] {
                        Null => Null,
                        Empty => Bool(true),
                        Geometry(_) => Bool(false),
                        _ => panic!("invalid geometry value"),
                    },
                    And => {
                        if v.contains(&Bool(false)) {
                            Bool(false)
                        } else if v.contains(&Null) {
                            Null
                        } else {
                            Bool(true)
                        }
                    }
                    Or => {
                        if v.contains(&Bool(true)) {
                            Bool(true)
                        } else if v.contains(&Null) {
                            Null
                        } else {
                            Bool(false)
                        }
                    }
                    Not => match &v[0] {
                        Null => Null,
                        Bool(b) => Bool(!b),
                        _ => panic!(),
                    },
                    Equal => {
                        if v.contains(&Null) {
                            Null
                        } else {
                            Bool(v[0] == v[1])
                        }
                    }
                    NotDistinct => Bool(v[0] == v[1]),
                    Intersects => {
                        if v.contains(&Null) {
                            Null
                        } else if v.contains(&Empty) {
                            Bool(false)
                        } else if let (Geometry(a), Geometry(b)) = (&v[0], &v[1]) {
                            Bool(
                                *self
                                    .predicate
                                    .get(&(a.clone(), b.clone()))
                                    .or_else(|| self.predicate.get(&(b.clone(), a.clone())))
                                    .expect("frozen predicate entry"),
                            )
                        } else {
                            panic!("invalid geometry values")
                        }
                    }
                }
            }
        }
    }
    pub fn relations(&self, p: &CanonicalPlan) -> Vec<Row> {
        let BoundRoot::Relation { relation } = p.graph().root else {
            panic!()
        };
        self.rows(p.graph(), relation)
    }
    fn rows(&self, g: &PlanGraph, id: RelationId) -> Vec<Row> {
        let r = g.relations.iter().find(|r| r.id == id).unwrap();
        match &r.kind {
            BoundRelationKind::Unit => vec![Row::new()],
            BoundRelationKind::Read { input, .. } => self.inputs[input]
                .iter()
                .map(|row| {
                    r.fields
                        .iter()
                        .map(|f| {
                            let FieldLineage::Input { field, .. } = f.lineage else {
                                panic!()
                            };
                            (f.field.id, row[&field].clone())
                        })
                        .collect()
                })
                .collect(),
            BoundRelationKind::Project { input, expressions } => self
                .rows(g, *input)
                .iter()
                .map(|row| {
                    r.fields
                        .iter()
                        .zip(expressions)
                        .map(|(f, e)| (f.field.id, self.scalar(g, *e, row)))
                        .collect()
                })
                .collect(),
            BoundRelationKind::KnnJoin { .. } => {
                panic!("test reference executor does not implement relational KNN")
            }
            BoundRelationKind::Window { .. } => {
                panic!("test reference executor does not implement windows")
            }
            BoundRelationKind::Filter { input, condition } => self
                .rows(g, *input)
                .into_iter()
                .filter(|row| self.scalar(g, *condition, row) == Value::Bool(true))
                .collect(),
            BoundRelationKind::Join {
                left,
                right,
                join,
                condition,
            } => {
                let mut out = vec![];
                // A semi (anti) join keeps each left row once if some (no)
                // right row matches it, without the right fields.
                let filtering = matches!(join, JoinKind::Semi | JoinKind::Anti);
                for l in self.rows(g, *left) {
                    let mut matched = false;
                    for rr in self.rows(g, *right) {
                        let mut row = l.clone();
                        row.extend(rr);
                        if self.scalar(g, *condition, &row) == Value::Bool(true) {
                            matched = true;
                            if filtering {
                                break;
                            }
                            out.push(row);
                        }
                    }
                    if filtering {
                        if matched == (*join == JoinKind::Semi) {
                            out.push(l);
                        }
                    } else if !matched && *join == JoinKind::Left {
                        let mut row = l;
                        for f in &r.fields {
                            row.entry(f.field.id).or_insert(Value::Null);
                        }
                        out.push(row);
                    }
                }
                out
            }
            BoundRelationKind::Aggregate {
                input,
                keys,
                aggregates,
            } => {
                let mut groups = BTreeMap::<Vec<Value>, Vec<i64>>::new();
                if keys.is_empty() {
                    groups.insert(vec![], vec![0; aggregates.len()]);
                }
                for row in self.rows(g, *input) {
                    let key = keys.iter().map(|e| self.scalar(g, *e, &row)).collect();
                    let counts = groups
                        .entry(key)
                        .or_insert_with(|| vec![0; aggregates.len()]);
                    for (count, agg) in counts.iter_mut().zip(aggregates) {
                        assert_ne!(
                            agg.function,
                            BoundAggregateFunction::Average,
                            "average cases do not use the count-only test interpreter"
                        );
                        if agg
                            .argument
                            .map(|e| self.scalar(g, e, &row) != Value::Null)
                            .unwrap_or(true)
                        {
                            *count = count.checked_add(1).expect("signed int64 count overflow");
                        }
                    }
                }
                groups
                    .into_iter()
                    .map(|(mut keys, counts)| {
                        keys.extend(counts.into_iter().map(Value::Int));
                        r.fields
                            .iter()
                            .zip(keys)
                            .map(|(f, v)| (f.field.id, v))
                            .collect()
                    })
                    .collect()
            }
            BoundRelationKind::Sort { input, keys } => {
                let mut rows = self.rows(g, *input);
                rows.sort_by(|left, right| {
                    keys.iter()
                        .map(|key| {
                            let left = self.scalar(g, key.expression, left);
                            let right = self.scalar(g, key.expression, right);
                            let ordering = match (&left, &right) {
                                (Value::Null, Value::Null) => std::cmp::Ordering::Equal,
                                (Value::Null, _) => match key.nulls {
                                    NullPlacement::First => std::cmp::Ordering::Less,
                                    NullPlacement::Last => std::cmp::Ordering::Greater,
                                },
                                (_, Value::Null) => match key.nulls {
                                    NullPlacement::First => std::cmp::Ordering::Greater,
                                    NullPlacement::Last => std::cmp::Ordering::Less,
                                },
                                _ => left.cmp(&right),
                            };
                            if matches!(key.direction, SortDirection::Descending)
                                && left != Value::Null
                                && right != Value::Null
                            {
                                ordering.reverse()
                            } else {
                                ordering
                            }
                        })
                        .find(|ordering| !ordering.is_eq())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                rows
            }
            BoundRelationKind::Limit { input, count } => {
                let mut rows = self.rows(g, *input);
                rows.truncate(usize::try_from(*count).unwrap_or(usize::MAX));
                rows
            }
            BoundRelationKind::Scalarize { input } => {
                let mut rows = self.rows(g, *input);
                assert!(
                    rows.len() <= 1,
                    "scalar subquery returned more than one row"
                );
                rows.pop().map_or_else(
                    || {
                        vec![r
                            .fields
                            .iter()
                            .map(|field| (field.field.id, Value::Null))
                            .collect()]
                    },
                    |row| vec![row],
                )
            }
        }
    }
    pub fn values(&self, p: &CanonicalPlan) -> Vec<Value> {
        let g = p.graph();
        let BoundRoot::Evaluate {
            expression,
            domain,
            nulls,
        } = &g.root
        else {
            panic!()
        };
        let (left, right, policy) = match domain {
            EvaluationDomain::Scalar => (None, None, PairPolicy::ScalarScalar),
            EvaluationDomain::Pair {
                left,
                right,
                policy,
            } => (*left, *right, policy.clone()),
            _ => panic!(),
        };
        let l = left
            .map(|id| self.rows(g, id))
            .unwrap_or_else(|| vec![Row::new()]);
        let r = right
            .map(|id| self.rows(g, id))
            .unwrap_or_else(|| vec![Row::new()]);
        let pairs: Vec<_> = match policy {
            PairPolicy::ScalarScalar => {
                assert_eq!((l.len(), r.len()), (1, 1));
                vec![(Some(0), Some(0))]
            }
            PairPolicy::Positional => {
                assert_eq!(l.len(), r.len());
                (0..l.len()).map(|i| (Some(i), Some(i))).collect()
            }
            PairPolicy::ScalarBroadcast { scalar: Side::Left }
            | PairPolicy::SingletonBroadcast {
                singleton: Side::Left,
            } => {
                assert_eq!(l.len(), 1);
                (0..r.len()).map(|i| (Some(0), Some(i))).collect()
            }
            PairPolicy::ScalarBroadcast {
                scalar: Side::Right,
            }
            | PairPolicy::SingletonBroadcast {
                singleton: Side::Right,
            } => {
                assert_eq!(r.len(), 1);
                (0..l.len()).map(|i| (Some(i), Some(0))).collect()
            }
            PairPolicy::External { pairing } => self.pairings[&pairing].clone(),
            _ => panic!(),
        };
        pairs
            .into_iter()
            .map(|(li, ri)| {
                let mut row = Row::new();
                for (id, index, rows) in [(left, li, &l), (right, ri, &r)] {
                    if let Some(index) = index {
                        row.extend(rows[index].clone());
                    } else if let Some(id) = id {
                        for f in &g.relations.iter().find(|r| r.id == id).unwrap().fields {
                            row.insert(f.field.id, Value::Null);
                        }
                    }
                }
                let value = self.scalar(g, *expression, &row);
                if value == Value::Null && *nulls == NullConversion::False {
                    Value::Bool(false)
                } else {
                    value
                }
            })
            .collect()
    }
}
