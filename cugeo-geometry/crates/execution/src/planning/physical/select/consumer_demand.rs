// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consumer demand: what each generic stage's one consumer needs of its
//! output, as demand terms ([`DemandTerm`]), derived by one propagation table
//! over operator kinds
//! ([design record](../../../../../../docs/implementation/consumer-demand-adr.md)).
//!
//! Walking from a producer stage toward the root along its one consumer:
//!
//! | Operator between | REDUCE | BOUND | VALUE |
//! | --- | --- | --- | --- |
//! | PROJECT | passes | passes | passes |
//! | FILTER | stops | stops | passes |
//! | AGGREGATE `A` | consumer `A` | passes when the producer carries REDUCE(`A`) | stops |
//! | any other | stops | stops | stops |
//!
//! Propagation also stops at a stage output with more than one consumer, at
//! a materialized output and at a fused stage. REDUCE and BOUND start at the
//! stage's relational operation; VALUE starts at each call, KNN join,
//! AGGREGATE or WINDOW the stage owns, and names each later call that
//! re-reads its operands (in order, or exchanged where the catalog states the
//! call's geometry operands symmetric) or reads its output field. No step
//! reads a predicate, a value or a name. A propagation that stops before a
//! consumer of its kind further along the consumer chain, or that reaches a
//! stage output several stages read, is recorded as a [`DemandStop`]. The
//! forced-generic route derives terms as the default route does.

use super::analysis::Analysis;
use super::types::{DemandKind, DemandStop, DemandTerm, SelectedStage, StageImplementation};
use crate::planning::physical::ir::PhysicalOperation;
use cugeo_geometry_plan::{
    BoundExprKind, BoundRelationKind, FieldLineage, OccurrenceId, RelationId,
};
use std::collections::BTreeMap;

/// How a stage takes part in propagation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operator {
    Project,
    Filter,
    Aggregate,
    TopK,
    /// Any other generic operator.
    Other,
}

fn operator(implementation: StageImplementation) -> Operator {
    use StageImplementation as I;
    match implementation {
        I::Project => Operator::Project,
        I::Filter => Operator::Filter,
        I::Aggregate => Operator::Aggregate,
        I::TopK => Operator::TopK,
        I::Unit
        | I::Read
        | I::ConstantJoin
        | I::Scalarize
        | I::Sort
        | I::Limit
        | I::Result
        | I::SpatialJoin
        | I::KnnJoin
        | I::EquiJoin
        | I::Window => Operator::Other,
    }
}

/// One stage of a producer's consumer chain: the stage, and why propagation
/// stops on the edge into it (`None` where the edge passes it on).
struct Link {
    stage: usize,
    edge_stop: Option<&'static str>,
}

/// A producer's consumer chain, and whether it ends where several stages
/// read the last stage's output.
struct Chain {
    links: Vec<Link>,
    fork: bool,
}

const SHARED: &str = "stops at a relation with more than one consumer";

struct Derivation<'p, 'a> {
    analysis: &'p Analysis<'a>,
    operations: &'p [&'p PhysicalOperation],
    stages: &'p [SelectedStage],
    /// Lowered position of each relation's producing operation.
    producers: &'p BTreeMap<RelationId, usize>,
    /// The stages reading each stage's output.
    readers: Vec<Vec<usize>>,
}

impl Derivation<'_, '_> {
    fn output(&self, stage: usize) -> RelationId {
        *self.stages[stage]
            .relations
            .last()
            .expect("a stage owns a relation")
    }

    /// The lowered position of a generic stage's relational operation.
    fn relational(&self, stage: usize) -> usize {
        self.producers[&self.output(stage)]
    }

    /// The stages after `stage` while each has exactly one reader stage.
    fn chain(&self, mut stage: usize) -> Chain {
        let mut links = Vec::new();
        while let [next] = self.readers[stage].as_slice() {
            let edge_stop = if self.stages[stage].materialized {
                Some("a materialized relation")
            } else if self.analysis.consumers.get(&self.output(stage)) != Some(&1) {
                Some("a relation with more than one consumer")
            } else {
                None
            };
            links.push(Link {
                stage: *next,
                edge_stop,
            });
            stage = *next;
        }
        Chain {
            links,
            fork: self.readers[stage].len() > 1,
        }
    }

    fn name(&self, stage: usize) -> String {
        self.stages[stage].implementation.name()
    }

    /// REDUCE and BOUND of `stage`'s relational operation.
    fn reduce_and_bound(
        &self,
        stage: usize,
        terms: &mut Vec<DemandTerm>,
        stops: &mut Vec<DemandStop>,
    ) {
        let producer = self.relational(stage);
        let subject = self.output(stage);
        let chain = self.chain(stage);
        let mut stop = |kind, reason: String| {
            stops.push(DemandStop {
                kind,
                subject,
                reason,
            })
        };
        let mut reduced = None;
        let mut stopped: Option<String> = None;
        let mut reached = false;
        for link in &chain.links {
            stopped = stopped.or_else(|| link.edge_stop.map(|edge| format!("stops at {edge}")));
            let next = operator(self.stages[link.stage].implementation);
            if next == Operator::Aggregate {
                let aggregate = self.relational(link.stage);
                match &stopped {
                    None => {
                        terms.push(DemandTerm {
                            kind: DemandKind::Reduce,
                            producer,
                            consumer: aggregate,
                        });
                        reduced = Some(aggregate);
                    }
                    Some(reason) => stop(DemandKind::Reduce, reason.clone()),
                }
                reached = true;
                break;
            }
            if stopped.is_none() && next != Operator::Project {
                stopped = Some(format!("stops at {}", self.name(link.stage)));
            }
        }
        if !reached && stopped.is_none() && chain.fork {
            stop(DemandKind::Reduce, SHARED.to_owned());
        }
        let mut stopped: Option<String> = None;
        let mut reached = false;
        for link in &chain.links {
            stopped = stopped.or_else(|| link.edge_stop.map(|edge| format!("stops at {edge}")));
            let next = operator(self.stages[link.stage].implementation);
            if next == Operator::TopK {
                match &stopped {
                    None => terms.push(DemandTerm {
                        kind: DemandKind::Bound,
                        producer,
                        consumer: self.relational(link.stage),
                    }),
                    Some(reason) => stop(DemandKind::Bound, reason.clone()),
                }
                reached = true;
                break;
            }
            let passes = next == Operator::Project
                || (next == Operator::Aggregate && reduced == Some(self.relational(link.stage)));
            if stopped.is_none() && !passes {
                stopped = Some(if next == Operator::Aggregate {
                    "stops at an AGGREGATE whose groups it does not reduce".to_owned()
                } else {
                    format!("stops at {}", self.name(link.stage))
                });
            }
        }
        if !reached && stopped.is_none() && chain.fork {
            stop(DemandKind::Bound, SHARED.to_owned());
        }
    }

    /// VALUE of each call, KNN join, AGGREGATE and WINDOW `stage` owns.
    fn value(&self, stage: usize, terms: &mut Vec<DemandTerm>, stops: &mut Vec<DemandStop>) {
        let chain = self.chain(stage);
        if chain.links.is_empty() && !chain.fork {
            return;
        }
        for &producer in &self.stages[stage].lowered_operations {
            let Some(source) = self.value_source(producer) else {
                continue;
            };
            let mut stopped: Option<String> = None;
            let mut previous = stage;
            // The relations from the producer's stage to the consumer's: only
            // their PROJECT items and AGGREGATE keys map a consumer's field to
            // the expression it holds.
            let mut path = self.stages[stage].relations.clone();
            for link in &chain.links {
                stopped = stopped.or_else(|| link.edge_stop.map(|edge| format!("stops at {edge}")));
                let next = &self.stages[link.stage];
                path.extend(next.relations.iter().copied());
                for &consumer in &next.lowered_operations {
                    if !self.reads_value(&source, consumer, self.output(previous), &path) {
                        continue;
                    }
                    match &stopped {
                        None => terms.push(DemandTerm {
                            kind: DemandKind::Value,
                            producer,
                            consumer,
                        }),
                        Some(reason) => stops.push(DemandStop {
                            kind: DemandKind::Value,
                            subject: self.output(stage),
                            reason: reason.clone(),
                        }),
                    }
                }
                if stopped.is_none()
                    && !matches!(
                        operator(next.implementation),
                        Operator::Project | Operator::Filter
                    )
                {
                    stopped = Some(format!("stops at {}", self.name(link.stage)));
                }
                previous = link.stage;
            }
            if stopped.is_none() && chain.fork {
                stops.push(DemandStop {
                    kind: DemandKind::Value,
                    subject: self.output(stage),
                    reason: SHARED.to_owned(),
                });
            }
        }
    }

    /// What a VALUE consumer may read of the operation at `position`.
    fn value_source(&self, position: usize) -> Option<ValueSource> {
        match self.operations[position] {
            PhysicalOperation::ScalarCall {
                occurrence,
                arguments,
            } => Some(ValueSource {
                operands: arguments.clone(),
                output: Some(*occurrence),
                computed: None,
            }),
            PhysicalOperation::KnnJoin { query, target, .. } => Some(ValueSource {
                operands: vec![*query, *target],
                output: None,
                computed: None,
            }),
            PhysicalOperation::Aggregate { relation, .. }
            | PhysicalOperation::Window { relation, .. } => Some(ValueSource {
                operands: Vec::new(),
                output: None,
                computed: Some(*relation),
            }),
            _ => None,
        }
    }

    /// Whether the call at `position` re-reads `source`'s operands or reads
    /// its output, reading only fields of `along`, the relation its stage
    /// reads on the producer's consumer chain, followed through `path`.
    fn reads_value(
        &self,
        source: &ValueSource,
        position: usize,
        along: RelationId,
        path: &[RelationId],
    ) -> bool {
        let PhysicalOperation::ScalarCall {
            occurrence,
            arguments,
        } = self.operations[position]
        else {
            return false;
        };
        let analysis = self.analysis;
        if arguments
            .iter()
            .all(|argument| analysis.fields_read(*argument).is_empty())
            || arguments.iter().any(|argument| {
                analysis
                    .fields_read(*argument)
                    .iter()
                    .any(|field| !self.identifies(along, *field))
            })
        {
            return false;
        }
        let same = |x: OccurrenceId, y: OccurrenceId| self.same_value(x, y, path);
        let operands = &source.operands;
        let rereads = !arguments.is_empty()
            && arguments.len() <= operands.len()
            && (arguments.iter().zip(operands).all(|(a, o)| same(*a, *o))
                || (arguments.len() == 2
                    && analysis
                        .call(*occurrence)
                        .is_some_and(|(operation, _)| operation.symmetric_geometry_operands())
                    && same(arguments[0], operands[1])
                    && same(arguments[1], operands[0])));
        rereads
            || arguments.iter().any(|argument| {
                source
                    .output
                    .is_some_and(|output| self.along(*argument, path) == output)
                    || source
                        .computed
                        .is_some_and(|relation| self.computed_field(*argument, relation, path))
            })
    }

    /// The expression `occurrence` holds: a field a relation of `path`
    /// defines by an expression (a PROJECT item, an AGGREGATE key) is that
    /// expression, followed again; anything else is itself.
    fn along(&self, mut occurrence: OccurrenceId, path: &[RelationId]) -> OccurrenceId {
        for _ in 0..=path.len() {
            match self.defining(occurrence, path) {
                Some(defining) => occurrence = defining,
                None => break,
            }
        }
        occurrence
    }

    /// The expression a PROJECT or AGGREGATE of `path` defines field
    /// `occurrence` by, if `occurrence` is such a field. A join or FILTER
    /// passes its inputs' fields with their lineage; it defines none.
    fn defining(&self, occurrence: OccurrenceId, path: &[RelationId]) -> Option<OccurrenceId> {
        let BoundExprKind::Field { field } = &self.analysis.expression(occurrence)?.kind else {
            return None;
        };
        path.iter()
            .find_map(|relation| {
                let bound = self.analysis.relations.get(relation)?;
                if !matches!(
                    bound.kind,
                    BoundRelationKind::Project { .. } | BoundRelationKind::Aggregate { .. }
                ) {
                    return None;
                }
                bound.fields.iter().find_map(|f| match f.lineage {
                    FieldLineage::Expression { occurrence } if f.field.id == *field => {
                        Some(occurrence)
                    }
                    _ => None,
                })
            })
            .filter(|defining| *defining != occurrence)
    }

    /// Whether `x`, read along `path`, computes the value `y` does: the same
    /// occurrence, the same field, equal literals or parameters, or the same
    /// call of such operands.
    fn same_value(&self, x: OccurrenceId, y: OccurrenceId, path: &[RelationId]) -> bool {
        let x = self.along(x, path);
        if x == y {
            return true;
        }
        let (Some(a), Some(b)) = (self.analysis.expression(x), self.analysis.expression(y)) else {
            return false;
        };
        if a.value_type.data != b.value_type.data {
            return false;
        }
        match (&a.kind, &b.kind) {
            (BoundExprKind::Field { field: l }, BoundExprKind::Field { field: r }) => l == r,
            (BoundExprKind::Literal { value: l }, BoundExprKind::Literal { value: r }) => l == r,
            (BoundExprKind::Parameter { name: l }, BoundExprKind::Parameter { name: r }) => l == r,
            (
                BoundExprKind::Call {
                    operation: lo,
                    overload: lv,
                    arguments: la,
                    variant: lc,
                },
                BoundExprKind::Call {
                    operation: ro,
                    overload: rv,
                    arguments: ra,
                    variant: rc,
                },
            ) => {
                lo == ro
                    && lv == rv
                    && lc == rc
                    && la.len() == ra.len()
                    && la
                        .iter()
                        .zip(ra)
                        .all(|(l, r)| self.same_value(*l, *r, path))
            }
            _ => false,
        }
    }

    /// Whether `field` names exactly one field of `relation`: a join of a
    /// relation with itself carries each of its field ids twice, and the id
    /// then names no one side.
    fn identifies(&self, relation: RelationId, field: cugeo_geometry_plan::FieldId) -> bool {
        self.analysis
            .relations
            .get(&relation)
            .is_some_and(|bound| bound.fields.iter().filter(|f| f.field.id == field).count() == 1)
    }

    /// Whether `argument` reads, through Projects, a value AGGREGATE or WINDOW
    /// `relation` computes (an aggregate or window function, not a key or an
    /// input field it passes on).
    fn computed_field(
        &self,
        argument: OccurrenceId,
        relation: RelationId,
        path: &[RelationId],
    ) -> bool {
        let analysis = self.analysis;
        let Some(BoundExprKind::Field { field }) = analysis
            .expression(self.along(argument, path))
            .map(|expression| &expression.kind)
        else {
            return false;
        };
        // A WINDOW passes its input's fields on with their lineage, an earlier
        // WINDOW's function values among them: those it does not compute.
        let Some(bound) = analysis.relations.get(&relation) else {
            return false;
        };
        let passed = super::relation_inputs(&bound.kind)
            .iter()
            .any(|input| analysis.has_field(*input, *field));
        !passed
            && bound.fields.iter().any(|f| {
                f.field.id == *field
                    && !matches!(
                        f.lineage,
                        FieldLineage::Input { .. } | FieldLineage::Expression { .. }
                    )
            })
    }
}

struct ValueSource {
    operands: Vec<OccurrenceId>,
    /// The call whose value a Project item publishes.
    output: Option<OccurrenceId>,
    /// The AGGREGATE or WINDOW relation whose computed fields a reader reads.
    computed: Option<RelationId>,
}

/// Sets each generic stage's [`SelectedStage::demands`] and returns the
/// propagations that stopped. `producers` maps each relation to the lowered
/// position of the operation producing it.
pub(super) fn derive(
    analysis: &Analysis<'_>,
    operations: &[&PhysicalOperation],
    producers: &BTreeMap<RelationId, usize>,
    stages: &mut [SelectedStage],
) -> Vec<DemandStop> {
    let mut readers = vec![Vec::new(); stages.len()];
    for (index, stage) in stages.iter().enumerate() {
        for input in &stage.inputs {
            readers[*input].push(index);
        }
    }
    let derivation = Derivation {
        analysis,
        operations,
        stages,
        producers,
        readers,
    };
    let mut stops = Vec::new();
    let mut demands = Vec::with_capacity(stages.len());
    for (index, stage) in stages.iter().enumerate() {
        let mut terms = Vec::new();
        // RESULT owns no relation and has no consumer.
        if !stage.relations.is_empty() {
            derivation.reduce_and_bound(index, &mut terms, &mut stops);
            derivation.value(index, &mut terms, &mut stops);
        }
        terms.sort_unstable();
        terms.dedup();
        demands.push(terms);
    }
    for (stage, terms) in stages.iter_mut().zip(demands) {
        stage.demands = terms;
    }
    stops.sort_by(|a, b| (a.subject, a.kind, &a.reason).cmp(&(b.subject, b.kind, &b.reason)));
    stops.dedup();
    stops
}
