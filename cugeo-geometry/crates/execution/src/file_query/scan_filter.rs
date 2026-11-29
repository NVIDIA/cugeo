// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deriving exact scan row filters and conservative bbox prunes, keyed
//! by Read, from a canonical graph's sole filter over each Read.
//!
//! Implication and demanded-evaluation obligations are separate; see
//! `docs/implementation/scan-pruning-demand.md` from the library root.

use crate::grouped_request::{ProjectionBboxPrune, ProjectionRowFilter};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelationKind, CanonicalPlan, EvaluationDomain, FieldId,
    FieldLineage, Literal, OccurrenceId, RelationId,
};

/// Relations consumed by `relation`, in no particular order.
fn relation_inputs(kind: &BoundRelationKind) -> Vec<RelationId> {
    kind.inputs()
}

/// Scan filters the planner can prove equivalent to the plan, by Read: a Read
/// whose only consumer is a Filter whose condition is, or is an AND
/// containing, an equality between one of its own source fields and a
/// literal, in either operand order (the first such conjunct): byte-wise text
/// equality with a text literal, or `int32`/`int64` equality with an integer
/// literal, where the field may be an Int32 widened to int64 (exact, so the
/// field equals the literal exactly when its widening does). Reading only the
/// matching rows, in original order, into a table that Read alone binds, or
/// that only Reads pushing an equal filter bind, is then indistinguishable
/// from reading every row and filtering: no other operator observes the
/// unfiltered row domain, each Filter still evaluates its whole condition,
/// and a row the equality rejects (NULL included) cannot make the condition
/// TRUE. Result-dependent evaluation lets that rejection absorb a residual's
/// row error. Anything else, another
/// comparison, a non-literal operand or another conversion, keeps the
/// complete read.
pub(super) fn scan_row_filters(
    plan: &CanonicalPlan,
) -> std::collections::BTreeMap<RelationId, ProjectionRowFilter> {
    scan_row_filters_for_graph(plan.graph())
}

/// Relations an evaluation domain reads directly.
fn domain_relations(domain: &EvaluationDomain) -> Vec<RelationId> {
    match domain {
        EvaluationDomain::Scalar => Vec::new(),
        EvaluationDomain::Rows { relation } => vec![*relation],
        EvaluationDomain::JoinPairs { join, left, right } => vec![*join, *left, *right],
        EvaluationDomain::Pair { left, right, .. } => left.iter().chain(right).copied().collect(),
    }
}

/// Reads whose row domain only a Filter observes: a Read not named by the
/// root whose only consumer is a Filter directly over it. Yields the input
/// name, the Read relation and the Filter condition. A scan of a table only
/// that Read binds may drop rows that condition rejects without any other
/// operator observing the difference; another Read of the same input is
/// another row domain. A Read consumed twice (a CTE joined to itself) has two
/// consumers and keeps the complete read.
fn sole_filter_reads(
    graph: &cugeo_geometry_plan::PlanGraph,
) -> Vec<(&str, &cugeo_geometry_plan::BoundRelation, OccurrenceId)> {
    // Every relation the root observes directly is a consumer. An Evaluate
    // root reads the relations of its domain, so a read it names can never be
    // replaced by a reduced row domain (fail closed).
    let root_relations = match &graph.root {
        cugeo_geometry_plan::BoundRoot::Relation { relation } => vec![*relation],
        cugeo_geometry_plan::BoundRoot::Evaluate { domain, .. } => domain_relations(domain),
    };
    let mut result = Vec::new();
    for read in &graph.relations {
        let BoundRelationKind::Read { input, host: None } = &read.kind else {
            continue;
        };
        if root_relations.contains(&read.id) {
            continue;
        }
        let consumers = graph
            .relations
            .iter()
            .filter(|relation| relation_inputs(&relation.kind).contains(&read.id))
            .collect::<Vec<_>>();
        let [consumer] = consumers.as_slice() else {
            continue;
        };
        let BoundRelationKind::Filter {
            input: filtered,
            condition,
        } = consumer.kind
        else {
            continue;
        };
        if filtered != read.id {
            continue;
        }
        result.push((input.as_str(), read, condition));
    }
    result
}

/// The source field a read field carries unchanged from `input`.
fn read_source_field(
    read: &cugeo_geometry_plan::BoundRelation,
    input: &str,
    field: FieldId,
) -> Option<FieldId> {
    read.fields.iter().find_map(|bound| match &bound.lineage {
        FieldLineage::Input {
            input: lineage_input,
            field: source,
        } if bound.field.id == field && lineage_input == input => Some(*source),
        _ => None,
    })
}

/// An equality operand: a field or a literal.
enum Operand<'a> {
    Field(FieldId),
    Literal(&'a Literal),
}

/// The field or literal `id` is, or, when `widened`, that an exact int32 to
/// int64 widening `id` converts.
fn equality_operand(
    graph: &cugeo_geometry_plan::PlanGraph,
    id: OccurrenceId,
    widened: bool,
) -> Option<Operand<'_>> {
    match &graph.expressions.iter().find(|value| value.id == id)?.kind {
        BoundExprKind::Field { field } => Some(Operand::Field(*field)),
        BoundExprKind::Literal { value } => Some(Operand::Literal(value)),
        BoundExprKind::Call {
            operation: Operation::ToInt64,
            arguments,
            ..
        } if widened => match arguments.as_slice() {
            [argument] => equality_operand(graph, *argument, false),
            _ => None,
        },
        _ => None,
    }
}

/// The scan filter for `field = literal`: a source field of `read` (an int32
/// widened to int64 when `integer`) equal to a text literal or, when
/// `integer`, to an integer literal; none for other operands.
fn literal_equality(
    graph: &cugeo_geometry_plan::PlanGraph,
    read: &cugeo_geometry_plan::BoundRelation,
    input: &str,
    field: OccurrenceId,
    literal: OccurrenceId,
    integer: bool,
) -> Option<ProjectionRowFilter> {
    let Operand::Field(field) = equality_operand(graph, field, integer)? else {
        return None;
    };
    let Operand::Literal(literal) = equality_operand(graph, literal, integer)? else {
        return None;
    };
    let field = read_source_field(read, input, field)?;
    match literal {
        Literal::Text(text) if !integer => {
            Some(ProjectionRowFilter::text_equal(field, text.clone()))
        }
        Literal::Int32(value) if integer => {
            Some(ProjectionRowFilter::integer_equal(field, i64::from(*value)))
        }
        Literal::Int64(value) if integer => Some(ProjectionRowFilter::integer_equal(field, *value)),
        _ => None,
    }
}

fn literal_equality_filter(
    graph: &cugeo_geometry_plan::PlanGraph,
    read: &cugeo_geometry_plan::BoundRelation,
    input: &str,
    conjunct: &cugeo_geometry_plan::BoundExpression,
) -> Option<ProjectionRowFilter> {
    let BoundExprKind::Call {
        operation: Operation::Equal,
        overload,
        arguments,
        ..
    } = &conjunct.kind
    else {
        return None;
    };
    let integer = matches!(overload.as_str(), "int32" | "int64");
    if !(integer || overload == "text_binary") {
        return None;
    }
    let [first, second] = arguments.as_slice() else {
        return None;
    };
    literal_equality(graph, read, input, *first, *second, integer)
}

/// Leaf conjuncts in written order over `read`'s rows. A missing expression
/// or different domain yields `None` without visiting that branch's children.
fn row_conjuncts(
    graph: &cugeo_geometry_plan::PlanGraph,
    read: RelationId,
    condition: OccurrenceId,
) -> impl Iterator<Item = Option<&cugeo_geometry_plan::BoundExpression>> {
    let rows = EvaluationDomain::Rows { relation: read };
    let mut pending = vec![condition];
    std::iter::from_fn(move || loop {
        let id = pending.pop()?;
        let Some(conjunct) = graph
            .expressions
            .iter()
            .find(|value| value.id == id)
            .filter(|value| value.domain == rows)
        else {
            return Some(None);
        };
        match &conjunct.kind {
            BoundExprKind::Call {
                operation: Operation::And,
                arguments,
                ..
            } => {
                pending.extend(arguments.iter().rev().copied());
            }
            _ => return Some(Some(conjunct)),
        }
    })
}

pub(super) fn scan_row_filters_for_graph(
    graph: &cugeo_geometry_plan::PlanGraph,
) -> std::collections::BTreeMap<RelationId, ProjectionRowFilter> {
    let mut filters = std::collections::BTreeMap::new();
    for (input, read, condition) in sole_filter_reads(graph) {
        for conjunct in row_conjuncts(graph, read.id, condition).flatten() {
            // Normalize writes the literal operand of an equality second.
            let found = literal_equality_filter(graph, read, input, conjunct);
            if let Some(filter) = found {
                filters.insert(read.id, filter);
                break;
            }
        }
    }
    filters
}

/// Relative outward margin added to literal envelopes before the finite-bound
/// check; the exact evaluator's rounding remains an application obligation.
const BBOX_PRUNE_RELATIVE_MARGIN: f64 = 1.0 / (1u64 << 40) as f64;

/// Necessary envelope conditions for TRUE, by Read: a Read whose
/// only consumer is a Filter (see [`sole_filter_reads`]) whose condition is, or is
/// an AND containing, a planar spatial predicate between a geometry decoded
/// from one of the read's source fields and a geometry literal:
///
/// - `ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Covers`,
///   `ST_CoveredBy` and `ST_Touches`, in either operand order, are TRUE only when the two
///   geometries intersect, so only when their bounding boxes intersect: the
///   envelope is the literal's bounding box;
/// - `ST_DWithin(g, literal, d)` with a finite, nonnegative literal `d` is
///   TRUE only when the planar distance is at most `d`, so only when `g`'s
///   bounding box meets the literal's box expanded by `d` on every side.
///
/// The decoded operand must be a WKB decode with the literal's SRID-zero CRS.
/// NULL and empty geometries contribute no TRUE rows. This implication does
/// not discharge decode, CRS or residual-error obligations; the application
/// restrictions and topology/numerical qualification limits are specified in
/// `docs/implementation/scan-pruning-demand.md` from the library root.
/// One conjunct must be a recognized spatial application; every other
/// conjunct must be a nonraising literal equality. Additional spatial
/// conjuncts and other unrecognized shapes keep the complete bbox read.
/// The Filter evaluates the exact condition on retained rows.
pub(super) fn scan_bbox_prunes_for_graph(
    graph: &cugeo_geometry_plan::PlanGraph,
    wkb_srid: impl Fn(&str, FieldId) -> Option<i32>,
) -> std::collections::BTreeMap<RelationId, ProjectionBboxPrune> {
    let expression = |id: OccurrenceId| graph.expressions.iter().find(|value| value.id == id);
    let mut prunes = std::collections::BTreeMap::new();
    for (input, read, condition) in sole_filter_reads(graph) {
        let Some(conjuncts) = row_conjuncts(graph, read.id, condition).collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let mut proved = true;
        // The read's source geometry field a spatial operand decodes, if any.
        let geometry_field = |id: OccurrenceId| {
            let value = expression(id)?;
            let cugeo_geometry_plan::DataType::Geometry(geometry) = &value.value_type.data else {
                return None;
            };
            let planar = cugeo_geometry_plan::GeometryType::planar(geometry.families.clone());
            if geometry.axes != planar.axes {
                return None;
            }
            let (argument, policy) =
                cugeo_geometry_plan::functions::wkb_decode(value, &graph.expressions)?;
            if policy.srid() != 0 {
                return None;
            }
            let source = expression(argument)?;
            let (BoundExprKind::Field { field }, cugeo_geometry_plan::DataType::Binary) =
                (&source.kind, &source.value_type.data)
            else {
                return None;
            };
            let source = read_source_field(read, input, *field)?;
            let mut properties = geometry.properties.clone();
            for property in &mut properties {
                if property.id == "spatial:crs"
                    && property.value == cugeo_geometry_plan::PropertyState::Unknown
                    && wkb_srid(input, source) == Some(0)
                {
                    // ISO WKB has no SRID; the WKT literal also has SRID 0.
                    property.value = cugeo_geometry_plan::PropertyState::Absent;
                }
            }
            (properties == planar.properties).then_some(source)
        };
        let literal_envelope = |id: OccurrenceId| match &expression(id)?.kind {
            BoundExprKind::Literal {
                value: Literal::GeometryWkt { text },
            } => cugeo_geometry_plan::geometry_wkt_envelope(text),
            _ => None,
        };
        // A literal float8 distance, or an int4 literal widened to float8
        // (exact). Anything else is not a planning-time constant here.
        let distance = |id: OccurrenceId| {
            let value = match &expression(id)?.kind {
                BoundExprKind::Literal {
                    value: Literal::Float64(bits),
                } => f64::from_bits(*bits),
                BoundExprKind::Call {
                    operation: Operation::ToFloat64,
                    arguments,
                    ..
                } => match arguments.as_slice() {
                    [argument] => match &expression(*argument)?.kind {
                        BoundExprKind::Literal {
                            value: Literal::Int32(value),
                        } => f64::from(*value),
                        _ => return None,
                    },
                    _ => return None,
                },
                _ => return None,
            };
            (value.is_finite() && value >= 0.0).then_some(value)
        };
        let mut planned: Option<(FieldId, [f64; 4])> = None;
        for conjunct in conjuncts {
            if literal_equality_filter(graph, read, input, conjunct).is_some() {
                continue;
            }
            let BoundExprKind::Call {
                operation,
                arguments,
                ..
            } = &conjunct.kind
            else {
                proved = false;
                break;
            };
            let (pair, expand) = match (operation, arguments.as_slice()) {
                (
                    Operation::Intersects
                    | Operation::Contains
                    | Operation::Covers
                    | Operation::CoveredBy
                    | Operation::Touches,
                    [left, right],
                ) => ((*left, *right), 0.0),
                (Operation::DWithin, [left, right, radius]) => {
                    let Some(radius) = distance(*radius) else {
                        proved = false;
                        break;
                    };
                    ((*left, *right), radius)
                }
                _ => {
                    proved = false;
                    break;
                }
            };
            let found =
                [(pair.0, pair.1), (pair.1, pair.0)]
                    .into_iter()
                    .find_map(|(geometry, literal)| {
                        Some((geometry_field(geometry)?, literal_envelope(literal)?))
                    });
            let Some((field, [xmin, ymin, xmax, ymax])) = found else {
                proved = false;
                break;
            };
            if planned.is_some() {
                proved = false;
                break;
            }
            let margin = [xmin, ymin, xmax, ymax]
                .iter()
                .fold(expand, |largest, value| largest.max(value.abs()))
                * BBOX_PRUNE_RELATIVE_MARGIN
                + f64::MIN_POSITIVE;
            let envelope = [
                xmin - expand - margin,
                ymin - expand - margin,
                xmax + expand + margin,
                ymax + expand + margin,
            ];
            planned = Some((field, envelope));
        }
        if proved {
            if let Some(prune) =
                planned.and_then(|(field, envelope)| ProjectionBboxPrune::new(field, envelope))
            {
                prunes.insert(read.id, prune);
            }
        }
    }
    prunes
}
