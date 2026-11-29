// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Point-pair metrics and constructed lines: `Length(MakeLine(a, b))` and
//! `MakeLine(a, b)`, whose operands `a` and `b` are Points, each per-row or
//! constant. The generic evaluator measures a `Length(MakeLine)` pair with the
//! SDK point-pair metric over any frame (rows, a streamed chunk, a join's
//! PAIRS), and a PROJECT measures equal calls once per frame. A per-row
//! `Distance(a, b)` needs no rule here: the generic evaluator measures any
//! family, Points through the same metric.
//!
//! Every `MakeLine` operand column requires Point family.

use super::analysis::Analysis;
use super::solver::{Fam, Solver};
use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT as FAMILY_POINT;
use cugeo_geometry_plan::{catalog::Operation, OccurrenceId};
use std::collections::BTreeMap;

/// A claim refusal: (subject, reason).
type Refusal = (String, String);

impl Analysis<'_> {
    /// Classify every `MakeLine` and `Length(MakeLine)`.
    pub(super) fn classify_point_pair_metrics(&mut self) {
        let graph = self.plan.graph();
        for expression in &graph.expressions {
            let Some((operation, arguments)) = self.call(expression.id) else {
                continue;
            };
            let id = expression.id;
            match operation {
                Operation::MakeLine => {
                    if let [a, b] = arguments {
                        self.generic_metrics.push((id, [*a, *b]));
                    }
                }
                Operation::Length => {
                    // The length of any other geometry is a per-row measure
                    // of the generic evaluator.
                    let Some(line) = arguments
                        .first()
                        .copied()
                        .filter(|line| matches!(self.call(*line), Some((Operation::MakeLine, _))))
                    else {
                        continue;
                    };
                    let metric = match self.call(line) {
                        Some((_, [a, b])) => self.metric_operands(id, [*a, *b]),
                        _ => Err((
                            Operation::MakeLine.id().to_owned(),
                            "MakeLine needs two Point operands".to_owned(),
                        )),
                    };
                    self.record_metric(id, line, metric);
                }
                _ => {}
            }
        }
    }

    fn record_metric(
        &mut self,
        call: OccurrenceId,
        line: OccurrenceId,
        metric: Result<[OccurrenceId; 2], Refusal>,
    ) {
        let verdict = metric.as_ref().map(|_| ()).map_err(Clone::clone);
        self.pair_calls.insert(call, verdict.clone());
        self.pair_calls.insert(line, verdict);
        if let Ok(operands) = metric {
            self.generic_metrics.push((call, operands));
        }
    }

    /// The operands of metric call `call`, or its refusal.
    fn metric_operands(
        &self,
        call: OccurrenceId,
        operands: [OccurrenceId; 2],
    ) -> Result<[OccurrenceId; 2], Refusal> {
        match self.row_relation(call) {
            Some(_) => Ok(operands),
            None => Err((
                Operation::Length.id().to_owned(),
                "a point-pair metric has no row evaluation relation".to_owned(),
            )),
        }
    }

    /// The call consuming each occurrence (the bound graph is a forest).
    pub(super) fn parents(&self) -> BTreeMap<OccurrenceId, OccurrenceId> {
        let mut parents = BTreeMap::new();
        for expression in self.expressions.values() {
            if let Some((_, arguments)) = self.call(expression.id) {
                for argument in arguments {
                    parents.insert(*argument, expression.id);
                }
            }
        }
        parents
    }

    /// Constrains MakeLine and point-pair metric operand columns to Points.
    /// A declaration without Point or a known region side refuses the call.
    pub(super) fn apply_pair_metric_points(&mut self, solver: &mut Solver) {
        for (call, operands) in self.generic_metrics.clone() {
            let evidence = operands.iter().find_map(|operand| {
                let column = self.operand_read(*operand)?;
                let family = solver.families.get(&column).copied();
                let declared = self
                    .declared_family(*operand)
                    .is_some_and(|mask| mask & FAMILY_POINT == 0);
                (declared || family == Some(Fam::Region))
                    .then(|| self.family_evidence(*operand, family))
            });
            if let Some(evidence) = evidence {
                let (subject, action) = if matches!(self.call(call), Some((Operation::MakeLine, _)))
                {
                    (
                        Operation::MakeLine.id(),
                        "MakeLine constructs LineStrings from Points",
                    )
                } else {
                    (
                        Operation::Length.id(),
                        "the point-pair metric measures Points",
                    )
                };
                let refusal = Err((subject.to_owned(), format!("{action}, but {evidence}")));
                self.pair_calls.insert(call, refusal);
                continue;
            }
            for operand in operands {
                if let Some(column) = self.row_column(operand) {
                    solver.set(&column, Fam::Point);
                }
            }
            solver.propagate();
        }
    }
}
