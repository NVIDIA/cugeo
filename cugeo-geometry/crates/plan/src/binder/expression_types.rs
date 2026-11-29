// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Query-local expression facts in the row scope of a verified relational root.
/// Uses canonical expression binding, including literal and child-call context.
/// This is metadata only: it neither normalizes nor constructs a canonical plan.
/// Callers must still bind the completed intent with all compiler limits.
pub struct ExpressionTypes<'a> {
    binder: Binder<'a>,
    scope: Scope,
    resolved: BTreeMap<ExprId, OccurrenceId>,
}

impl<'a> ExpressionTypes<'a> {
    /// Seed a bounded context from a plan with matching declarations and semantics.
    /// Only a relational root supplies a row scope. Facts never cross contexts.
    ///
    /// # Errors
    /// Returns `CachedPlanMismatch` for changed declarations, `InvalidScope` for a
    /// nonrelational root, or profile, scope and compiler-limit diagnostics.
    pub fn new(
        plan: &CanonicalPlan,
        schema: &'a SchemaSnapshot,
        env: &'a SemanticEnvironment,
        limits: &'a CompilerLimits,
    ) -> Result<Self> {
        if !plan.matches_declarations(schema, env) {
            return Err(err(
                Code::CachedPlanMismatch,
                "expression types",
                "declarations",
            ));
        }
        budget(&plan.wire.normalized, schema, env, limits)?;
        wire::check_size(&plan.wire, limits)?;
        let BoundRoot::Relation { relation } = plan.graph().root else {
            return Err(err(
                Code::InvalidScope,
                "expression types",
                "relational root required",
            ));
        };
        let binder = Binder {
            schema,
            env,
            profile: crate::validation::profile(env)?,
            limits,
            normalized: BTreeMap::new(),
            relations: plan
                .graph()
                .relations
                .iter()
                .map(|r| (r.id, r.clone()))
                .collect(),
            expressions: plan.graph().expressions.clone(),
            requirements: vec![],
            field_ids: BTreeSet::new(),
            used_expressions: BTreeSet::new(),
            expanded_units: 0,
            expanded_bytes: 0,
        };
        let scope = binder.scope(relation, EvaluationDomain::Rows { relation })?;
        Ok(Self {
            binder,
            scope,
            resolved: BTreeMap::new(),
        })
    }

    /// Look up an expression successfully added to this context.
    pub fn get(&self, id: ExprId) -> Option<&ValueType> {
        self.resolved
            .get(&id)
            .map(|id| &self.binder.expressions[id.0 as usize].value_type)
    }

    /// Bind one fresh expression whose children were already added. Repeated IDs
    /// are rejected; failures leave all resolved facts usable.
    /// Diagnostics are expression-local; complete-plan diagnostics and all
    /// expansion, demand and wire checks belong to the final canonical bind.
    ///
    /// # Errors
    /// Returns `DuplicateId` for a repeated ID, `DanglingReference` for a child
    /// not yet added, or canonical expression-binding and compiler-limit diagnostics.
    pub fn push(&mut self, expression: &Expression) -> Result<()> {
        if self.resolved.contains_key(&expression.id) {
            return Err(err(Code::DuplicateId, expression.id, "expression"));
        }
        wire::measured_size(expression, self.binder.limits.wire_bytes)?;
        if let ExprKind::Call { arguments, .. } = &expression.kind {
            self.binder.reserve(arguments.len().saturating_add(1))?;
        }
        let arguments = expression_deps(&expression.kind)
            .into_iter()
            .map(|id| {
                self.resolved
                    .get(&id)
                    .copied()
                    .ok_or_else(|| err(Code::DanglingReference, id, "expression"))
            })
            .collect::<Result<Vec<_>>>()?;
        let units = self.binder.expanded_units;
        let bytes = self.binder.expanded_bytes;
        let requirements = self.binder.requirements.len();
        let result = (|| {
            let bound = self
                .binder
                .expression_body(expression, arguments, &self.scope)
                .map_err(|d| d.at(&expression.presentation.source))?;
            self.binder
                .charge_bytes(wire::measured_size(&bound, self.binder.limits.wire_bytes)?)?;
            self.binder
                .charge(1 + expression_deps(&expression.kind).len() + bound.dependencies.len())?;
            Ok(bound)
        })();
        match result {
            Ok(bound) => {
                self.resolved.insert(expression.id, bound.id);
                self.binder.expressions.push(bound);
                Ok(())
            }
            Err(error) => {
                self.binder.expanded_units = units;
                self.binder.expanded_bytes = bytes;
                self.binder.requirements.truncate(requirements);
                Err(error)
            }
        }
    }
}
