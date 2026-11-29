// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, declaration-only input to the canonical binder.
//!
//! Handles identify one builder's fields and expressions, never row positions.
//! This adapter supplies relational intent; [`cugeo_geometry_plan::bind`] remains the
//! authority for types, scopes, NULL behavior and semantic requirements. In
//! particular, a field handle does not cache nullability across a left join.
//!
//! Builders borrow declarations and never read data or load a backend. Adapter
//! allocations are bounded incrementally; the binder additionally applies all
//! compiler limits to the completed graph and its declarations.
//!
//! Joins introduce relational pair domains. This small adapter does not infer
//! positional or index alignment; vector adapters must supply the binder's
//! explicit [`PairPolicy`] instead of treating an engine index as a join key.
pub mod geometry;

use cugeo_geometry_plan::{catalog::Operation, *};
use std::{fmt, sync::Arc};

macro_rules! handle {
    ($name:ident, $id:ty) => {
        #[derive(Clone, Debug)]
        pub struct $name {
            owner: Arc<()>,
            id: $id,
        }
    };
}
handle!(RelationHandle, RelationId);
handle!(FieldHandle, FieldId);
handle!(ExprHandle, ExprId);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineJoin {
    Inner,
    Left,
}

#[derive(Clone, Copy, Debug)]
pub enum EngineCount<'a> {
    Rows,
    Valid(&'a ExprHandle),
}

/// Adapter construction errors. Semantic failures remain ordinary binder
/// diagnostics in [`BindingOutcome`]. Failed construction calls do not mutate
/// the builder, so callers can recover without partially installed nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    ForeignHandle,
    MissingInput(String),
    AmbiguousInput(String),
    MissingField,
    AmbiguousField,
    NotRead,
    LimitExceeded(&'static str),
}
impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignHandle => f.write_str("handle belongs to a different builder"),
            Self::MissingInput(n) => write!(f, "input declaration is missing: {n}"),
            Self::AmbiguousInput(n) => write!(f, "input declaration is ambiguous: {n}"),
            Self::MissingField => f.write_str("field is absent from this relation"),
            Self::AmbiguousField => f.write_str("source field ID is declared more than once"),
            Self::NotRead => f.write_str("source field lookup requires a read relation"),
            Self::LimitExceeded(n) => write!(f, "engine builder limit exceeded: {n}"),
        }
    }
}
impl std::error::Error for EngineError {}
type Result<T> = std::result::Result<T, EngineError>;

pub struct EngineBuilder<'a> {
    schema: &'a SchemaSnapshot,
    environment: &'a SemanticEnvironment,
    limits: &'a CompilerLimits,
    owner: Arc<()>,
    relations: Vec<Relation>,
    outputs: Vec<Vec<FieldId>>,
    expressions: Vec<Expression>,
    argument_slots: usize,
    next_field: usize,
    field_slots: usize,
    payload_bytes: usize,
}

pub(crate) struct ScalarTypes<'a> {
    owner: Arc<()>,
    pub(crate) fields: Vec<ValueType>,
    expressions: ExpressionTypes<'a>,
}

impl<'a> EngineBuilder<'a> {
    pub fn new(
        schema: &'a SchemaSnapshot,
        environment: &'a SemanticEnvironment,
        limits: &'a CompilerLimits,
    ) -> Self {
        Self {
            schema,
            environment,
            limits,
            owner: Arc::new(()),
            relations: vec![],
            outputs: vec![],
            expressions: vec![],
            argument_slots: 0,
            next_field: 0,
            field_slots: 0,
            payload_bytes: 0,
        }
    }

    /// Resolve an engine input identity from the declaration snapshot. Read
    /// occurrences receive fresh output field IDs, including self joins.
    ///
    /// # Errors
    /// Returns `MissingInput`, `AmbiguousInput` or `LimitExceeded` for graph, field
    /// identity or payload bounds.
    pub fn read(&mut self, input: &str) -> Result<RelationHandle> {
        self.capacity(1, 0, input.len())?;
        let mut matches = self.schema.inputs.iter().filter(|s| s.name == input);
        let declaration = matches
            .next()
            .ok_or_else(|| EngineError::MissingInput(input.into()))?;
        if matches.next().is_some() {
            return Err(EngineError::AmbiguousInput(input.into()));
        }
        let count = declaration.fields.len();
        self.capacity(1, count, input.len())?;
        self.fresh_capacity(count)?;
        let fields = declaration
            .fields
            .iter()
            .enumerate()
            .map(|(i, field)| ReadField {
                source: field.id,
                output: FieldId((self.next_field + i) as u32),
            })
            .collect::<Vec<_>>();
        let outputs = fields.iter().map(|f| f.output).collect();
        self.next_field += count;
        Ok(self.push_relation(
            RelationKind::Read {
                input: input.into(),
                fields,
            },
            outputs,
            input.len(),
        ))
    }

    /// Exactly one empty row, for scalar projections or global counts.
    ///
    /// # Errors
    /// Returns `LimitExceeded` when graph, field or serialized payload bounds are exceeded.
    pub fn unit(&mut self) -> Result<RelationHandle> {
        self.capacity(1, 0, 0)?;
        Ok(self.push_relation(RelationKind::Unit, vec![], 0))
    }

    pub(crate) fn number_occurrences(&mut self, input: &RelationHandle) -> Result<RelationHandle> {
        self.own(&input.owner)?;
        let mut outputs = self.outputs[input.id.0 as usize].clone();
        let name = "occurrence";
        self.capacity(1, outputs.len() + 1, name.len())?;
        self.fresh_capacity(1)?;
        let output = FieldId(self.next_field as u32);
        self.next_field += 1;
        outputs.push(output);
        Ok(self.push_relation(
            RelationKind::Window {
                input: input.id,
                partition: vec![],
                order: vec![],
                functions: vec![WindowExpr {
                    output,
                    name: name.into(),
                    function: WindowFunction::RowNumber,
                    frame: WindowFrame::default(),
                }],
            },
            outputs,
            name.len(),
        ))
    }

    /// Look up a declared source field ID on a particular read occurrence.
    /// Identically numbered fields on other reads remain distinct handles.
    ///
    /// # Errors
    /// Returns a foreign-owner error, `NotRead`, `MissingField` or `AmbiguousField`.
    pub fn source_field(&self, read: &RelationHandle, source: FieldId) -> Result<FieldHandle> {
        self.own(&read.owner)?;
        let RelationKind::Read { fields, .. } = &self.relations[read.id.0 as usize].kind else {
            return Err(EngineError::NotRead);
        };
        let mut matches = fields.iter().filter(|f| f.source == source);
        let output = matches.next().ok_or(EngineError::MissingField)?.output;
        // Duplicate source IDs are invalid declarations, never a first-match
        // choice by this adapter. The binder diagnoses the declaration itself.
        if matches.next().is_some() {
            return Err(EngineError::AmbiguousField);
        }
        Ok(FieldHandle {
            owner: self.owner.clone(),
            id: output,
        })
    }

    /// Resolve a relation's output by schema ordinal, never by row position.
    /// Aggregates expose keys followed by counts, in supplied order.
    ///
    /// # Errors
    /// Returns a foreign-owner error or `MissingField` for an out-of-range ordinal.
    pub fn output_field(&self, relation: &RelationHandle, ordinal: usize) -> Result<FieldHandle> {
        self.own(&relation.owner)?;
        Ok(FieldHandle {
            owner: self.owner.clone(),
            id: *self.outputs[relation.id.0 as usize]
                .get(ordinal)
                .ok_or(EngineError::MissingField)?,
        })
    }

    /// Build a field expression. Its evaluation relation, type and nullability
    /// are resolved by the binder when a relational operation uses it.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn field(&mut self, field: &FieldHandle) -> Result<ExprHandle> {
        self.own(&field.owner)?;
        self.capacity(1, 0, 0)?;
        Ok(self.push_expression(
            ExprKind::Field {
                reference: FieldRef::Id { field: field.id },
            },
            0,
        ))
    }

    /// # Errors
    /// Returns `LimitExceeded` when graph or serialized payload bounds are exceeded.
    pub fn literal(&mut self, value: &Literal, value_type: &ValueType) -> Result<ExprHandle> {
        // Count before cloning: semantic metadata may contain large payloads.
        let bytes = json_bytes(&(value, value_type), self.limits.payload_bytes)?;
        self.capacity(1, 0, bytes)?;
        Ok(self.push_expression(
            ExprKind::Literal {
                value: value.clone(),
                value_type: value_type.clone(),
            },
            bytes,
        ))
    }

    /// # Errors
    /// Returns `LimitExceeded` when graph or serialized payload bounds are exceeded.
    pub fn parameter(&mut self, identity: &str) -> Result<ExprHandle> {
        self.capacity(1, 0, identity.len())?;
        Ok(self.push_expression(
            ExprKind::Parameter {
                name: identity.into(),
            },
            identity.len(),
        ))
    }

    /// Calls use catalog identities instead of dialect function names. Arity,
    /// types and semantic preconditions are checked by the ordinary binder.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn call(&mut self, operation: Operation, arguments: &[&ExprHandle]) -> Result<ExprHandle> {
        if arguments.len() > self.limits.nodes {
            return Err(EngineError::LimitExceeded("arguments"));
        }
        for argument in arguments {
            self.own(&argument.owner)?;
        }
        let bytes = operation.id().len();
        // Count argument edges as well as nodes: repeated references must not
        // turn a bounded node count into quadratic adapter allocations.
        let units = arguments
            .len()
            .checked_add(1)
            .ok_or(EngineError::LimitExceeded("nodes"))?;
        self.capacity(units, 0, bytes)?;
        Ok(self.push_expression(
            ExprKind::Call {
                operation: operation.id().into(),
                arguments: arguments.iter().map(|e| e.id).collect(),
            },
            bytes,
        ))
    }

    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn filter(
        &mut self,
        input: &RelationHandle,
        condition: &ExprHandle,
    ) -> Result<RelationHandle> {
        self.own(&input.owner)?;
        self.own(&condition.owner)?;
        let fields = &self.outputs[input.id.0 as usize];
        self.capacity(1, fields.len(), 0)?;
        Ok(self.push_relation(
            RelationKind::Filter {
                input: input.id,
                condition: condition.id,
            },
            fields.clone(),
            0,
        ))
    }

    /// Select nearest occurrence pairs. Geometry semantics and validation are binder-owned.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph or field identity bounds are exceeded.
    pub fn nearest(
        &mut self,
        left: &RelationHandle,
        right: &RelationHandle,
        query: &ExprHandle,
        target: &ExprHandle,
        selection: KnnSelection,
    ) -> Result<RelationHandle> {
        self.own(&left.owner)?;
        self.own(&right.owner)?;
        self.own(&query.owner)?;
        self.own(&target.owner)?;
        let l = &self.outputs[left.id.0 as usize];
        let r = &self.outputs[right.id.0 as usize];
        let count = l
            .len()
            .checked_add(r.len())
            .ok_or(EngineError::LimitExceeded("fields"))?;
        self.capacity(1, count, 0)?;
        let outputs = l.iter().chain(r).copied().collect();
        Ok(self.push_relation(
            RelationKind::KnnJoin {
                left: left.id,
                right: right.id,
                query: query.id,
                target: target.id,
                selection,
                distance: KnnDistanceMode::Planar,
                absent: KnnAbsent::Skip,
            },
            outputs,
            0,
        ))
    }

    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn join(
        &mut self,
        left: &RelationHandle,
        right: &RelationHandle,
        join: EngineJoin,
        condition: &ExprHandle,
    ) -> Result<RelationHandle> {
        self.own(&left.owner)?;
        self.own(&right.owner)?;
        self.own(&condition.owner)?;
        let l = &self.outputs[left.id.0 as usize];
        let r = &self.outputs[right.id.0 as usize];
        let count = l
            .len()
            .checked_add(r.len())
            .ok_or(EngineError::LimitExceeded("fields"))?;
        self.capacity(1, count, 0)?;
        let outputs = l.iter().chain(r).copied().collect();
        Ok(self.push_relation(
            RelationKind::Join {
                left: left.id,
                right: right.id,
                join: match join {
                    EngineJoin::Inner => JoinKind::Inner,
                    EngineJoin::Left => JoinKind::Left,
                },
                condition: condition.id,
            },
            outputs,
            0,
        ))
    }

    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn project(
        &mut self,
        input: &RelationHandle,
        expressions: &[(&str, &ExprHandle)],
    ) -> Result<RelationHandle> {
        self.own(&input.owner)?;
        self.capacity(1, expressions.len(), 0)?;
        self.fresh_capacity(expressions.len())?;
        let mut bytes = 0usize;
        for (name, expression) in expressions {
            self.own(&expression.owner)?;
            bytes = bytes
                .checked_add(name.len())
                .ok_or(EngineError::LimitExceeded("payload"))?;
        }
        self.capacity(1, expressions.len(), bytes)?;
        let expressions = expressions
            .iter()
            .enumerate()
            .map(|(i, (name, expression))| NamedExpr {
                output: FieldId((self.next_field + i) as u32),
                name: (*name).into(),
                expression: expression.id,
            })
            .collect::<Vec<_>>();
        let outputs = expressions.iter().map(|e| e.output).collect();
        self.next_field += expressions.len();
        Ok(self.push_relation(
            RelationKind::Project {
                input: input.id,
                expressions,
            },
            outputs,
            bytes,
        ))
    }

    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn aggregate(
        &mut self,
        input: &RelationHandle,
        keys: &[(&str, &ExprHandle)],
        counts: &[(&str, EngineCount<'_>)],
    ) -> Result<RelationHandle> {
        self.own(&input.owner)?;
        let count = keys
            .len()
            .checked_add(counts.len())
            .ok_or(EngineError::LimitExceeded("fields"))?;
        self.capacity(1, count, 0)?;
        self.fresh_capacity(count)?;
        let mut bytes = 0usize;
        for (name, expression) in keys {
            self.own(&expression.owner)?;
            bytes = bytes
                .checked_add(name.len())
                .ok_or(EngineError::LimitExceeded("payload"))?;
        }
        for (name, count) in counts {
            if let EngineCount::Valid(expression) = count {
                self.own(&expression.owner)?;
            }
            bytes = bytes
                .checked_add(name.len())
                .ok_or(EngineError::LimitExceeded("payload"))?;
        }
        self.capacity(1, count, bytes)?;
        let outputs = (0..count)
            .map(|i| FieldId((self.next_field + i) as u32))
            .collect::<Vec<_>>();
        let aggregates = counts
            .iter()
            .enumerate()
            .map(|(i, (name, count))| AggregateExpr {
                output: outputs[keys.len() + i],
                name: (*name).into(),
                aggregate: match count {
                    EngineCount::Rows => AggregateKind::CountRows,
                    EngineCount::Valid(expression) => AggregateKind::CountValid {
                        expression: expression.id,
                    },
                },
                distinct: false,
                filter: None,
                order: vec![],
            })
            .collect();
        let keys = keys
            .iter()
            .enumerate()
            .map(|(i, (name, expression))| NamedExpr {
                output: outputs[i],
                name: (*name).into(),
                expression: expression.id,
            })
            .collect();
        self.next_field += count;
        Ok(self.push_relation(
            RelationKind::Aggregate {
                input: input.id,
                keys,
                aggregates,
            },
            outputs,
            bytes,
        ))
    }

    /// Preserve the complete input schema while defining an explicit
    /// lexicographic row order from typed expression occurrences.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn sort(
        &mut self,
        input: &RelationHandle,
        keys: &[(&ExprHandle, SortDirection, NullPlacement)],
    ) -> Result<RelationHandle> {
        self.own(&input.owner)?;
        for (expression, _, _) in keys {
            self.own(&expression.owner)?;
        }
        let outputs = self.outputs[input.id.0 as usize].clone();
        self.capacity(1, outputs.len(), 0)?;
        Ok(self.push_relation(
            RelationKind::Sort {
                input: input.id,
                keys: keys
                    .iter()
                    .map(|(expression, direction, nulls)| SortExpr {
                        expression: expression.id,
                        direction: *direction,
                        nulls: *nulls,
                    })
                    .collect(),
            },
            outputs,
            0,
        ))
    }

    /// Apply a bounded row count without changing the input schema.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder, or
    /// `LimitExceeded` when graph, field identity or payload bounds are exceeded.
    pub fn limit(&mut self, input: &RelationHandle, count: u64) -> Result<RelationHandle> {
        self.own(&input.owner)?;
        let outputs = self.outputs[input.id.0 as usize].clone();
        self.capacity(1, outputs.len(), 0)?;
        Ok(self.push_relation(
            RelationKind::Limit {
                input: input.id,
                count,
            },
            outputs,
            0,
        ))
    }

    /// Consume this builder and bind its relational root. This method returns
    /// the binder's complete outcome, including missing parameter declarations.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder. Binding
    /// failures are returned inside `BindingOutcome`.
    pub fn bind(self, root: &RelationHandle) -> Result<BindingOutcome> {
        self.own(&root.owner)?;
        let input = NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: self.relations,
            expressions: self.expressions,
            root: Root::Relation { relation: root.id },
        };
        Ok(cugeo_geometry_plan::bind(
            &input,
            self.schema,
            self.environment,
            self.limits,
        ))
    }

    /// Bind the root's input relations and demanded expressions, including call
    /// arguments, with unchanged identities, declarations and environment. The
    /// builder retains its handles and allocation charges; the canonical binder
    /// supplies actual types, requirements and diagnostics under the same limits.
    pub(crate) fn inspect(&self, root: &RelationHandle) -> Result<BindingOutcome> {
        self.own(&root.owner)?;
        let mut relations = vec![false; self.relations.len()];
        let mut expressions = vec![false; self.expressions.len()];
        let mut pending_relations = vec![root.id];
        let mut pending_expressions = vec![];
        while let Some(id) = pending_relations.pop() {
            if std::mem::replace(&mut relations[id.0 as usize], true) {
                continue;
            }
            let kind = &self.relations[id.0 as usize].kind;
            pending_relations.extend(kind.inputs());
            pending_expressions.extend(kind.expressions());
        }
        while let Some(id) = pending_expressions.pop() {
            if std::mem::replace(&mut expressions[id.0 as usize], true) {
                continue;
            }
            if let ExprKind::Call { arguments, .. } = &self.expressions[id.0 as usize].kind {
                pending_expressions.extend(arguments);
            }
        }
        Ok(cugeo_geometry_plan::bind(
            &NormalizedPlan {
                schema_digest: cugeo_geometry_plan::plan_schema_digest(),
                relations: self
                    .relations
                    .iter()
                    .zip(relations)
                    .filter(|(_, keep)| *keep)
                    .map(|(relation, _)| relation.clone())
                    .collect(),
                expressions: self
                    .expressions
                    .iter()
                    .zip(expressions)
                    .filter(|(_, keep)| *keep)
                    .map(|(expression, _)| expression.clone())
                    .collect(),
                root: Root::Relation { relation: root.id },
            },
            self.schema,
            self.environment,
            self.limits,
        ))
    }

    pub(crate) fn scalar_types(
        &self,
        root: &RelationHandle,
    ) -> Result<std::result::Result<ScalarTypes<'a>, BindingOutcome>> {
        let outcome = self.inspect(root)?;
        let BindingOutcome::Bound { plan, .. } = outcome else {
            return Ok(Err(outcome));
        };
        let expressions =
            match ExpressionTypes::new(&plan, self.schema, self.environment, self.limits) {
                Ok(types) => types,
                Err(diagnostic) => {
                    return Ok(Err(BindingOutcome::Invalid {
                        diagnostics: vec![diagnostic],
                    }))
                }
            };
        Ok(Ok(ScalarTypes {
            owner: self.owner.clone(),
            fields: plan
                .graph()
                .result
                .fields
                .iter()
                .map(|f| f.value_type.clone())
                .collect(),
            expressions,
        }))
    }

    /// Resolve only unseen expression nodes in this verified row scope. Facts
    /// stay local to the owning builder; final binding checks the complete graph.
    pub(crate) fn expression_type(
        &self,
        expression: &ExprHandle,
        types: &mut ScalarTypes<'_>,
    ) -> Result<std::result::Result<ValueType, Diagnostic>> {
        self.own(&expression.owner)?;
        self.own(&types.owner)?;
        let mut pending = vec![(expression.id, false)];
        while let Some((id, finish)) = pending.pop() {
            if types.expressions.get(id).is_some() {
                continue;
            }
            let node = &self.expressions[id.0 as usize];
            if finish {
                if let Err(diagnostic) = types.expressions.push(node) {
                    return Ok(Err(diagnostic));
                }
            } else {
                pending.push((id, true));
                if let ExprKind::Call { arguments, .. } = &node.kind {
                    pending.extend(arguments.iter().rev().map(|id| (*id, false)));
                }
            }
        }
        Ok(Ok(types
            .expressions
            .get(expression.id)
            .expect("resolved expression")
            .clone()))
    }

    /// Bind an explicit vector occurrence domain. This adapter never resolves
    /// external indices or infers alignment; those remain host acquisition work.
    ///
    /// # Errors
    /// Returns a foreign-owner error for handles from another builder. Binding
    /// failures are returned inside `BindingOutcome`.
    pub fn bind_pairs(
        self,
        left: &RelationHandle,
        right: &RelationHandle,
        expression: &ExprHandle,
        policy: PairPolicy,
        nulls: NullConversion,
    ) -> Result<BindingOutcome> {
        self.own(&left.owner)?;
        self.own(&right.owner)?;
        self.own(&expression.owner)?;
        let input = NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: self.relations,
            expressions: self.expressions,
            root: Root::Evaluate {
                left: Some(left.id),
                right: Some(right.id),
                expression: expression.id,
                policy,
                nulls,
            },
        };
        Ok(cugeo_geometry_plan::bind(
            &input,
            self.schema,
            self.environment,
            self.limits,
        ))
    }

    fn own(&self, owner: &Arc<()>) -> Result<()> {
        if Arc::ptr_eq(&self.owner, owner) {
            Ok(())
        } else {
            Err(EngineError::ForeignHandle)
        }
    }

    fn capacity(&self, nodes: usize, fields: usize, payload: usize) -> Result<()> {
        let total = self
            .relations
            .len()
            .checked_add(self.expressions.len())
            .and_then(|n| n.checked_add(self.argument_slots))
            .and_then(|n| n.checked_add(nodes));
        if total.is_none_or(|n| n > self.limits.nodes || n > u32::MAX as usize) {
            return Err(EngineError::LimitExceeded("nodes"));
        }
        if self
            .field_slots
            .checked_add(fields)
            .is_none_or(|n| n > self.limits.fields)
        {
            return Err(EngineError::LimitExceeded("fields"));
        }
        if self
            .payload_bytes
            .checked_add(payload)
            .is_none_or(|n| n > self.limits.payload_bytes)
        {
            return Err(EngineError::LimitExceeded("payload"));
        }
        Ok(())
    }

    fn fresh_capacity(&self, count: usize) -> Result<()> {
        if self
            .next_field
            .checked_add(count)
            .is_none_or(|n| n > u32::MAX as usize)
        {
            Err(EngineError::LimitExceeded("field IDs"))
        } else {
            Ok(())
        }
    }

    fn push_relation(
        &mut self,
        kind: RelationKind,
        outputs: Vec<FieldId>,
        bytes: usize,
    ) -> RelationHandle {
        let id = RelationId(self.relations.len() as u32);
        self.field_slots += outputs.len();
        self.payload_bytes += bytes;
        self.relations.push(Relation {
            literal_boundary: false,
            id,
            kind,
            presentation: Presentation::default(),
        });
        self.outputs.push(outputs);
        RelationHandle {
            owner: self.owner.clone(),
            id,
        }
    }

    fn push_expression(&mut self, kind: ExprKind, bytes: usize) -> ExprHandle {
        let id = ExprId(self.expressions.len() as u32);
        if let ExprKind::Call { arguments, .. } = &kind {
            self.argument_slots += arguments.len();
        }
        self.payload_bytes += bytes;
        self.expressions.push(Expression {
            id,
            kind,
            presentation: Presentation::default(),
        });
        ExprHandle {
            owner: self.owner.clone(),
            id,
        }
    }
}

#[cfg(test)]
mod tests;

pub(crate) fn json_bytes(value: &impl serde::Serialize, limit: usize) -> Result<usize> {
    struct Counter {
        bytes: usize,
        limit: usize,
    }
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let next = self
                .bytes
                .checked_add(bytes.len())
                .filter(|n| *n <= self.limit)
                .ok_or_else(|| std::io::Error::other("payload budget"))?;
            self.bytes = next;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter { bytes: 0, limit };
    serde_json::to_writer(&mut counter, value)
        .map_err(|_| EngineError::LimitExceeded("payload"))?;
    Ok(counter.bytes)
}
