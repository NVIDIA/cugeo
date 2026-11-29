// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) struct GraphIndex<'a> {
    pub(super) relations: BTreeMap<RelationId, &'a BoundRelation>,
    pub(super) expressions: BTreeMap<OccurrenceId, &'a BoundExpression>,
    pub(super) requirements: BTreeMap<RequirementId, &'a Requirement>,
    fields: BTreeSet<FieldId>,
    inputs: BTreeSet<&'a str>,
    parameters: BTreeSet<&'a str>,
    host_tokens: BTreeSet<&'a str>,
    pub(super) pairing: Option<&'a PairingRelation>,
}

impl<'a> GraphIndex<'a> {
    pub(super) fn validate(
        graph: &'a PlanGraph,
        limits: PhysicalLimits,
    ) -> Result<Self, ContractError> {
        let subjects = graph
            .relations
            .len()
            .checked_add(graph.expressions.len())
            .and_then(|count| count.checked_add(graph.requirements.len()))
            .and_then(|count| count.checked_add(1))
            .ok_or_else(|| ContractError::limit("canonical graph", "subject count overflow"))?;
        if subjects > limits.assignments()
            || subjects > limits.operators()
            || subjects > limits.stages() as usize
            || subjects > limits.boundaries() as usize
        {
            return Err(ContractError::limit(
                "canonical graph",
                "one-stage-per-subject physical compiler limits would be exceeded",
            ));
        }
        let mut relations = BTreeMap::new();
        let mut expressions = BTreeMap::new();
        let mut requirements = BTreeMap::new();
        let mut fields = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut parameters = BTreeSet::new();
        let mut host_tokens = BTreeSet::new();

        for relation in &graph.relations {
            if relations.insert(relation.id, relation).is_some() {
                return Err(ContractError::duplicate("relation", relation.id));
            }
            let mut local_fields = BTreeSet::new();
            for field in &relation.fields {
                if !local_fields.insert(field.field.id) {
                    return Err(ContractError::duplicate("relation field", field.field.id));
                }
                fields.insert(field.field.id);
            }
            if relation
                .active_geometry
                .is_some_and(|field| !local_fields.contains(&field))
            {
                return Err(ContractError::dangling(
                    "active geometry field",
                    relation.active_geometry.expect("checked Some"),
                ));
            }
            if let BoundRelationKind::Read { input, host } = &relation.kind {
                inputs.insert(input.as_str());
                if let Some(host) = host {
                    host_tokens.insert(host.token.as_str());
                }
            }
        }
        for expression in &graph.expressions {
            if expressions.insert(expression.id, expression).is_some() {
                return Err(ContractError::duplicate("occurrence", expression.id));
            }
            if let BoundExprKind::Parameter { name } = &expression.kind {
                parameters.insert(name.as_str());
            }
        }
        for requirement in &graph.requirements {
            if requirements.insert(requirement.id, requirement).is_some() {
                return Err(ContractError::duplicate("requirement", requirement.id));
            }
        }
        validate_internal_requirement_profiles(requirements.values().copied())?;
        let index = Self {
            relations,
            expressions,
            requirements,
            fields,
            inputs,
            parameters,
            host_tokens,
            pairing: graph.pairing.as_ref(),
        };
        index.validate_references(graph, limits)?;
        Ok(index)
    }

    fn validate_references(
        &self,
        graph: &PlanGraph,
        limits: PhysicalLimits,
    ) -> Result<(), ContractError> {
        let mut relation_edges = BTreeMap::new();
        let mut expression_edges = BTreeMap::new();
        let mut total_edges = 0usize;
        for relation in self.relations.values() {
            let (relation_dependencies, occurrences): (Vec<_>, Vec<_>) =
                (relation.kind.inputs(), relation.kind.occurrences());
            for dependency in &relation_dependencies {
                self.require_relation(*dependency)?;
            }
            for occurrence in &occurrences {
                self.require_occurrence(*occurrence)?;
            }
            validate_row_identity(relation, self)?;
            self.validate_relation_fields(relation)?;
            total_edges = add_edges(
                total_edges,
                relation_dependencies.len() + occurrences.len(),
                limits,
            )?;
            relation_edges.insert(relation.id, relation_dependencies);
        }
        for expression in self.expressions.values() {
            validate_domain(&expression.domain, self)?;
            let dependencies = match &expression.kind {
                BoundExprKind::Call { arguments, .. } => arguments.clone(),
                _ => vec![],
            };
            for dependency in &dependencies {
                self.require_occurrence(*dependency)?;
            }
            if let BoundExprKind::Field { field } = expression.kind {
                self.validate_field_domain(field, &expression.value_type, &expression.domain)?;
            }
            total_edges = add_edges(total_edges, dependencies.len(), limits)?;
            expression_edges.insert(expression.id, dependencies);
        }
        for requirement in self.requirements.values() {
            validate_domain(&requirement.domain, self)?;
            if let Some(occurrence) = requirement.occurrence {
                self.require_occurrence(occurrence)?;
            }
            match &requirement.guard {
                Guard::Always => {}
                Guard::OperandsNonNull { operands } => {
                    for occurrence in operands {
                        self.require_occurrence(*occurrence)?;
                    }
                    total_edges = add_edges(total_edges, operands.len(), limits)?;
                }
            }
            self.validate_subject(&requirement.subject)?;
            self.validate_dependencies(&requirement.dependencies)?;
            if requirement.profile.is_empty() || requirement.profile_digest.is_missing() {
                return Err(ContractError::internal(
                    ContractErrorCode::InvalidRequirement,
                    requirement.id.to_string(),
                    "requirement profile and version must be present",
                ));
            }
        }
        match &graph.root {
            BoundRoot::Relation { relation } => {
                let relation = self.require_relation(*relation)?;
                if graph.result.shape != relation.shape
                    || graph.result.fields
                        != relation
                            .fields
                            .iter()
                            .map(|field| field.field.clone())
                            .collect::<Vec<_>>()
                    || graph.result.scalar_type.is_some()
                {
                    return Err(ContractError::internal(
                        ContractErrorCode::InvalidResult,
                        "result",
                        "relation root and result shape/fields must agree exactly",
                    ));
                }
            }
            BoundRoot::Evaluate {
                expression, domain, ..
            } => {
                let expression = self.require_occurrence(*expression)?;
                validate_domain(domain, self)?;
                if &expression.domain != domain
                    || graph.result.scalar_type.as_ref() != Some(&expression.value_type)
                    || !graph.result.fields.is_empty()
                {
                    return Err(ContractError::internal(
                        ContractErrorCode::InvalidResult,
                        "result",
                        "evaluation root, domain, scalar type, and result fields must agree exactly",
                    ));
                }
            }
        }
        if graph.result.multiplicity.is_empty()
            || graph.result.order.is_empty()
            || graph
                .result
                .restoration
                .as_ref()
                .is_some_and(String::is_empty)
        {
            return Err(ContractError::internal(
                ContractErrorCode::InvalidResult,
                "result",
                "result multiplicity/order/restoration text must be nonempty when present",
            ));
        }
        validate_acyclic(&relation_edges, "relation")?;
        validate_acyclic(&expression_edges, "occurrence")?;
        Ok(())
    }

    fn validate_relation_fields(&self, relation: &BoundRelation) -> Result<(), ContractError> {
        for field in &relation.fields {
            match &field.lineage {
                FieldLineage::Window {
                    relation: input,
                    arguments,
                } => {
                    // The Window that computes the field, which relations
                    // above it (Sort, Filter, another Window) pass through.
                    if !self.has_window_origin(field.field.id, *input, arguments) {
                        return Err(ContractError::dangling(
                            "window field lineage",
                            field.field.id,
                        ));
                    }
                    for argument in arguments {
                        self.require_occurrence(*argument)?;
                    }
                }
                FieldLineage::Input { input, field } => {
                    // `field` is an external schema id, not a canonical output
                    // id. A graph DTO has no external schema catalog against
                    // which to resolve it; canonical authority performed that
                    // binding before this descriptive derivation.
                    if !self.inputs.contains(input.as_str()) {
                        return Err(ContractError::dangling("input field lineage", field));
                    }
                }
                FieldLineage::Expression { occurrence } => {
                    let expression = self.require_occurrence(*occurrence)?;
                    // A null-extending join or a scalar subquery carries the
                    // occurrence's values or NULL: the field may be nullable
                    // where the occurrence is not, never the reverse.
                    if !same_data_type_modulo_per_value_sources(
                        &expression.value_type.data,
                        &field.field.value_type.data,
                    ) || (expression.value_type.nullable && !field.field.value_type.nullable)
                    {
                        return Err(ContractError::internal(
                            ContractErrorCode::TypeMismatch,
                            field.field.id.to_string(),
                            "expression lineage type differs from output field type",
                        ));
                    }
                    if !self.per_value_sources_follow(
                        &expression.value_type.data,
                        &field.field.value_type.data,
                        relation,
                    ) {
                        return Err(ContractError::internal(
                            ContractErrorCode::TypeMismatch,
                            field.field.id.to_string(),
                            "per-value property source differs from the field the expression's source maps to",
                        ));
                    }
                }
                FieldLineage::Count {
                    relation: counted_relation,
                    argument,
                } => {
                    if !self.has_aggregate_origin(
                        field.field.id,
                        *counted_relation,
                        *argument,
                        BoundAggregateFunction::Count,
                    ) {
                        return Err(ContractError::internal(
                            ContractErrorCode::InvalidAggregate,
                            field.field.id.to_string(),
                            "count lineage must name its canonical aggregate origin",
                        ));
                    }
                    if let Some(argument) = argument {
                        self.require_occurrence(*argument)?;
                    }
                    if field.field.value_type != ValueType::int64(false) {
                        return Err(ContractError::internal(
                            ContractErrorCode::TypeMismatch,
                            field.field.id.to_string(),
                            "count output must be non-null Int64",
                        ));
                    }
                }
                FieldLineage::Average {
                    relation: averaged_relation,
                    argument,
                } => {
                    if !self.has_aggregate_origin(
                        field.field.id,
                        *averaged_relation,
                        Some(*argument),
                        BoundAggregateFunction::Average,
                    ) {
                        return Err(ContractError::internal(
                            ContractErrorCode::InvalidAggregate,
                            field.field.id.to_string(),
                            "average lineage must name its canonical aggregate origin",
                        ));
                    }
                    let argument_type = self.require_occurrence(*argument)?.value_type.clone();
                    average_contract(argument_type, field.field.value_type.clone())?;
                }
                FieldLineage::CollectGeometry {
                    relation: collected_relation,
                    argument,
                } => {
                    if !self.has_aggregate_origin(
                        field.field.id,
                        *collected_relation,
                        Some(*argument),
                        BoundAggregateFunction::CollectGeometry,
                    ) {
                        return Err(ContractError::internal(
                            ContractErrorCode::InvalidAggregate,
                            field.field.id.to_string(),
                            "geometry collection lineage must name its canonical aggregate origin",
                        ));
                    }
                    let argument_type = self.require_occurrence(*argument)?.value_type.clone();
                    geometry_collect_contract(argument_type, field.field.value_type.clone())?;
                }
                FieldLineage::UnionGeometry {
                    relation: united_relation,
                    argument,
                } => {
                    if !self.has_aggregate_origin(
                        field.field.id,
                        *united_relation,
                        Some(*argument),
                        BoundAggregateFunction::UnionGeometry,
                    ) {
                        return Err(ContractError::internal(
                            ContractErrorCode::InvalidAggregate,
                            field.field.id.to_string(),
                            "geometry union lineage must name its canonical aggregate origin",
                        ));
                    }
                    let argument_type = self.require_occurrence(*argument)?.value_type.clone();
                    geometry_union_contract(argument_type, field.field.value_type.clone())?;
                }
                FieldLineage::Sum {
                    relation: aggregated_relation,
                    argument,
                }
                | FieldLineage::Min {
                    relation: aggregated_relation,
                    argument,
                }
                | FieldLineage::Max {
                    relation: aggregated_relation,
                    argument,
                } => {
                    let function = match &field.lineage {
                        FieldLineage::Sum { .. } => BoundAggregateFunction::Sum,
                        FieldLineage::Min { .. } => BoundAggregateFunction::Min,
                        _ => BoundAggregateFunction::Max,
                    };
                    if !self.has_aggregate_origin(
                        field.field.id,
                        *aggregated_relation,
                        Some(*argument),
                        function,
                    ) {
                        return Err(ContractError::internal(
                            ContractErrorCode::InvalidAggregate,
                            field.field.id.to_string(),
                            "SUM, MIN and MAX lineage must name its canonical aggregate origin",
                        ));
                    }
                    let argument_type = self.require_occurrence(*argument)?.value_type.clone();
                    value_aggregate_contract(
                        value_aggregate_kind(function),
                        argument_type,
                        field.field.value_type.clone(),
                    )?;
                }
            }
        }
        if let BoundRelationKind::Aggregate {
            input,
            keys,
            aggregates,
        } = &relation.kind
        {
            let fields: BTreeMap<_, _> = relation
                .fields
                .iter()
                .map(|field| (field.field.id, field))
                .collect();
            let mut outputs = BTreeSet::new();
            for aggregate in aggregates {
                if !outputs.insert(aggregate.output) {
                    return Err(ContractError::duplicate(
                        "aggregate output",
                        aggregate.output,
                    ));
                }
                let Some(field) = fields.get(&aggregate.output) else {
                    return Err(ContractError::dangling(
                        "aggregate output",
                        aggregate.output,
                    ));
                };
                let exact = match aggregate.function {
                    BoundAggregateFunction::Count => {
                        field.field.value_type == ValueType::int64(false)
                            && field.lineage
                                == (FieldLineage::Count {
                                    relation: *input,
                                    argument: aggregate.argument,
                                })
                    }
                    BoundAggregateFunction::Average => {
                        let Some(argument) = aggregate.argument else {
                            return Err(ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "AVG must retain one canonical argument",
                            ));
                        };
                        field.lineage
                            == (FieldLineage::Average {
                                relation: *input,
                                argument,
                            })
                            && average_contract(
                                self.require_occurrence(argument)?.value_type.clone(),
                                field.field.value_type.clone(),
                            )
                            .is_ok()
                    }
                    BoundAggregateFunction::CollectGeometry => {
                        let Some(argument) = aggregate.argument else {
                            return Err(ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "ST_Collect must retain one canonical argument",
                            ));
                        };
                        field.lineage
                            == (FieldLineage::CollectGeometry {
                                relation: *input,
                                argument,
                            })
                            && geometry_collect_contract(
                                self.require_occurrence(argument)?.value_type.clone(),
                                field.field.value_type.clone(),
                            )
                            .is_ok()
                    }
                    BoundAggregateFunction::UnionGeometry => {
                        let Some(argument) = aggregate.argument else {
                            return Err(ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "ST_Union must retain one canonical argument",
                            ));
                        };
                        field.lineage
                            == (FieldLineage::UnionGeometry {
                                relation: *input,
                                argument,
                            })
                            && geometry_union_contract(
                                self.require_occurrence(argument)?.value_type.clone(),
                                field.field.value_type.clone(),
                            )
                            .is_ok()
                    }
                    BoundAggregateFunction::Sum
                    | BoundAggregateFunction::Min
                    | BoundAggregateFunction::Max => {
                        let Some(argument) = aggregate.argument else {
                            return Err(ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "SUM, MIN and MAX must retain one canonical argument",
                            ));
                        };
                        let lineage = match aggregate.function {
                            BoundAggregateFunction::Sum => FieldLineage::Sum {
                                relation: *input,
                                argument,
                            },
                            BoundAggregateFunction::Min => FieldLineage::Min {
                                relation: *input,
                                argument,
                            },
                            _ => FieldLineage::Max {
                                relation: *input,
                                argument,
                            },
                        };
                        field.lineage == lineage
                            && value_aggregate_contract(
                                value_aggregate_kind(aggregate.function),
                                self.require_occurrence(argument)?.value_type.clone(),
                                field.field.value_type.clone(),
                            )
                            .is_ok()
                    }
                };
                if !exact {
                    return Err(ContractError::internal(
                        ContractErrorCode::InvalidAggregate,
                        aggregate.output.to_string(),
                        "aggregate function, exact argument/output types, and lineage must agree",
                    ));
                }
            }
            // Keys alone group as DISTINCT does; a keyless Aggregate needs an
            // aggregate to compute.
            if aggregates.is_empty() && keys.is_empty() {
                return Err(ContractError::internal(
                    ContractErrorCode::InvalidAggregate,
                    relation.id.to_string(),
                    "aggregate relation must retain a grouping key or an aggregate",
                ));
            }
        }
        Ok(())
    }

    /// Whether each per-value property source of `field_data` is a field of
    /// `relation` that is, or copies, the source its property of
    /// `expression_data` names: a projection rewrites a source to the output
    /// field that passes it through. The two types agree on everything else
    /// (`same_data_type_modulo_per_value_sources`).
    fn per_value_sources_follow(
        &self,
        expression_data: &DataType,
        field_data: &DataType,
        relation: &BoundRelation,
    ) -> bool {
        let (DataType::Geometry(expression) | DataType::Geography(expression)) = expression_data
        else {
            return true;
        };
        let (DataType::Geometry(field) | DataType::Geography(field)) = field_data else {
            return true;
        };
        expression
            .properties
            .iter()
            .zip(&field.properties)
            .all(
                |(expression, field)| match (&expression.value, &field.value) {
                    (PropertyState::PerValue(source), PropertyState::PerValue(copy)) => {
                        self.is_or_copies_field(relation, *copy, *source)
                    }
                    _ => true,
                },
            )
    }

    /// Whether `copy` is a field of `relation` that is `source` or passes
    /// the expression `Field { source }` through.
    fn is_or_copies_field(&self, relation: &BoundRelation, copy: FieldId, source: FieldId) -> bool {
        relation.fields.iter().any(|candidate| {
            candidate.field.id == copy
                && (copy == source
                    || matches!(
                        &candidate.lineage,
                        FieldLineage::Expression { occurrence }
                            if self.expressions.get(occurrence).is_some_and(|passed| {
                                passed.kind == BoundExprKind::Field { field: source }
                            })
                    ))
        })
    }

    fn has_aggregate_origin(
        &self,
        output: FieldId,
        input: RelationId,
        argument: Option<OccurrenceId>,
        function: BoundAggregateFunction,
    ) -> bool {
        self.relations.values().any(|relation| {
            let BoundRelationKind::Aggregate {
                input: aggregate_input,
                aggregates,
                ..
            } = &relation.kind
            else {
                return false;
            };
            *aggregate_input == input
                && aggregates.iter().any(|aggregate| {
                    aggregate.output == output
                        && aggregate.argument == argument
                        && aggregate.function == function
                })
        })
    }

    fn has_window_origin(
        &self,
        output: FieldId,
        input: RelationId,
        arguments: &[OccurrenceId],
    ) -> bool {
        self.relations.values().any(|relation| {
            matches!(
                &relation.kind,
                BoundRelationKind::Window { input: window_input, functions, .. }
                    if *window_input == input
                        && functions
                            .iter()
                            .any(|f| f.output == output && f.arguments == arguments)
            )
        })
    }

    fn validate_field_domain(
        &self,
        field: FieldId,
        value_type: &ValueType,
        domain: &EvaluationDomain,
    ) -> Result<(), ContractError> {
        let relations: Vec<_> = match domain {
            EvaluationDomain::Scalar => vec![],
            EvaluationDomain::Rows { relation } => vec![*relation],
            EvaluationDomain::JoinPairs { left, right, .. } => vec![*left, *right],
            EvaluationDomain::Pair { left, right, .. } => {
                left.iter().chain(right).copied().collect()
            }
        };
        let matches = relations.iter().any(|relation| {
            self.relations.get(relation).is_some_and(|relation| {
                relation.fields.iter().any(|candidate| {
                    candidate.field.id == field && candidate.field.value_type == *value_type
                })
            })
        });
        if !matches {
            return Err(ContractError::internal(
                ContractErrorCode::DanglingReference,
                field.to_string(),
                "field occurrence is absent from its exact evaluation domain or has a different type",
            ));
        }
        Ok(())
    }

    fn validate_subject(&self, subject: &Subject) -> Result<(), ContractError> {
        match subject {
            Subject::Field { field } if !self.fields.contains(field) => {
                Err(ContractError::dangling("requirement field", field))
            }
            Subject::Expression { occurrence } => self.require_occurrence(*occurrence).map(|_| ()),
            Subject::Relation { relation } => self.require_relation(*relation).map(|_| ()),
            Subject::Pairing { name } => {
                if self.pairing.is_none_or(|pairing| pairing.name != *name) {
                    Err(ContractError::internal(
                        ContractErrorCode::DanglingReference,
                        "requirement pairing",
                        "pairing subject does not match the graph pairing declaration",
                    ))
                } else {
                    Ok(())
                }
            }
            Subject::Field { .. } => Ok(()),
        }
    }

    fn validate_dependencies(&self, dependencies: &[Dependency]) -> Result<(), ContractError> {
        for dependency in dependencies {
            let valid = match dependency {
                Dependency::Input { name } => self.inputs.contains(name.as_str()),
                Dependency::Field { field } | Dependency::Interpretation { field, .. } => {
                    self.fields.contains(field)
                }
                Dependency::Pairing { name } => {
                    self.pairing.is_some_and(|pairing| pairing.name == *name)
                }
                Dependency::Parameter { name } => self.parameters.contains(name.as_str()),
                Dependency::Host { token } => self.host_tokens.contains(token.as_str()),
            };
            if !valid {
                return Err(ContractError::internal(
                    ContractErrorCode::DanglingReference,
                    "requirement dependency",
                    format!("canonical dependency {dependency:?} is not declared by the graph"),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn require_relation(
        &self,
        id: RelationId,
    ) -> Result<&'a BoundRelation, ContractError> {
        self.relations
            .get(&id)
            .copied()
            .ok_or_else(|| ContractError::dangling("relation", id))
    }

    fn require_occurrence(&self, id: OccurrenceId) -> Result<&'a BoundExpression, ContractError> {
        self.expressions
            .get(&id)
            .copied()
            .ok_or_else(|| ContractError::dangling("occurrence", id))
    }
}

/// Whether `expression` and `field` are one type when the field ids that
/// per-value properties name are set aside: those ids belong to the scope of
/// the relation that holds the type.
fn same_data_type_modulo_per_value_sources(expression: &DataType, field: &DataType) -> bool {
    match (expression, field) {
        (DataType::Geometry(expression), DataType::Geometry(field))
        | (DataType::Geography(expression), DataType::Geography(field)) => {
            expression.families == field.families
                && expression.axes == field.axes
                && expression.may_be_empty == field.may_be_empty
                && expression.properties.len() == field.properties.len()
                && expression
                    .properties
                    .iter()
                    .zip(&field.properties)
                    .all(|(expression, field)| {
                        expression.id == field.id
                            && expression.definition_digest == field.definition_digest
                            && expression.affects_meaning == field.affects_meaning
                            && match (&expression.value, &field.value) {
                                (PropertyState::PerValue(_), PropertyState::PerValue(_)) => true,
                                (expression, field) => expression == field,
                            }
                    })
        }
        _ => expression == field,
    }
}
