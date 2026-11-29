// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn fused_top_k_relations<'a>(
    graph: &'a PlanGraph,
    index: &GraphIndex<'a>,
) -> Result<BTreeMap<RelationId, &'a BoundRelation>, ContractError> {
    let mut result = BTreeMap::new();
    let mut consumed_sorts = BTreeSet::new();
    for relation in index.relations.values() {
        let BoundRelationKind::Limit { input, .. } = relation.kind else {
            continue;
        };
        let sort = index.require_relation(input)?;
        if !matches!(sort.kind, BoundRelationKind::Sort { .. }) {
            continue;
        }
        if !consumed_sorts.insert(sort.id) {
            return Err(ContractError::missing_capability(
                ContractErrorCode::InvalidCapabilityContract,
                relation.id.to_string(),
                "TopK Sort must have one Limit consumer with an identical schema",
            ));
        }
        if sort.fields != relation.fields {
            return Err(ContractError::internal(
                ContractErrorCode::InvalidCapabilityContract,
                relation.id.to_string(),
                "TopK Sort must have one Limit consumer with an identical schema",
            ));
        }
        result.insert(relation.id, sort);
    }
    for sort in index
        .relations
        .values()
        .filter(|relation| matches!(relation.kind, BoundRelationKind::Sort { .. }))
    {
        let consumers = graph
            .relations
            .iter()
            .filter(|relation| canonical_relation_inputs(&relation.kind).contains(&sort.id))
            .count();
        if consumed_sorts.contains(&sort.id) && consumers != 1 {
            return Err(ContractError::missing_capability(
                ContractErrorCode::InvalidCapabilityContract,
                sort.id.to_string(),
                "a TopK Sort must be consumed exactly once by its adjacent Limit",
            ));
        }
    }
    Ok(result)
}

pub(super) fn top_k_requirement(
    limit_relation: &BoundRelation,
    sort_relation: &BoundRelation,
    index: &GraphIndex<'_>,
    target: ContractTarget,
    limits: CapabilityLimits,
) -> Result<RequiredCapability, ContractError> {
    let BoundRelationKind::Limit {
        input: sort_id,
        count,
    } = limit_relation.kind
    else {
        unreachable!("fused TopK map is keyed by Limit relations")
    };
    let BoundRelationKind::Sort { input, ref keys } = sort_relation.kind else {
        unreachable!("fused TopK map values are Sort relations")
    };
    if sort_id != sort_relation.id {
        return Err(ContractError::internal(
            ContractErrorCode::InvalidCapabilityContract,
            limit_relation.id.to_string(),
            "TopK relation identity must be valid",
        ));
    }
    let mut inputs = relation_values(input, index, target)?;
    inputs.extend(occurrence_values(
        &keys.iter().map(|key| key.expression).collect::<Vec<_>>(),
        index,
        target,
    )?);
    let outputs = values(
        limit_relation
            .fields
            .iter()
            .map(|field| &field.field.value_type),
        target,
    );
    let operation = OperatorContract::TopK {
        directions: keys.iter().map(|key| key.direction).collect(),
        nulls: keys.iter().map(|key| key.nulls).collect(),
        limit: count,
    };
    let contract = make_contract(
        operation,
        EvaluationDomainClass::Rows,
        inputs,
        outputs,
        NullContract::PreservesValidity,
        target,
        false,
        limits,
    )?;
    Ok(RequiredCapability {
        subject: RequiredSubject::Relation(limit_relation.id),
        source: limit_relation.presentation.source.clone(),
        canonical: CanonicalContractDetail::TopK {
            limit_relation: limit_relation.id,
            sort_relation: sort_relation.id,
            input,
            keys: keys.clone(),
            limit: count,
            shape: limit_relation.shape,
            fields: limit_relation
                .fields
                .iter()
                .map(|field| field.field.clone())
                .collect(),
            active_geometry: limit_relation.active_geometry,
            // The physical operator consumes the pre-Sort relation directly. Sort and Limit
            // preserve row identity, so normalize the fused boundary to that real input.
            row_identity: RowIdentity::Preserve { input },
        },
        contract,
    })
}

fn canonical_relation_inputs(kind: &BoundRelationKind) -> Vec<RelationId> {
    kind.inputs()
}

pub(super) fn relation_requirement(
    relation: &BoundRelation,
    index: &GraphIndex<'_>,
    target: ContractTarget,
    limits: CapabilityLimits,
) -> Result<RequiredCapability, ContractError> {
    let outputs = values(
        relation.fields.iter().map(|field| &field.field.value_type),
        target,
    );
    let (operation, domain, inputs, nulls) = match &relation.kind {
        BoundRelationKind::Window {
            input,
            partition,
            order,
            functions,
        } => {
            let mut inputs = relation_values(*input, index, target)?;
            inputs.extend(occurrence_values(partition, index, target)?);
            inputs.extend(occurrence_values(
                &order.iter().map(|key| key.expression).collect::<Vec<_>>(),
                index,
                target,
            )?);
            let order_values = occurrence_values(
                &order.iter().map(|key| key.expression).collect::<Vec<_>>(),
                index,
                target,
            )?;
            let mut contracts = Vec::with_capacity(functions.len());
            for function in functions {
                let arguments = occurrence_values(&function.arguments, index, target)?;
                let output = relation
                    .fields
                    .iter()
                    .find(|field| field.field.id == function.output)
                    .ok_or_else(|| {
                        ContractError::internal(
                            ContractErrorCode::InvalidAggregate,
                            function.output.to_string(),
                            "a window function's output is one of its relation's fields",
                        )
                    })?;
                let contract = capability::WindowFunctionContract {
                    kind: function.kind,
                    frame: function.frame,
                    arguments: arguments
                        .iter()
                        .map(|value| value.value_type().clone())
                        .collect(),
                    result: output.field.value_type.clone(),
                    range_key: match (&order_values[..], function.frame.unit) {
                        ([key], cugeo_geometry_plan::FrameUnit::Range)
                            if function.frame.start.offset().is_some()
                                || function.frame.end.offset().is_some() =>
                        {
                            Some(key.value_type().clone())
                        }
                        _ => None,
                    },
                };
                contract.validate().map_err(ContractError::capability)?;
                inputs.extend(arguments);
                contracts.push(contract);
            }
            (
                OperatorContract::Window {
                    partition_keys: partition.len(),
                    directions: order.iter().map(|key| key.direction).collect(),
                    nulls: order.iter().map(|key| key.nulls).collect(),
                    functions: contracts,
                },
                EvaluationDomain::Rows {
                    relation: relation.id,
                },
                inputs,
                NullContract::PreservesValidity,
            )
        }
        BoundRelationKind::Unit => (
            OperatorContract::Unit,
            EvaluationDomain::Rows {
                relation: relation.id,
            },
            vec![],
            NullContract::NotApplicable,
        ),
        BoundRelationKind::Read { .. } => (
            OperatorContract::Read,
            EvaluationDomain::Rows {
                relation: relation.id,
            },
            vec![],
            NullContract::PreservesValidity,
        ),
        BoundRelationKind::Project { expressions, .. } => (
            OperatorContract::Project,
            EvaluationDomain::Rows {
                relation: relation.id,
            },
            occurrence_values(expressions, index, target)?,
            NullContract::PreservesValidity,
        ),
        BoundRelationKind::Filter {
            input, condition, ..
        } => {
            let mut values = relation_values(*input, index, target)?;
            values.push(occurrence_value(*condition, index, target)?);
            (
                OperatorContract::Filter,
                EvaluationDomain::Rows {
                    relation: relation.id,
                },
                values,
                NullContract::FilterKeepsTrue,
            )
        }
        BoundRelationKind::Join {
            left,
            right,
            join,
            condition,
        } => {
            let mut values = relation_values(*left, index, target)?;
            values.extend(relation_values(*right, index, target)?);
            values.push(occurrence_value(*condition, index, target)?);
            (
                OperatorContract::RelationalJoin {
                    join: StableJoinKind::from(*join),
                },
                EvaluationDomain::JoinPairs {
                    join: relation.id,
                    left: *left,
                    right: *right,
                },
                values,
                NullContract::SqlThreeValued,
            )
        }
        BoundRelationKind::KnnJoin {
            left,
            right,
            query,
            target: target_operand,
            selection,
            distance,
            absent,
        } => {
            let mut values = relation_values(*left, index, target)?;
            values.extend(relation_values(*right, index, target)?);
            values.push(occurrence_value(*query, index, target)?);
            values.push(occurrence_value(*target_operand, index, target)?);
            (
                OperatorContract::KnnJoin {
                    selection: *selection,
                    distance: *distance,
                    stable_target_row_ties: true,
                    preserves_target_duplicates: true,
                },
                EvaluationDomain::JoinPairs {
                    join: relation.id,
                    left: *left,
                    right: *right,
                },
                values,
                match absent {
                    cugeo_geometry_plan::KnnAbsent::Skip => NullContract::KnnSkipsNullAndEmpty,
                    cugeo_geometry_plan::KnnAbsent::RankLast => {
                        NullContract::KnnRanksNullAndEmptyLast
                    }
                },
            )
        }
        BoundRelationKind::Aggregate {
            keys, aggregates, ..
        } => {
            let mut inputs = occurrence_values(keys, index, target)?;
            let mut contracts = Vec::with_capacity(aggregates.len());
            for aggregate in aggregates {
                let output = relation
                    .fields
                    .iter()
                    .find(|field| field.field.id == aggregate.output)
                    .ok_or_else(|| ContractError::dangling("aggregate output", aggregate.output))?;
                match aggregate.function {
                    BoundAggregateFunction::Count => {
                        let kind = if let Some(argument) = aggregate.argument {
                            inputs.push(occurrence_value(argument, index, target)?);
                            PhysicalCountKind::CountValid
                        } else {
                            PhysicalCountKind::CountRows
                        };
                        let lowering = match kind {
                            PhysicalCountKind::CountRows => target.count_rows_lowering,
                            PhysicalCountKind::CountValid => target.count_valid_lowering,
                        };
                        contracts.push(AggregateContract::Count {
                            contract: count_contract(kind, lowering)?,
                        });
                    }
                    BoundAggregateFunction::Average => {
                        let argument = aggregate.argument.ok_or_else(|| {
                            ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "AVG must retain one canonical argument occurrence",
                            )
                        })?;
                        let argument_value = occurrence_value(argument, index, target)?;
                        let contract = average_contract(
                            argument_value.value_type().clone(),
                            output.field.value_type.clone(),
                        )?;
                        inputs.push(argument_value);
                        contracts.push(AggregateContract::Average { contract });
                    }
                    BoundAggregateFunction::CollectGeometry => {
                        let argument = aggregate.argument.ok_or_else(|| {
                            ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "ST_Collect must retain one canonical Geometry argument occurrence",
                            )
                        })?;
                        let argument_value = occurrence_value(argument, index, target)?;
                        let contract = geometry_collect_contract(
                            argument_value.value_type().clone(),
                            output.field.value_type.clone(),
                        )?;
                        inputs.push(argument_value);
                        contracts.push(AggregateContract::CollectGeometry { contract });
                    }
                    BoundAggregateFunction::UnionGeometry => {
                        let argument = aggregate.argument.ok_or_else(|| {
                            ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "ST_Union must retain one canonical Geometry argument occurrence",
                            )
                        })?;
                        let argument_value = occurrence_value(argument, index, target)?;
                        let contract = geometry_union_contract(
                            argument_value.value_type().clone(),
                            output.field.value_type.clone(),
                        )?;
                        inputs.push(argument_value);
                        contracts.push(AggregateContract::UnionGeometry { contract });
                    }
                    BoundAggregateFunction::Sum
                    | BoundAggregateFunction::Min
                    | BoundAggregateFunction::Max => {
                        let argument = aggregate.argument.ok_or_else(|| {
                            ContractError::internal(
                                ContractErrorCode::InvalidAggregate,
                                aggregate.output.to_string(),
                                "SUM, MIN and MAX must retain one canonical argument occurrence",
                            )
                        })?;
                        let argument_value = occurrence_value(argument, index, target)?;
                        let contract = value_aggregate_contract(
                            value_aggregate_kind(aggregate.function),
                            argument_value.value_type().clone(),
                            output.field.value_type.clone(),
                        )?;
                        inputs.push(argument_value);
                        contracts.push(AggregateContract::Value { contract });
                    }
                }
            }
            (
                OperatorContract::Aggregate {
                    aggregates: contracts,
                },
                EvaluationDomain::Rows {
                    relation: relation.id,
                },
                inputs,
                NullContract::GroupNullsTogether,
            )
        }
        BoundRelationKind::Sort { input, keys } => {
            let mut inputs = relation_values(*input, index, target)?;
            inputs.extend(occurrence_values(
                &keys.iter().map(|key| key.expression).collect::<Vec<_>>(),
                index,
                target,
            )?);
            (
                OperatorContract::Sort {
                    directions: keys.iter().map(|key| key.direction).collect(),
                    nulls: keys.iter().map(|key| key.nulls).collect(),
                },
                EvaluationDomain::Rows {
                    relation: relation.id,
                },
                inputs,
                NullContract::PreservesValidity,
            )
        }
        BoundRelationKind::Limit { input, count } => (
            OperatorContract::Limit { count: *count },
            EvaluationDomain::Rows {
                relation: relation.id,
            },
            relation_values(*input, index, target)?,
            NullContract::PreservesValidity,
        ),
        BoundRelationKind::Scalarize { input } => (
            OperatorContract::Scalarize,
            EvaluationDomain::Rows {
                relation: relation.id,
            },
            relation_values(*input, index, target)?,
            NullContract::ScalarizeEmptyToNull,
        ),
    };
    let contract = make_contract(
        operation,
        domain_class(&domain),
        inputs,
        outputs,
        nulls,
        target,
        false,
        limits,
    )?;
    Ok(RequiredCapability {
        subject: RequiredSubject::Relation(relation.id),
        source: relation.presentation.source.clone(),
        canonical: CanonicalContractDetail::Relation {
            relation_kind: relation.kind.clone(),
            shape: relation.shape,
            fields: relation
                .fields
                .iter()
                .map(|field| field.field.clone())
                .collect(),
            active_geometry: relation.active_geometry,
            row_identity: relation.row_identity.clone(),
        },
        contract,
    })
}

pub(super) fn expression_requirement(
    expression: &BoundExpression,
    index: &GraphIndex<'_>,
    target: ContractTarget,
    limits: CapabilityLimits,
) -> Result<RequiredCapability, ContractError> {
    let (operation, inputs, nulls) = match &expression.kind {
        BoundExprKind::Field { .. } => (
            OperatorContract::Field,
            vec![target.value(&expression.value_type)],
            NullContract::PreservesValidity,
        ),
        BoundExprKind::Literal { .. } => (
            OperatorContract::Literal,
            vec![],
            NullContract::PreservesValidity,
        ),
        BoundExprKind::Parameter { .. } => (
            OperatorContract::Parameter,
            vec![],
            NullContract::PreservesValidity,
        ),
        BoundExprKind::Call {
            operation,
            overload,
            arguments,
            ..
        } => (
            OperatorContract::ScalarCall {
                operation: super::capability::OperationId::new(*operation),
                overload: overload.clone(),
                null_literal_operands: matches!(
                    (*operation, overload.as_str()),
                    (
                        cugeo_geometry_plan::catalog::Operation::CaseWhen,
                        "searched_geometry"
                    ) | (
                        cugeo_geometry_plan::catalog::Operation::Coalesce,
                        "coalesce_geometry"
                    )
                )
                .then(|| {
                    arguments
                        .iter()
                        .map(|id| {
                            index.expressions.get(id).is_some_and(|operand| {
                                matches!(
                                    operand.kind,
                                    BoundExprKind::Literal {
                                        value: cugeo_geometry_plan::Literal::Null
                                    }
                                )
                            })
                        })
                        .collect()
                }),
            },
            occurrence_values(arguments, index, target)?,
            operation_nulls(*operation),
        ),
    };
    let contract = make_contract(
        operation,
        domain_class(&expression.domain),
        inputs,
        vec![target.value(&expression.value_type)],
        nulls,
        target,
        false,
        limits,
    )?;
    Ok(RequiredCapability {
        subject: RequiredSubject::Occurrence(expression.id),
        source: expression.presentation.source.clone(),
        canonical: CanonicalContractDetail::Expression {
            origin: expression.origin,
            expression_kind: expression.kind.clone(),
            value_type: expression.value_type.clone(),
            domain: expression.domain.clone(),
            dependencies: expression.dependencies.clone(),
        },
        contract,
    })
}

pub(super) fn requirement_requirement(
    requirement: &Requirement,
    index: &GraphIndex<'_>,
    target: ContractTarget,
    limits: CapabilityLimits,
) -> Result<RequiredCapability, ContractError> {
    let guard = match &requirement.guard {
        Guard::Always => RequirementGuardContract::Always,
        Guard::OperandsNonNull { .. } => RequirementGuardContract::OperandsNonNull,
    };
    let requirement_contract = RequirementContract::try_new(
        StableRequirementKind::from(&requirement.kind),
        guard,
        requirement.profile.clone(),
        requirement.profile_digest,
        StableErrorPhase::from(requirement.error_phase.clone()),
        limits,
    )
    .map_err(ContractError::capability)?;
    let contract = make_contract(
        OperatorContract::RequirementValidation {
            requirements: vec![requirement_contract],
        },
        domain_class(&requirement.domain),
        vec![],
        vec![],
        NullContract::NotApplicable,
        target,
        false,
        limits,
    )?;
    Ok(RequiredCapability {
        subject: RequiredSubject::Requirement(requirement.id),
        source: requirement_source(requirement, index),
        canonical: CanonicalContractDetail::Requirement {
            requirement: requirement.clone(),
        },
        contract,
    })
}

pub(super) fn result_requirement(
    graph: &PlanGraph,
    index: &GraphIndex<'_>,
    target: ContractTarget,
    limits: CapabilityLimits,
) -> Result<RequiredCapability, ContractError> {
    let (domain, inputs, nulls, source) = match &graph.root {
        BoundRoot::Relation { relation } => (
            EvaluationDomain::Rows {
                relation: *relation,
            },
            relation_values(*relation, index, target)?,
            NullContract::PreservesValidity,
            index
                .relations
                .get(relation)
                .and_then(|relation| relation.presentation.source.clone()),
        ),
        BoundRoot::Evaluate {
            expression,
            domain,
            nulls,
        } => (
            domain.clone(),
            vec![occurrence_value(*expression, index, target)?],
            match nulls {
                NullConversion::Preserve => NullContract::PreservesValidity,
                // The canonical detail retains the exact NULL-to-FALSE policy;
                // this class requests SQL Boolean result conversion.
                NullConversion::False => NullContract::SqlThreeValued,
            },
            index
                .expressions
                .get(expression)
                .and_then(|expression| expression.presentation.source.clone()),
        ),
    };
    let wkb = constructor_wkb_fields(graph);
    let outputs = if let Some(value_type) = &graph.result.scalar_type {
        vec![target.value(value_type)]
    } else {
        graph
            .result
            .fields
            .iter()
            .map(|field| target.result_value(&field.value_type, wkb.contains(&field.id)))
            .collect::<Result<_, _>>()?
    };
    let contract = make_contract(
        OperatorContract::Result {
            shape: StableShape::from(graph.result.shape),
            multiplicity: graph.result.multiplicity.clone(),
            order: graph.result.order.clone(),
            restoration: graph.result.restoration.clone(),
        },
        domain_class(&domain),
        inputs,
        outputs,
        nulls,
        target,
        true,
        limits,
    )?;
    Ok(RequiredCapability {
        subject: RequiredSubject::Result,
        source,
        canonical: CanonicalContractDetail::Result {
            root: graph.root.clone(),
            result: graph.result.clone(),
        },
        contract,
    })
}
