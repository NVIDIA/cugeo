// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binding of relation operators (scans, filters, projections, joins, aggregates,
//! ordering, set operations) into `BoundRelation`s with checked field ownership.
//!
//! Does not own: expression binding (`expressions`), operation requirements
//! (`requirements`), or root/reachability checks (the parent module).

use super::*;

impl Binder<'_> {
    pub(super) fn relation(&mut self, r: &Relation) -> Result<BoundRelation> {
        // Charge carried output fields before copying them. A long chain of
        // wide projections/filters must not allocate quadratic schemas first.
        let output_fields = match &r.kind {
            RelationKind::Unit => 0,
            RelationKind::Read { fields, .. } => fields.len(),
            RelationKind::Project { expressions, .. } => expressions.len(),
            RelationKind::Filter { input, .. } => self.relations[input].fields.len(),
            RelationKind::Join { left, right, .. } => {
                self.relations[left].fields.len() + self.relations[right].fields.len()
            }
            RelationKind::KnnJoin { left, right, .. } => {
                self.relations[left].fields.len() + self.relations[right].fields.len()
            }
            RelationKind::Aggregate {
                keys, aggregates, ..
            } => keys.len() + aggregates.len(),
            RelationKind::Sort { input, .. } | RelationKind::Limit { input, .. } => {
                self.relations[input].fields.len()
            }
            RelationKind::Window {
                input, functions, ..
            } => self.relations[input].fields.len() + functions.len(),
            RelationKind::Scalarize { .. } => 1,
            RelationKind::Unsupported { .. } => 0,
        };
        self.charge(1 + output_fields + relation_deps(&r.kind).len())?;
        // Bound repeated type/property payloads before materializing carried
        // schemas. Node limits alone cannot bound a large property copied often.
        let mut carried_bytes = 0usize;
        for input in relation_deps(&r.kind) {
            carried_bytes = carried_bytes.saturating_add(wire::measured_size(
                &self.relations[&input].fields,
                self.limits.wire_bytes,
            )?);
        }
        self.charge_bytes(carried_bytes)?;
        let (kind, fields, shape, active_geometry, row_identity) = match &r.kind {
            RelationKind::Unit => (
                BoundRelationKind::Unit,
                vec![],
                Shape::Relation,
                None,
                RowIdentity::Unit { occurrence: r.id },
            ),
            RelationKind::Unsupported { construct } => {
                return Err(err(Code::UnsupportedConstruct, r.id, construct))
            }
            RelationKind::Read { input, fields } => {
                let schema = self
                    .schema
                    .inputs
                    .iter()
                    .find(|s| s.name == *input)
                    .ok_or_else(|| err(Code::MissingDeclaration, input, "input schema"))?;
                let mapping: BTreeMap<_, _> = fields.iter().map(|f| (f.source, f.output)).collect();
                if mapping.len() != fields.len() {
                    return Err(err(
                        Code::DuplicateId,
                        r.id,
                        "Read source field; duplicate via Project instead",
                    ));
                }
                let mut output = vec![];
                for binding in fields {
                    self.claim(binding.output)?;
                    let f = schema
                        .fields
                        .iter()
                        .find(|f| f.id == binding.source)
                        .ok_or_else(|| {
                            err(Code::DanglingReference, binding.source, "schema field")
                        })?;
                    self.charge_bytes(wire::measured_size(f, self.limits.wire_bytes)?)?;
                    let mut f = f.clone();
                    f.id = binding.output;
                    remap_properties(&mut f.value_type, &mapping)?;
                    output.push(BoundField {
                        field: f,
                        lineage: FieldLineage::Input {
                            input: input.clone(),
                            field: binding.source,
                        },
                    });
                }
                (
                    BoundRelationKind::Read {
                        input: input.clone(),
                        host: schema.host.clone(),
                    },
                    output,
                    schema.shape,
                    schema
                        .active_geometry
                        .and_then(|f| mapping.get(&f).copied()),
                    RowIdentity::Source {
                        input: input.clone(),
                        domain: schema.row_domain.clone(),
                        occurrence: r.id,
                    },
                )
            }
            RelationKind::Project { input, expressions } => {
                let scope = self.scope(*input, EvaluationDomain::Rows { relation: *input })?;
                let mut fields = vec![];
                let mut bound = vec![];
                let mut mapping = BTreeMap::new();
                for e in expressions {
                    self.claim(e.output)?;
                    let id = self.expression(e.expression, &scope)?;
                    self.charge_bytes(wire::measured_size(
                        &self.expressions[id.0 as usize].value_type,
                        self.limits.wire_bytes,
                    )?)?;
                    let expr = &self.expressions[id.0 as usize];
                    if let BoundExprKind::Field { field } = expr.kind {
                        mapping.entry(field).or_insert(e.output);
                    }
                    fields.push(BoundField {
                        field: Field {
                            id: e.output,
                            name: e.name.clone(),
                            value_type: expr.value_type.clone(),
                        },
                        lineage: FieldLineage::Expression { occurrence: id },
                    });
                    bound.push(id);
                }
                // A per-value interpretation source must survive projection. Its
                // binding is rewritten to the corresponding projected field.
                for f in &mut fields {
                    remap_properties(&mut f.field.value_type, &mapping)?;
                }
                (
                    BoundRelationKind::Project {
                        input: *input,
                        expressions: bound,
                    },
                    fields,
                    self.relations[input].shape,
                    self.relations[input]
                        .active_geometry
                        .and_then(|id| mapping.get(&id).copied()),
                    RowIdentity::Preserve { input: *input },
                )
            }
            RelationKind::Filter { input, condition } => {
                let scope = self.scope(*input, EvaluationDomain::Rows { relation: *input })?;
                let condition = self.expression(*condition, &scope)?;
                self.boolean(condition)?;
                let prior = &self.relations[input];
                (
                    BoundRelationKind::Filter {
                        input: *input,
                        condition,
                    },
                    prior.fields.clone(),
                    prior.shape,
                    prior.active_geometry,
                    RowIdentity::Preserve { input: *input },
                )
            }
            RelationKind::Join {
                left,
                right,
                join,
                condition,
            } => {
                if *join == JoinKind::Full {
                    return Err(err(Code::UnsupportedConstruct, r.id, "join kind"));
                }
                let scope = self.joined_scope(
                    *left,
                    *right,
                    EvaluationDomain::JoinPairs {
                        join: r.id,
                        left: *left,
                        right: *right,
                    },
                )?;
                let condition = self.expression(*condition, &scope)?;
                self.boolean(condition)?;
                let mut fields = self.relations[left].fields.clone();
                // A semi (anti) join outputs each left row that some (no)
                // right row matches, once: the left fields only.
                let mut right_fields = if matches!(join, JoinKind::Semi | JoinKind::Anti) {
                    Vec::new()
                } else {
                    self.relations[right].fields.clone()
                };
                // Normalize rewrites every Right join to Left before a plan
                // leaves the binder; this binding exists only for that rewrite.
                let null_extended = match join {
                    JoinKind::Left => &mut right_fields,
                    JoinKind::Right => &mut fields,
                    _ => &mut vec![],
                };
                for f in null_extended {
                    f.field.value_type.nullable = true;
                }
                fields.extend(right_fields);
                let active_geometry = match join {
                    JoinKind::Semi | JoinKind::Anti => self.relations[left].active_geometry,
                    _ => None,
                };
                (
                    BoundRelationKind::Join {
                        left: *left,
                        right: *right,
                        join: *join,
                        condition,
                    },
                    fields,
                    Shape::Relation,
                    active_geometry,
                    RowIdentity::Join {
                        left: *left,
                        right: *right,
                        null_extended: matches!(join, JoinKind::Left | JoinKind::Right),
                    },
                )
            }
            RelationKind::KnnJoin {
                left,
                right,
                query,
                target,
                selection,
                distance,
                absent,
            } => {
                if !selection.is_valid()
                    || (matches!(selection, KnnSelection::AllMinimum { .. })
                        && *absent != KnnAbsent::Skip)
                {
                    return Err(err(
                        Code::InvalidProperty,
                        r.id,
                        "KNN requires a valid selection; all-minimum skips absent pairs",
                    ));
                }
                if !self.profile.admits_knn_join() {
                    return Err(err(
                        Code::OperationOutsideProfile,
                        r.id,
                        format!("a KNN join is outside {}", self.profile.id()),
                    ));
                }
                if *distance != KnnDistanceMode::Planar {
                    return Err(err(
                        Code::UnsupportedConstruct,
                        r.id,
                        "KNN spheroid distance is reserved but not admitted by the current profile",
                    ));
                }
                let scope = self.joined_scope(
                    *left,
                    *right,
                    EvaluationDomain::JoinPairs {
                        join: r.id,
                        left: *left,
                        right: *right,
                    },
                )?;
                let query = self.expression(*query, &scope)?;
                let target = self.expression(*target, &scope)?;
                let query_type = &self.expressions[query.0 as usize].value_type;
                let target_type = &self.expressions[target.0 as usize].value_type;
                let DataType::Geometry(query_geometry) = &query_type.data else {
                    return Err(err(Code::TypeMismatch, query, "KNN query must be Geometry"));
                };
                let DataType::Geometry(target_geometry) = &target_type.data else {
                    return Err(err(
                        Code::TypeMismatch,
                        target,
                        "KNN target must be Geometry",
                    ));
                };
                if !query_geometry.axes.contains(&Axes::XY) {
                    return Err(err(
                        Code::UnsupportedConstruct,
                        query,
                        "KNN query must be planar XY geometry",
                    ));
                }
                if !target_geometry.axes.contains(&Axes::XY) {
                    return Err(err(
                        Code::UnsupportedConstruct,
                        target,
                        "KNN target must be planar XY geometry",
                    ));
                }
                let left_fields = self.relations[left]
                    .fields
                    .iter()
                    .map(|field| field.field.id)
                    .collect::<BTreeSet<_>>();
                let right_fields = self.relations[right]
                    .fields
                    .iter()
                    .map(|field| field.field.id)
                    .collect::<BTreeSet<_>>();
                let dependencies_are_from =
                    |occurrence: OccurrenceId, expected: &BTreeSet<FieldId>| {
                        let fields = bound_expression_fields(&self.expressions, occurrence);
                        !fields.is_empty() && fields.iter().all(|field| expected.contains(field))
                    };
                if !dependencies_are_from(query, &left_fields)
                    || !dependencies_are_from(target, &right_fields)
                {
                    return Err(err(
                        Code::InvalidScope,
                        r.id,
                        "KNN query must depend only on the left input and target only on the right input",
                    ));
                }
                let dependencies = self.expressions[query.0 as usize]
                    .dependencies
                    .iter()
                    .chain(&self.expressions[target.0 as usize].dependencies)
                    .cloned()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>();
                self.spatial_requirements_for(
                    Operation::Distance,
                    None,
                    query,
                    &[query, target],
                    &scope,
                    &dependencies,
                )?;
                let mut fields = self.relations[left].fields.clone();
                fields.extend(self.relations[right].fields.clone());
                (
                    BoundRelationKind::KnnJoin {
                        left: *left,
                        right: *right,
                        query,
                        target,
                        selection: *selection,
                        distance: *distance,
                        absent: *absent,
                    },
                    fields,
                    Shape::Relation,
                    None,
                    RowIdentity::Join {
                        left: *left,
                        right: *right,
                        null_extended: false,
                    },
                )
            }
            RelationKind::Aggregate {
                input,
                keys,
                aggregates,
            } => {
                let scope = self.scope(*input, EvaluationDomain::Rows { relation: *input })?;
                let mut output = vec![];
                let mut bound_keys = vec![];
                let mut bound_aggs = vec![];
                for key in keys {
                    self.claim(key.output)?;
                    let id = self.expression(key.expression, &scope)?;
                    let e = &self.expressions[id.0 as usize];
                    if !crate::catalog::grouping_key_type(&e.value_type.data) {
                        return Err(err(
                            Code::UnsupportedConstruct,
                            key.output,
                            "grouping requires Boolean, int32/int64, Float64, Decimal, Numeric, Date, Timestamp, or explicit UTF-8 binary-comparison text",
                        ));
                    }
                    output.push(BoundField {
                        field: Field {
                            id: key.output,
                            name: key.name.clone(),
                            value_type: e.value_type.clone(),
                        },
                        lineage: FieldLineage::Expression { occurrence: id },
                    });
                    bound_keys.push(id);
                }
                for agg in aggregates {
                    self.claim(agg.output)?;
                    if !agg.order.is_empty() {
                        return Err(err(
                            Code::UnsupportedConstruct,
                            agg.output,
                            "aggregate ORDER BY",
                        ));
                    }
                    if agg.distinct && agg.aggregate.argument().is_none() {
                        return Err(err(
                            Code::InvalidAggregate,
                            agg.output,
                            "DISTINCT requires an aggregate argument",
                        ));
                    }
                    let filter = agg
                        .filter
                        .map(|condition| {
                            let id = self.expression(condition, &scope)?;
                            if self.expressions[id.0 as usize].value_type.data != DataType::Boolean
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    agg.output,
                                    "aggregate FILTER requires a Boolean condition",
                                ));
                            }
                            Ok(id)
                        })
                        .transpose()?;
                    let (argument, function, output_type, lineage) = match &agg.aggregate {
                        AggregateKind::CountRows => (
                            None,
                            BoundAggregateFunction::Count,
                            ValueType::int64(false),
                            FieldLineage::Count {
                                relation: *input,
                                argument: None,
                            },
                        ),
                        AggregateKind::CountValid { expression } => {
                            let argument = self.expression(*expression, &scope)?;
                            (
                                Some(argument),
                                BoundAggregateFunction::Count,
                                ValueType::int64(false),
                                FieldLineage::Count {
                                    relation: *input,
                                    argument: Some(argument),
                                },
                            )
                        }
                        AggregateKind::Average { expression } => {
                            let argument = self.expression(*expression, &scope)?;
                            let output_type = aggregate_result(
                                BoundAggregateFunction::Average,
                                Some(&self.expressions[argument.0 as usize].value_type.data),
                            )
                            .map_err(|detail| err(Code::InvalidAggregate, agg.output, detail))?;
                            (
                                Some(argument),
                                BoundAggregateFunction::Average,
                                output_type,
                                FieldLineage::Average {
                                    relation: *input,
                                    argument,
                                },
                            )
                        }
                        AggregateKind::CollectGeometry { expression } => {
                            let argument = self.expression(*expression, &scope)?;
                            let DataType::Geometry(mut geometry) = self.expressions
                                [argument.0 as usize]
                                .value_type
                                .data
                                .clone()
                            else {
                                return Err(err(
                                    Code::InvalidAggregate,
                                    agg.output,
                                    "ST_Collect requires a Geometry input",
                                ));
                            };
                            if !geometry.axes.contains(&Axes::XY) {
                                return Err(err(
                                    Code::UnsupportedConstruct,
                                    agg.output,
                                    "ST_Collect requires planar XY Geometry input",
                                ));
                            }
                            if geometry.properties.iter().any(|property| {
                                matches!(property.value, PropertyState::PerValue(_))
                            }) {
                                return Err(err(
                                    Code::UnsupportedConstruct,
                                    agg.output,
                                    "ST_Collect does not admit per-value interpretation properties until grouped interpretation semantics are defined",
                                ));
                            }
                            geometry.families = Family::all();
                            geometry.axes = [Axes::XY].into();
                            geometry.may_be_empty = true;
                            let output_type = ValueType {
                                data: DataType::Geometry(geometry),
                                // SQL geometry collection ignores NULL inputs and
                                // returns NULL when no present geometry contributes.
                                nullable: true,
                            };
                            (
                                Some(argument),
                                BoundAggregateFunction::CollectGeometry,
                                output_type,
                                FieldLineage::CollectGeometry {
                                    relation: *input,
                                    argument,
                                },
                            )
                        }
                        AggregateKind::UnionGeometry { expression } => {
                            let argument = self.expression(*expression, &scope)?;
                            let DataType::Geometry(geometry) = self.expressions
                                [argument.0 as usize]
                                .value_type
                                .data
                                .clone()
                            else {
                                return Err(err(
                                    Code::InvalidAggregate,
                                    agg.output,
                                    "ST_Union requires a Geometry input",
                                ));
                            };
                            if !geometry.axes.contains(&Axes::XY) {
                                return Err(err(
                                    Code::UnsupportedOperation,
                                    agg.output,
                                    "the ST_Union aggregate is admitted over planar XY Geometry only",
                                ));
                            }
                            if geometry.properties.iter().any(|property| {
                                matches!(property.value, PropertyState::PerValue(_))
                            }) {
                                return Err(err(
                                    Code::UnsupportedOperation,
                                    agg.output,
                                    "ST_Union does not admit per-value interpretation properties until grouped interpretation semantics are defined",
                                ));
                            }
                            let output_type = ValueType {
                                data: DataType::Geometry(crate::functions::union_result_type(
                                    geometry,
                                )),
                                nullable: true,
                            };
                            (
                                Some(argument),
                                BoundAggregateFunction::UnionGeometry,
                                output_type,
                                FieldLineage::UnionGeometry {
                                    relation: *input,
                                    argument,
                                },
                            )
                        }
                        AggregateKind::Sum { expression } => {
                            let argument = self.expression(*expression, &scope)?;
                            let output_type = aggregate_result(
                                BoundAggregateFunction::Sum,
                                Some(&self.expressions[argument.0 as usize].value_type.data),
                            )
                            .map_err(|detail| err(Code::InvalidAggregate, agg.output, detail))?;
                            (
                                Some(argument),
                                BoundAggregateFunction::Sum,
                                output_type,
                                FieldLineage::Sum {
                                    relation: *input,
                                    argument,
                                },
                            )
                        }
                        AggregateKind::Min { expression } | AggregateKind::Max { expression } => {
                            let argument = self.expression(*expression, &scope)?;
                            let output_type = aggregate_result(
                                BoundAggregateFunction::Min,
                                Some(&self.expressions[argument.0 as usize].value_type.data),
                            )
                            .map_err(|detail| err(Code::InvalidAggregate, agg.output, detail))?;
                            if matches!(agg.aggregate, AggregateKind::Min { .. }) {
                                (
                                    Some(argument),
                                    BoundAggregateFunction::Min,
                                    output_type,
                                    FieldLineage::Min {
                                        relation: *input,
                                        argument,
                                    },
                                )
                            } else {
                                (
                                    Some(argument),
                                    BoundAggregateFunction::Max,
                                    output_type,
                                    FieldLineage::Max {
                                        relation: *input,
                                        argument,
                                    },
                                )
                            }
                        }
                        AggregateKind::Unsupported { operation } => {
                            return Err(err(Code::UnsupportedOperation, agg.output, operation))
                        }
                    };
                    output.push(BoundField {
                        field: Field {
                            id: agg.output,
                            name: agg.name.clone(),
                            value_type: output_type,
                        },
                        lineage,
                    });
                    bound_aggs.push(BoundAggregate {
                        output: agg.output,
                        argument,
                        function,
                        distinct: agg.distinct,
                        filter,
                    });
                }
                (
                    BoundRelationKind::Aggregate {
                        input: *input,
                        keys: bound_keys.clone(),
                        aggregates: bound_aggs,
                    },
                    output,
                    Shape::Relation,
                    None,
                    RowIdentity::Group {
                        input: *input,
                        keys: bound_keys,
                    },
                )
            }
            RelationKind::Sort { input, keys } => {
                if keys.is_empty() {
                    return Err(err(
                        Code::InvalidProperty,
                        r.id,
                        "Sort requires at least one ordering expression",
                    ));
                }
                let prior_fields = self.relations[input].fields.clone();
                let prior_shape = self.relations[input].shape;
                let prior_active_geometry = self.relations[input].active_geometry;
                let scope = self.scope(*input, EvaluationDomain::Rows { relation: *input })?;
                let mut bound_keys = Vec::with_capacity(keys.len());
                let mut seen = BTreeSet::new();
                for key in keys {
                    let expression = self.expression(key.expression, &scope)?;
                    if !seen.insert(expression) {
                        return Err(err(
                            Code::DuplicateId,
                            key.expression,
                            "Sort ordering expression",
                        ));
                    }
                    if !sortable(&self.expressions[expression.0 as usize].value_type.data) {
                        // A missing capability (`sortable`).
                        return Err(err(
                            Code::UnsupportedConstruct,
                            key.expression,
                            "Sort keys must be Boolean, Int32, Int64, Float64, Decimal, Numeric, Duration, Date, Timestamp, binary-collation Text, or Geometry with one CRS",
                        ));
                    }
                    bound_keys.push(BoundSortExpr {
                        expression,
                        direction: key.direction,
                        nulls: key.nulls,
                    });
                }
                (
                    BoundRelationKind::Sort {
                        input: *input,
                        keys: bound_keys,
                    },
                    prior_fields,
                    prior_shape,
                    prior_active_geometry,
                    RowIdentity::Preserve { input: *input },
                )
            }
            RelationKind::Window {
                input,
                partition,
                order,
                functions,
            } => self.window(*input, partition, order, functions)?,
            RelationKind::Limit { input, count } => {
                let prior = &self.relations[input];
                (
                    BoundRelationKind::Limit {
                        input: *input,
                        count: *count,
                    },
                    prior.fields.clone(),
                    prior.shape,
                    prior.active_geometry,
                    RowIdentity::Preserve { input: *input },
                )
            }
            RelationKind::Scalarize { input } => {
                let prior = &self.relations[input];
                if prior.shape != Shape::Relation || prior.fields.len() != 1 {
                    return Err(err(
                        Code::InvalidProperty,
                        r.id,
                        "scalar subquery requires exactly one relation-valued output column",
                    ));
                }
                let mut fields = prior.fields.clone();
                fields[0].field.value_type.nullable = true;
                (
                    BoundRelationKind::Scalarize { input: *input },
                    fields,
                    Shape::Relation,
                    prior.active_geometry,
                    RowIdentity::Scalarize { input: *input },
                )
            }
        };
        Ok(BoundRelation {
            literal_boundary: r.literal_boundary,
            id: r.id,
            kind,
            fields,
            shape,
            active_geometry,
            row_identity,
            presentation: r.presentation.clone(),
        })
    }
}
