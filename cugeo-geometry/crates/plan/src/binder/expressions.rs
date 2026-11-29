// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binding of expression trees into typed `BoundExpression` occurrences: name
//! resolution, operator overload selection, nullability and constant folding facts.
//!
//! Does not own: relation binding (`relations`), operation requirement derivation
//! (`requirements`), or the shared type/overload helpers (`typing`).

use super::*;

impl Binder<'_> {
    pub(super) fn boolean(&self, id: OccurrenceId) -> Result<()> {
        if self.expressions[id.0 as usize].value_type.data != DataType::Boolean {
            Err(err(Code::TypeMismatch, id, "predicate requires Boolean"))
        } else {
            Ok(())
        }
    }

    pub(super) fn expression(&mut self, root: ExprId, scope: &Scope) -> Result<OccurrenceId> {
        let mut stack = vec![(root, false)];
        let mut values = Vec::<OccurrenceId>::new();
        while let Some((id, finish)) = stack.pop() {
            self.reserve(stack.len() + values.len() + 1)?;
            let e = *self
                .normalized
                .get(&id)
                .ok_or_else(|| err(Code::DanglingReference, id, "expression"))?;
            if !finish {
                self.used_expressions.insert(id);
                stack.push((id, true));
                for child in expression_deps(&e.kind).into_iter().rev() {
                    stack.push((child, false));
                }
            } else {
                let n = expression_deps(&e.kind).len();
                let args = values.split_off(values.len() - n);
                let bound = self
                    .expression_body(e, args, scope)
                    .map_err(|d| d.at(&e.presentation.source))?;
                self.charge_bytes(wire::measured_size(&bound, self.limits.wire_bytes)?)?;
                self.charge(1 + n + bound.dependencies.len())?;
                values.push(bound.id);
                self.expressions.push(bound);
            }
        }
        Ok(values[0])
    }

    pub(super) fn expression_body(
        &mut self,
        e: &Expression,
        arguments: Vec<OccurrenceId>,
        scope: &Scope,
    ) -> Result<BoundExpression> {
        let id = OccurrenceId(self.expressions.len() as u32);
        let (kind, value_type, dependencies, inference) = match &e.kind {
            ExprKind::Unsupported { construct } => {
                return Err(err(Code::UnsupportedConstruct, e.id, construct))
            }
            ExprKind::Field { reference } => {
                let fields = match reference {
                    FieldRef::Name {
                        relation: Some(relation),
                        ..
                    } => scope.qualifiers.get(relation).ok_or_else(|| {
                        err(
                            Code::InvalidScope,
                            e.id,
                            "qualified relation is not in immediate scope",
                        )
                    })?,
                    _ => &scope.fields,
                };
                let candidates: Vec<_> = fields
                    .iter()
                    .filter(|f| match reference {
                        FieldRef::Id { field } => *field == f.field.id,
                        FieldRef::Name { name, .. } => *name == f.field.name,
                    })
                    .collect();
                if candidates.len() != 1 {
                    return Err(err(
                        Code::InvalidScope,
                        e.id,
                        "field must resolve exactly once in this evaluation scope",
                    ));
                }
                let f = candidates[0];
                let mut dependencies = vec![Dependency::Field { field: f.field.id }];
                match &f.lineage {
                    FieldLineage::Input { input, .. } => {
                        dependencies.push(Dependency::Input {
                            name: input.clone(),
                        });
                        if let Some(host) = self
                            .schema
                            .inputs
                            .iter()
                            .find(|s| s.name == *input)
                            .and_then(|s| s.host.as_ref())
                        {
                            dependencies.push(Dependency::Host {
                                token: host.token.clone(),
                            });
                        }
                    }
                    FieldLineage::Expression { occurrence } => dependencies
                        .extend(self.expressions[occurrence.0 as usize].dependencies.clone()),
                    FieldLineage::Count { relation, argument } => {
                        dependencies.extend(self.input_dependencies(*relation));
                        if let Some(e) = argument {
                            dependencies
                                .extend(self.expressions[e.0 as usize].dependencies.clone());
                        }
                    }
                    FieldLineage::Average { relation, argument } => {
                        dependencies.extend(self.input_dependencies(*relation));
                        dependencies
                            .extend(self.expressions[argument.0 as usize].dependencies.clone());
                    }
                    FieldLineage::CollectGeometry { relation, argument }
                    | FieldLineage::UnionGeometry { relation, argument }
                    | FieldLineage::Sum { relation, argument }
                    | FieldLineage::Min { relation, argument }
                    | FieldLineage::Max { relation, argument } => {
                        dependencies.extend(self.input_dependencies(*relation));
                        dependencies
                            .extend(self.expressions[argument.0 as usize].dependencies.clone());
                    }
                    FieldLineage::Window {
                        relation,
                        arguments,
                    } => {
                        dependencies.extend(self.input_dependencies(*relation));
                        for argument in arguments {
                            dependencies
                                .extend(self.expressions[argument.0 as usize].dependencies.clone());
                        }
                    }
                }
                if let DataType::Geometry(g) | DataType::Geography(g) = &f.field.value_type.data {
                    dependencies.extend(g.properties.iter().map(|p| Dependency::Interpretation {
                        field: f.field.id,
                        property: p.id.clone(),
                    }));
                    dependencies.extend(g.properties.iter().filter_map(|p| match p.value {
                        PropertyState::PerValue(field) => Some(Dependency::Field { field }),
                        _ => None,
                    }));
                }
                dependencies.sort();
                dependencies.dedup();
                (
                    BoundExprKind::Field { field: f.field.id },
                    f.field.value_type.clone(),
                    dependencies,
                    "declared-field",
                )
            }
            ExprKind::Literal { value, value_type } => {
                crate::validation::validate_type(
                    value_type,
                    e.id,
                    &scope.fields.iter().map(|f| f.field.id).collect(),
                )?;
                let valid = crate::validation::literal_matches_type(value, value_type);
                if !valid {
                    return Err(err(
                        Code::TypeMismatch,
                        e.id,
                        "literal payload and declared type must agree",
                    ));
                }
                (
                    BoundExprKind::Literal {
                        value: value.clone(),
                    },
                    value_type.clone(),
                    vec![],
                    "typed-literal",
                )
            }
            ExprKind::Parameter { name } => {
                let ty = self.schema.parameters.get(name).ok_or_else(|| {
                    err(
                        Code::MissingDeclaration,
                        name,
                        "parameter type required; value may remain unbound",
                    )
                })?;
                (
                    BoundExprKind::Parameter { name: name.clone() },
                    ty.clone(),
                    vec![Dependency::Parameter { name: name.clone() }],
                    "declared-parameter",
                )
            }
            ExprKind::Call { operation, .. } => {
                let operation = self.env.symbols.get(operation).unwrap_or(operation);
                let operation = Operation::resolve(operation)
                    .ok_or_else(|| err(Code::UnsupportedOperation, e.id, operation))?;
                self.admit(operation, e.id)?;
                if !operation.accepts_arity(arguments.len()) {
                    return Err(err(Code::TypeMismatch, e.id, "operation arity"));
                }
                let args: Vec<_> = arguments
                    .iter()
                    .map(|id| &self.expressions[id.0 as usize])
                    .collect();
                self.admit_operands(operation, &args, e.id)?;
                let nullable = args.iter().any(|a| a.value_type.nullable);
                // Exact (integer and numeric) arithmetic and the integer to
                // Decimal cast: the overload and result type (arithmetic.rs).
                let exact = match operation {
                    Operation::ToDecimal => arithmetic::integer_decimal(&args[0].value_type.data)
                        .map(|data| ("integer_to_decimal", data)),
                    _ if arithmetic::is_exact_operation(operation) => arithmetic::exact_overload(
                        operation,
                        &args[0].value_type.data,
                        &args[1].value_type.data,
                    ),
                    _ => None,
                };
                let exact_arithmetic = exact.as_ref().map(|(_, data)| data.clone());
                let mut dependencies: Vec<_> = args
                    .iter()
                    .flat_map(|a| a.dependencies.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let field = match args.first().map(|argument| &argument.kind) {
                    Some(BoundExprKind::Literal {
                        value: Literal::Text(text),
                    }) => Some(text.as_str()),
                    _ => None,
                };
                if operation == Operation::MakeValid && args.len() == 2 {
                    let canonical = match &args[1].kind {
                        BoundExprKind::Literal {
                            value: Literal::Text(text),
                        } => text == "invalid" && !args[1].value_type.nullable,
                        BoundExprKind::Literal {
                            value: Literal::Null,
                        } => true,
                        _ => false,
                    };
                    if !canonical {
                        return Err(err(
                            Code::TypeMismatch,
                            e.id,
                            "MakeValid parameters require the closed invalid Text literal",
                        ));
                    }
                }
                if operation == Operation::Buffer && args.len() == 3 {
                    let valid = match &args[2].kind {
                        BoundExprKind::Literal {
                            value: Literal::Text(text),
                        } => text == "invalid" && !args[2].value_type.nullable,
                        BoundExprKind::Literal {
                            value: Literal::Int32(q),
                        } => (1..=65536).contains(q) && !args[2].value_type.nullable,
                        BoundExprKind::Literal {
                            value: Literal::Null,
                        } => true,
                        _ => false,
                    };
                    if !valid {
                        return Err(err(
                            Code::TypeMismatch,
                            e.id,
                            "Buffer requires a closed invalid Text or bounded Int32 literal",
                        ));
                    }
                }
                if operation == Operation::CollectionExtract
                    && args[1].value_type.data == DataType::Int32
                    && !matches!(
                        &args[1].kind,
                        BoundExprKind::Literal {
                            value: Literal::Int32(3) | Literal::Null
                        }
                    )
                {
                    return Err(err(
                        Code::UnsupportedOperation,
                        e.id,
                        "CollectionExtract requires literal polygon selector 3",
                    ));
                }
                if matches!(operation, Operation::AsBinary | Operation::AsEwkb)
                    && args.len() == 2
                    && !matches!(
                        &args[1].kind,
                        BoundExprKind::Literal {
                            value: Literal::Text(_) | Literal::Null,
                        }
                    )
                {
                    return Err(err(
                        Code::TypeMismatch,
                        e.id,
                        "WKB output requires a Text literal byte order",
                    ));
                }
                let types: Vec<_> = args.iter().map(|argument| &argument.value_type).collect();
                let function = if operation == Operation::GeomFromWkb {
                    let label = args
                        .get(1)
                        .map(|argument| match &argument.kind {
                            BoundExprKind::Literal { value } => Ok(value),
                            _ => Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "WKB SRID must be an Int32 literal",
                            )),
                        })
                        .transpose()?;
                    Some(crate::functions::wkb_decode_signature(&types, label))
                } else if matches!(operation, Operation::SetSrid | Operation::Transform) {
                    let BoundExprKind::Literal { value } = &args[1].kind else {
                        return Err(err(
                            Code::TypeMismatch,
                            e.id,
                            "SRID requires an Int32 literal or NULL",
                        ));
                    };
                    let signature = if operation == Operation::Transform {
                        crate::functions::transform_signature
                    } else {
                        crate::functions::set_srid_signature
                    };
                    Some(Ok(signature(&types, value).map_err(|code| {
                        err(code, e.id, "SRID operation requires Geometry, a literal Int32 or NULL, and an explicit CRS declaration")
                    })?))
                } else {
                    crate::functions::signature(operation, &types, field)
                };
                if matches!(operation, Operation::Difference | Operation::Union | Operation::SymDifference)
                    && types.iter().all(|value| matches!(&value.data, DataType::Geometry(_)))
                    && types.iter().any(|value| matches!(&value.data, DataType::Geometry(g) if !g.axes.contains(&Axes::XY)))
                {
                    return Err(err(Code::UnsupportedConstruct, e.id, "geometry overlay requires an admitted XY profile"));
                }
                if operation == Operation::MakeValid
                    && matches!(&types[0].data, DataType::Geometry(g) if !g.axes.contains(&Axes::XY))
                {
                    return Err(err(
                        Code::UnsupportedConstruct,
                        e.id,
                        "ST_MakeValid repairs an admitted XY profile only",
                    ));
                }
                let mut case_geometry = None;
                let overload = match (&function, operation) {
                    (Some(Ok((overload, _))), _) => *overload,
                    (Some(Err(reason)), _) => return Err(err(Code::TypeMismatch, e.id, reason)),
                    (None, operation) => match operation {
                        Operation::Intersects
                        | Operation::Contains
                        | Operation::Within
                        | Operation::Covers
                        | Operation::CoveredBy
                        | Operation::Intersection => {
                            if !args[..2]
                                .iter()
                                .all(|a| matches!(a.value_type.data, DataType::Geometry(_)))
                            {
                                return Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "spatial predicates require two Geometry operands under this profile",
                            ));
                            }
                            if operation == Operation::Intersection
                                && !args[..2].iter().all(|argument| {
                                    matches!(
                                        &argument.value_type.data,
                                        DataType::Geometry(geometry)
                                            if geometry.axes.contains(&Axes::XY)
                                    )
                                })
                            {
                                return Err(err(
                                    Code::UnsupportedConstruct,
                                    e.id,
                                    "Intersection requires planar XY geometry operands",
                                ));
                            }
                            "geometry_geometry"
                        }
                        Operation::IsEmpty => {
                            if !matches!(args[0].value_type.data, DataType::Geometry(_)) {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "ST_IsEmpty requires a Geometry operand",
                                ));
                            }
                            "geometry"
                        }
                        Operation::X | Operation::Y => {
                            if !matches!(args[0].value_type.data, DataType::Geometry(_)) {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "ordinate accessors require a Geometry operand",
                                ));
                            }
                            "point_geometry"
                        }
                        Operation::MakeLine => {
                            for argument in &args {
                                let DataType::Geometry(geometry) = &argument.value_type.data else {
                                    return Err(err(
                                        Code::TypeMismatch,
                                        e.id,
                                        "MakeLine requires two Geometry operands",
                                    ));
                                };
                                if !geometry.axes.contains(&Axes::XY) {
                                    return Err(err(
                                        Code::UnsupportedSemanticProperty,
                                        e.id,
                                        "MakeLine requires planar XY geometry operands",
                                    ));
                                }
                            }
                            "point_point"
                        }
                        Operation::Length | Operation::Perimeter => {
                            let DataType::Geometry(geometry) = &args[0].value_type.data else {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "length measure requires a Geometry operand",
                                ));
                            };
                            if !geometry.axes.contains(&Axes::XY) {
                                return Err(err(
                                    Code::UnsupportedSemanticProperty,
                                    e.id,
                                    "length measure requires planar XY geometry",
                                ));
                            }
                            "geometry"
                        }
                        Operation::Area | Operation::ConvexHull => {
                            let DataType::Geometry(geometry) = &args[0].value_type.data else {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "spatial unary operation requires a Geometry operand",
                                ));
                            };
                            if !geometry.axes.contains(&Axes::XY) {
                                return Err(err(
                                    Code::UnsupportedSemanticProperty,
                                    e.id,
                                    "spatial unary operation requires planar XY geometry",
                                ));
                            }
                            if operation == Operation::Area {
                                "geometry"
                            } else {
                                "planar_geometry"
                            }
                        }
                        Operation::And | Operation::Or | Operation::Not => {
                            if !args.iter().all(|a| a.value_type.data == DataType::Boolean) {
                                return Err(err(Code::TypeMismatch, e.id, "Boolean operands"));
                            }
                            "boolean"
                        }
                        Operation::Equal | Operation::InList | Operation::NotDistinct => {
                            let overload = exact_numeric_overload(&args)
                                .or_else(|| equality_overload(&args[0].value_type.data));
                            if overload.is_none()
                                || !args[1..].iter().all(|argument| {
                                    comparable(&args[0].value_type.data, &argument.value_type.data)
                                })
                            {
                                return Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "equal requires matching Boolean, int32, int64, float64, exact numeric (Decimal or Numeric), Date, Timestamp, Duration or binary-comparison text operands",
                            ));
                            }
                            overload.expect("checked above")
                        }
                        Operation::LessThan | Operation::LessEqual => {
                            let overload = exact_numeric_overload(&args)
                                .or_else(|| ordering_overload(&args[0].value_type.data));
                            if overload.is_none()
                                || !comparable(&args[0].value_type.data, &args[1].value_type.data)
                            {
                                return Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "ordering requires two Int64, Float64, exact numeric (Decimal or Numeric), Date, Timestamp, or Duration operands",
                            ));
                            }
                            overload.expect("checked above")
                        }
                        Operation::MakePoint | Operation::MakeEnvelope => {
                            if !args
                                .iter()
                                .all(|argument| argument.value_type.data == DataType::Float64)
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "geometry constructors require Float64 ordinates",
                                ));
                            }
                            if operation == Operation::MakePoint {
                                "float64_float64"
                            } else {
                                "float64_float64_float64_float64"
                            }
                        }
                        Operation::SetSrid | Operation::Transform => {
                            unreachable!("bound by literal SRID signature")
                        }
                        Operation::GeomFromText => {
                            let valid = match &args[0].kind {
                                BoundExprKind::Literal {
                                    value: Literal::Text(text),
                                } => {
                                    if let Err(reason) = geometry_wkt_literal_check(text) {
                                        return Err(err(
                                        Code::TypeMismatch,
                                        e.id,
                                        format!("ST_GeomFromText requires a valid nonempty XY POINT or POLYGON WKT literal: {reason}"),
                                    ));
                                    }
                                    true
                                }
                                BoundExprKind::Literal {
                                    value: Literal::Null,
                                } => true,
                                _ => false,
                            };
                            if !valid || !matches!(args[0].value_type.data, DataType::Text { .. }) {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "ST_GeomFromText requires a Text literal",
                                ));
                            }
                            "text_literal_wkt"
                        }
                        Operation::ToInt64 => {
                            if args[0].value_type.data != DataType::Int32 {
                                return Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "integer widening requires int32; int64 identity must be canonicalized to the operand",
                            ));
                            }
                            "integer_to_int64"
                        }
                        Operation::ToFloat64 => {
                            if !matches!(
                                args[0].value_type.data,
                                DataType::Int32
                                    | DataType::Int64
                                    | DataType::Float64
                                    | DataType::Numeric
                                    | DataType::Decimal { .. }
                            ) {
                                return Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "float64 conversion requires int32/int64/Decimal/Numeric/float64",
                            ));
                            }
                            "numeric_to_float64"
                        }
                        Operation::Add
                        | Operation::Subtract
                        | Operation::Multiply
                        | Operation::Divide
                        | Operation::Modulo
                        | Operation::ToDecimal
                            if exact.is_some() =>
                        {
                            exact.as_ref().expect("checked by the guard").0
                        }
                        Operation::Modulo | Operation::ToDecimal => {
                            return Err(err(
                            Code::TypeMismatch,
                            e.id,
                            match operation {
                                Operation::ToDecimal => "Decimal conversion requires int4 or int8",
                                _ => "exact arithmetic requires two int4, two int8 or two exact numeric (Decimal or Numeric) operands",
                            },
                        ));
                        }
                        Operation::Add | Operation::Subtract | Operation::Multiply => {
                            if !args
                                .iter()
                                .all(|argument| argument.value_type.data == DataType::Float64)
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "Float64 arithmetic requires two Float64 operands",
                                ));
                            }
                            "float64"
                        }
                        Operation::ToNumeric => match args[0].value_type.data {
                            DataType::Int32 | DataType::Int64 => "integer_to_numeric",
                            DataType::Decimal { .. } => "decimal_to_numeric",
                            _ => {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "numeric conversion requires int4, int8 or Decimal",
                                ))
                            }
                        },
                        Operation::Divide => {
                            if !args
                                .iter()
                                .all(|argument| argument.value_type.data == DataType::Float64)
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "division requires two Float64 operands",
                                ));
                            }
                            let divisor = args[1];
                            match &divisor.kind {
                                BoundExprKind::Call {
                                    operation: Operation::NullIf,
                                    arguments,
                                    ..
                                } if bound_float_constant(&self.expressions, arguments[1])
                                    .is_some_and(|value| value == 0.0) =>
                                {
                                    "float64_nullif_zero"
                                }
                                _ if bound_float_constant(&self.expressions, divisor.id)
                                    .is_some_and(|value| value != 0.0) =>
                                {
                                    "float64_nonzero_literal"
                                }
                                // Any other divisor: a present zero raises
                                // division by zero, as PostgreSQL float8div.
                                _ => "float64_checked",
                            }
                        }
                        Operation::NullIf => {
                            if !args
                                .iter()
                                .all(|argument| argument.value_type.data == DataType::Float64)
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "NULLIF requires two Float64 operands",
                                ));
                            }
                            "float64_equality"
                        }
                        Operation::CaseWhen => {
                            if args[0].value_type.data != DataType::Boolean {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "searched CASE requires a Boolean condition",
                                ));
                            }
                            match (&args[1].value_type.data, &args[2].value_type.data) {
                                (DataType::Geometry(_), DataType::Geometry(_)) => {
                                    case_geometry = Some(
                                        case_geometry_type(args[1], args[2]).map_err(|reason| {
                                            err(Code::UnsupportedConstruct, e.id, reason)
                                        })?,
                                    );
                                    "searched_geometry"
                                }
                                (
                                    DataType::Geometry(_)
                                    | DataType::Geography(_)
                                    | DataType::Binary,
                                    DataType::Geometry(_)
                                    | DataType::Geography(_)
                                    | DataType::Binary,
                                ) => {
                                    return Err(err(
                                        Code::UnsupportedConstruct,
                                        e.id,
                                        "searched CASE over geography or Binary values, or Geometry beside them",
                                    ))
                                }
                                (then_value, else_value) if then_value != else_value => {
                                    return Err(err(
                                        Code::TypeMismatch,
                                        e.id,
                                        "searched CASE requires two arms of one value type",
                                    ))
                                }
                                (DataType::Float64, _) => "searched_float64",
                                (data, _) if crate::catalog::case_value_type(data) => {
                                    "searched_value"
                                }
                                _ => {
                                    return Err(err(
                                        Code::TypeMismatch,
                                        e.id,
                                        "searched CASE arms must be Boolean, Int32, Int64, Float64, Decimal, Numeric, binary-comparison Text, Date, Timestamp, Duration or Geometry",
                                    ))
                                }
                            }
                        }
                        Operation::Coalesce => {
                            let geometry = args
                                .iter()
                                .all(|a| matches!(a.value_type.data, DataType::Geometry(_)));
                            if geometry {
                                case_geometry =
                                    Some(coalesce_geometry_type(&args).map_err(|reason| {
                                        err(Code::UnsupportedConstruct, e.id, reason)
                                    })?);
                                "coalesce_geometry"
                            } else if args.iter().all(|a| {
                                matches!(
                                    a.value_type.data,
                                    DataType::Geometry(_)
                                        | DataType::Geography(_)
                                        | DataType::Binary
                                )
                            }) {
                                return Err(err(
                                    Code::UnsupportedConstruct,
                                    e.id,
                                    "COALESCE over geography or Binary values, or Geometry beside them",
                                ));
                            } else if args[1..]
                                .iter()
                                .any(|a| a.value_type.data != args[0].value_type.data)
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "COALESCE requires operands of one value type",
                                ));
                            } else if args[0].value_type.data == DataType::Float64 {
                                "coalesce_float64"
                            } else if crate::catalog::case_value_type(&args[0].value_type.data) {
                                "coalesce_value"
                            } else {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "COALESCE operands must be Boolean, Int32, Int64, Float64, Decimal, Numeric, binary-comparison Text, Date, Timestamp, Duration or Geometry",
                                ));
                            }
                        }
                        Operation::GeomFromWkb => unreachable!("bound by functions::signature"),
                        Operation::SubtractTimestamp => {
                            if !matches!(
                                (&args[0].value_type.data, &args[1].value_type.data),
                                (DataType::Timestamp { .. }, DataType::Timestamp { .. })
                            ) {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "timestamp subtraction requires two Timestamp operands",
                                ));
                            }
                            "timestamp_timestamp"
                        }
                        Operation::ToTimestamp => {
                            if args[0].value_type.data != DataType::Date {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "to_timestamp requires a Date operand",
                                ));
                            }
                            "date"
                        }
                        Operation::AddDays | Operation::SubtractDays => {
                            if args[0].value_type.data != DataType::Date
                                || args[1].value_type.data != DataType::Int32
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "date arithmetic requires a Date and an Int32 day count",
                                ));
                            }
                            "date_int32"
                        }
                        Operation::SubtractDate => {
                            if args[0].value_type.data != DataType::Date
                                || args[1].value_type.data != DataType::Date
                            {
                                return Err(err(
                                    Code::TypeMismatch,
                                    e.id,
                                    "date subtraction requires two Date operands",
                                ));
                            }
                            "date_date"
                        }
                        Operation::DateTrunc => {
                            if !matches!(
                                args[0].kind,
                                BoundExprKind::Literal {
                                    value: Literal::Text(ref unit)
                                } if crate::catalog::DATE_TRUNC_UNITS.contains(&unit.as_str())
                            ) || args[0].value_type != ValueType::text(false)
                                || !matches!(
                                    args[1].value_type.data,
                                    DataType::Timestamp {
                                        unit: TimeUnit::Millisecond | TimeUnit::Microsecond
                                    }
                                )
                            {
                                return Err(err(
                                Code::TypeMismatch,
                                e.id,
                                "date_trunc requires a non-null canonical Text unit literal and a millisecond/microsecond Timestamp",
                            ));
                            }
                            "text_timestamp"
                        }
                        Operation::IsNull => "typed_value",
                        Operation::UnaryUnion
                        | Operation::CollectionExtract
                        | Operation::Centroid
                        | Operation::Envelope
                        | Operation::Boundary
                        | Operation::Buffer
                        | Operation::NPoints
                        | Operation::GeometryType
                        | Operation::StGeometryType
                        | Operation::AsText
                        | Operation::AsEwkt
                        | Operation::XMin
                        | Operation::YMin
                        | Operation::XMax
                        | Operation::YMax
                        | Operation::Srid
                        | Operation::AsBinary
                        | Operation::AsEwkb
                        | Operation::Touches
                        | Operation::Equals
                        | Operation::Difference
                        | Operation::Union
                        | Operation::SymDifference
                        | Operation::MakeValid
                        | Operation::Floor
                        | Operation::ToText
                        | Operation::TextConcat
                        | Operation::Replace
                        | Operation::Greatest
                        | Operation::Least
                        | Operation::Extract
                        | Operation::DatePart
                        | Operation::DistanceSphere
                        | Operation::Distance
                        | Operation::DWithin
                        | Operation::ToGeography => {
                            unreachable!("bound by functions::signature")
                        }
                    },
                };
                let make_line_geometry = if operation == Operation::MakeLine {
                    let DataType::Geometry(mut geometry) = args[0].value_type.data.clone() else {
                        unreachable!()
                    };
                    geometry.families = [Family::LineString].into();
                    geometry.axes = [Axes::XY].into();
                    Some(geometry)
                } else {
                    None
                };
                let intersection_geometry = if operation == Operation::Intersection {
                    let DataType::Geometry(mut geometry) = args[0].value_type.data.clone() else {
                        unreachable!()
                    };
                    geometry.families = Family::all();
                    geometry.axes = [Axes::XY].into();
                    geometry.may_be_empty = true;
                    Some(geometry)
                } else {
                    None
                };
                let convex_hull_geometry = if operation == Operation::ConvexHull {
                    let DataType::Geometry(mut geometry) = args[0].value_type.data.clone() else {
                        unreachable!()
                    };
                    geometry.families = Family::all();
                    geometry.axes = [Axes::XY].into();
                    geometry.may_be_empty = true;
                    Some(geometry)
                } else {
                    None
                };
                let constructor_type = match operation {
                    Operation::MakePoint => Some(ValueType::geometry([Family::Point], nullable)),
                    Operation::MakeEnvelope => {
                        Some(ValueType::geometry([Family::Polygon], nullable))
                    }
                    Operation::GeomFromText => Some(match &args[0].kind {
                        BoundExprKind::Literal {
                            value: Literal::Text(text),
                        } => geometry_wkt_literal_type(text).expect("validated above"),
                        _ => ValueType::geometry(Family::all(), true),
                    }),
                    _ => None,
                };
                let case_nullable = operation == Operation::CaseWhen
                    && case_when_nullable(&self.expressions, &arguments);
                let case_data = (operation == Operation::CaseWhen).then(|| {
                    case_geometry
                        .clone()
                        .unwrap_or_else(|| args[1].value_type.data.clone())
                });
                let coalesce_type = (operation == Operation::Coalesce).then(|| ValueType {
                    data: case_geometry
                        .clone()
                        .unwrap_or_else(|| args[0].value_type.data.clone()),
                    nullable: args.iter().all(|a| a.value_type.nullable),
                });
                let overload = if operation == Operation::CaseWhen
                    && overload == "searched_float64"
                    && !case_nullable
                    && (args[1].value_type.nullable || args[2].value_type.nullable)
                {
                    "searched_float64_guarded_nonnull"
                } else {
                    overload
                };
                if let EvaluationDomain::Pair {
                    policy: PairPolicy::External { pairing },
                    ..
                } = &scope.domain
                {
                    dependencies.push(Dependency::Pairing {
                        name: pairing.clone(),
                    });
                }
                if operation.is_spatial() {
                    self.spatial_requirements(operation, id, &arguments, scope, &dependencies)?;
                }
                let variant = self.profile.variant(operation);
                (
                    BoundExprKind::Call {
                        operation,
                        overload: overload.into(),
                        arguments,
                        variant,
                    },
                    variant.result_type(if let Some(ty) = constructor_type {
                        ty
                    } else if let Some(Ok((_, ty))) = function {
                        ty
                    } else if operation == Operation::ToInt64 {
                        ValueType::int64(nullable)
                    } else if operation == Operation::ToFloat64 {
                        ValueType::float64(nullable)
                    } else if operation == Operation::ToNumeric {
                        ValueType::numeric(nullable)
                    } else if let Some(data) = exact_arithmetic {
                        ValueType { data, nullable }
                    } else if operation == Operation::MakeLine {
                        ValueType {
                            data: DataType::Geometry(
                                make_line_geometry.expect("MakeLine result type was inferred"),
                            ),
                            nullable,
                        }
                    } else if operation == Operation::Intersection {
                        ValueType {
                            data: DataType::Geometry(
                                intersection_geometry
                                    .expect("Intersection result type was inferred"),
                            ),
                            nullable,
                        }
                    } else if operation == Operation::ConvexHull {
                        ValueType {
                            data: DataType::Geometry(
                                convex_hull_geometry.expect("ConvexHull result type was inferred"),
                            ),
                            nullable,
                        }
                    } else if matches!(
                        operation,
                        Operation::Length
                            | Operation::Perimeter
                            | Operation::Area
                            | Operation::Add
                            | Operation::Subtract
                            | Operation::Multiply
                            | Operation::Divide
                    ) {
                        ValueType::float64(nullable)
                    } else if operation == Operation::NullIf {
                        ValueType::float64(true)
                    } else if operation == Operation::CaseWhen {
                        ValueType {
                            data: case_data.expect("a CASE arm type"),
                            nullable: case_nullable,
                        }
                    } else if let Some(ty) = coalesce_type {
                        ty
                    } else if operation == Operation::SubtractTimestamp {
                        ValueType::duration(TimeUnit::Microsecond, nullable)
                    } else if operation == Operation::ToTimestamp {
                        ValueType::timestamp(TimeUnit::Microsecond, nullable)
                    } else if matches!(operation, Operation::AddDays | Operation::SubtractDays) {
                        ValueType::date(nullable)
                    } else if operation == Operation::SubtractDate {
                        ValueType::int32(nullable)
                    } else if operation == Operation::DateTrunc {
                        // DateTrunc admission above requires the unit operand to
                        // be a non-null literal, so result nullability is exactly
                        // the timestamp operand's nullability.
                        ValueType::timestamp(TimeUnit::Microsecond, nullable)
                    } else if matches!(operation, Operation::Distance | Operation::X | Operation::Y)
                    {
                        // These operations can return NULL for a typed empty
                        // geometry even when every input is declared non-NULL.
                        ValueType::float64(true)
                    } else {
                        ValueType::boolean(
                            nullable
                                && !matches!(operation, Operation::IsNull | Operation::NotDistinct),
                        )
                    }),
                    dependencies,
                    "catalog-result-v1",
                )
            }
        };
        Ok(BoundExpression {
            id,
            origin: e.id,
            kind,
            value_type,
            domain: scope.domain.clone(),
            dependencies,
            inference: inference.into(),
            presentation: e.presentation.clone(),
        })
    }
}
