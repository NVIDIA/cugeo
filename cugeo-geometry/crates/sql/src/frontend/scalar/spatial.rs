// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geometry `<->` and `ST_Distance` have the same value, NULL and error
//! behavior, including EMPTY operands and mixed SRIDs.

use super::*;

/// The number of leading geometry operands of a planar catalog operation.
pub(super) fn geometry_arity(operation: Operation) -> usize {
    match operation {
        Operation::X
        | Operation::Y
        | Operation::Length
        | Operation::Area
        | Operation::ConvexHull
        | Operation::IsEmpty => 1,
        _ => 2,
    }
}

impl Builder<'_> {
    pub(super) fn geography_metric(
        &self,
        operation: Operation,
        operands: &[&pg::Node],
        scope: &Scope,
    ) -> bool {
        operands.len() == operation.arity() + 1
            || operands
                .iter()
                .take(2)
                .any(|arg| matches!(self.peek(arg, scope), Some(DataType::Geography(_))))
    }

    pub(super) fn geography_metric_operand(
        &self,
        operation: Operation,
        index: usize,
        operand: &pg::Node,
        scope: &Scope,
    ) -> DataType {
        if index < 2 {
            if matches!(self.peek(operand, scope), Some(DataType::Geometry(_))) {
                generic_geometry().data
            } else {
                generic_geography().data
            }
        } else if operation == Operation::DWithin && index == 2 {
            DataType::Float64
        } else {
            DataType::Boolean
        }
    }

    fn geography_metric_call(
        &mut self,
        operation: Operation,
        operands: &[&pg::Node],
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let mut args = vec![];
        for (index, operand) in operands.iter().enumerate() {
            let expected = self.geography_metric_operand(operation, index, operand, scope);
            let mut arg = self.expr(operand, scope, Some(expected), post, depth + 1)?;
            if index < 2 && matches!(arg.ty.data, DataType::Geometry(_)) {
                let ty = cugeo_geometry_plan::functions::geography_cast_type(&arg.ty)
                    .map_err(|reason| D::new(Code::Unsupported, loc, "geography cast", reason))?;
                arg = self.call(Operation::ToGeography.id(), vec![arg], ty, loc)?;
            }
            if operation == Operation::DWithin && index == 2 {
                arg = self.coerce_float64(arg, loc)?;
            }
            args.push(arg);
        }
        let types: Vec<_> = args.iter().map(|arg| &arg.ty).collect();
        let (_, result) = cugeo_geometry_plan::functions::typed_signature(operation, &types)
            .expect("metric signature")
            .map_err(|reason| D::new(Code::TypeMismatch, loc, operation.id(), reason))?;
        if operation == Operation::Distance && args.iter().any(|arg| self.is_null_literal(arg)) {
            return self.null_of(result.data, loc);
        }
        self.call(operation.id(), args, result, loc)
    }
    /// Whether `a` is a binary operator whose catalog meaning is planar
    /// distance (`geometry <-> geometry`).
    pub(in crate::frontend) fn distance_operator(&self, a: &pg::AExpr) -> bool {
        a.lexpr.is_some()
            && a.rexpr.is_some()
            && pg::AExprKind::try_from(a.kind).ok() == Some(pg::AExprKind::AexprOp)
            && names(&a.name).is_ok_and(|op| {
                self.catalog.symbol(&op, true, a.location).ok() == Some(SqlMeaning::Distance)
            })
    }

    /// Lowers a spatial catalog call, including typed Geography metric overloads.
    pub(super) fn spatial_operation(
        &mut self,
        operation: Operation,
        operands: &[&pg::Node],
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        if matches!(operation, Operation::Distance | Operation::DWithin)
            && self.geography_metric(operation, operands, scope)
        {
            return self.geography_metric_call(operation, operands, scope, post, depth, loc);
        }
        let geometry_arity = geometry_arity(operation);
        let mut args = vec![];
        for (index, a) in operands.iter().enumerate() {
            let expected = if index < geometry_arity {
                generic_geometry().data
            } else {
                DataType::Float64
            };
            let arg = self.expr(a, scope, Some(expected), post, depth + 1)?;
            args.push(if operation == Operation::DWithin && index == 2 {
                self.coerce_float64(arg, loc)?
            } else {
                arg
            });
        }
        if args[..geometry_arity]
            .iter()
            .any(|a| !matches!(a.ty.data, DataType::Geometry(_)))
        {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                operation.id(),
                "geometry operands required",
            ));
        }
        let geometries = || {
            args[..geometry_arity].iter().map(|argument| {
                let DataType::Geometry(geometry) = &argument.ty.data else {
                    unreachable!()
                };
                geometry
            })
        };
        // The reference accepts Z Points in ST_MakeLine and non-XY
        // LineStrings in ST_Length; this planar XY implementation refuses
        // non-XY operands as unsupported.
        if matches!(operation, Operation::MakeLine | Operation::Length)
            && geometries().any(|geometry| !geometry.axes.contains(&Axes::XY))
        {
            return Err(D::new(
                Code::Unsupported,
                loc,
                operation.id(),
                "only planar XY geometry operands are admitted",
            ));
        }
        let nullable = args.iter().any(|a| a.ty.nullable);
        let result = if operation == Operation::MakeLine {
            let DataType::Geometry(mut geometry) = args[0].ty.data.clone() else {
                unreachable!()
            };
            geometry.families = [Family::LineString].into();
            geometry.axes = [Axes::XY].into();
            ValueType {
                data: DataType::Geometry(geometry),
                nullable,
            }
        } else if matches!(operation, Operation::Intersection | Operation::ConvexHull) {
            let DataType::Geometry(mut geometry) = args[0].ty.data.clone() else {
                unreachable!()
            };
            geometry.families = Family::all();
            geometry.axes = [Axes::XY].into();
            geometry.may_be_empty = true;
            ValueType {
                data: DataType::Geometry(geometry),
                nullable,
            }
        } else if matches!(operation, Operation::Length | Operation::Area) {
            ValueType::float64(nullable)
        } else if matches!(operation, Operation::Distance | Operation::X | Operation::Y) {
            // Distance and ordinate accessors additionally return NULL
            // for typed empty geometries, independent of input
            // nullability.
            ValueType::float64(true)
        } else {
            ValueType::boolean(nullable)
        };
        // PostgreSQL folds a STRICT function of a NULL constant
        // to a NULL of its result type (eval_const_expressions);
        // every spatial operation here is strict. A predicate
        // keeps its call: its stages already evaluate a NULL
        // operand (a NULL ST_DWithin radius plans the join with
        // the SQL meaning, matching nothing), while a value
        // function of a NULL geometry has no stage operand.
        if result.data != DataType::Boolean
            && args.iter().any(|argument| self.is_null_literal(argument))
        {
            return self.null_of(result.data, loc);
        }
        self.call(operation.id(), args, result, loc)
    }
}
