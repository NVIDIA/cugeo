// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An implicit bytea-to-geometry cast decodes WKB or EWKB. Overload resolution may
//! raise undefined or ambiguous function, or refuse an unadmitted type.

use super::*;
use crate::reference_catalog::{reference_catalog, ReferenceCatalog, Resolution, UNKNOWN};

const BYTEA: &str = "bytea";
const GEOMETRY: &str = "geometry";

impl Builder<'_> {
    /// `c` with its bytea arguments cast to the geometry parameters of the
    /// overload the reference chooses, or `None` when no cast applies.
    pub(in crate::frontend) fn implicit_geometry_casts(
        &self,
        c: &pg::FuncCall,
        scope: &Scope,
    ) -> Result<Option<pg::FuncCall>> {
        let types: Vec<_> = c
            .args
            .iter()
            .map(|argument| self.peek(argument, scope))
            .collect();
        let Some(positions) = self.geometry_cast_positions(c, &types)? else {
            return Ok(None);
        };
        let mut call = c.clone();
        for position in positions {
            call.args[position] = self.geometry_cast(call.args[position].clone());
        }
        Ok(Some(call))
    }

    /// The argument positions of `c` whose bytea value the overload the
    /// reference chooses casts to `geometry`, given each argument's peeked
    /// type in `types`; `None` when no cast applies.
    pub(in crate::frontend) fn geometry_cast_positions(
        &self,
        c: &pg::FuncCall,
        types: &[Option<DataType>],
    ) -> Result<Option<Vec<usize>>> {
        let parts = names(&c.funcname)?;
        let catalog = inventory(c.location)?;
        let Some((path, name)) = self.reference_routine(catalog, &parts) else {
            return Ok(None);
        };
        if !catalog.has_function_taking(name, GEOMETRY) {
            return Ok(None);
        }
        let Some(inputs) = c
            .args
            .iter()
            .zip(types)
            .map(|(argument, ty)| self.reference_type(argument, ty.as_ref()))
            .collect::<Option<Vec<_>>>()
            .filter(|inputs| inputs.contains(&BYTEA))
        else {
            return Ok(None);
        };
        let resolution = catalog.resolve_function(&path, name, &inputs);
        let call = format!("{}({})", parts.join("."), inputs.join(", "));
        let messages = [
            format!("function {call} is not unique"),
            format!("function {call} does not exist"),
        ];
        let Some(params) = self.chosen(resolution, &parts, &inputs, &messages, c.location)? else {
            return Ok(None);
        };
        Ok(Some(
            inputs
                .iter()
                .zip(params)
                .enumerate()
                .filter(|(_, (input, param))| **input == BYTEA && *param == GEOMETRY)
                .map(|(position, _)| position)
                .collect(),
        ))
    }

    /// The type a bytea argument the reference casts to `geometry` peeks as.
    pub(in crate::frontend) fn geometry_cast_type(&self) -> Option<DataType> {
        self.peek(&self.geometry_cast(pg::Node::default()), &Scope::default())
    }

    /// `a` with its bytea operands cast to the geometry operands of the
    /// operator the reference chooses, or `None` when no cast applies.
    pub(in crate::frontend) fn implicit_operator_casts(
        &self,
        a: &pg::AExpr,
        scope: &Scope,
    ) -> Result<Option<pg::AExpr>> {
        let (Some(left), Some(right)) = (a.lexpr.as_deref(), a.rexpr.as_deref()) else {
            return Ok(None);
        };
        if pg::AExprKind::try_from(a.kind).ok() != Some(pg::AExprKind::AexprOp) {
            return Ok(None);
        }
        let parts = names(&a.name)?;
        let catalog = inventory(a.location)?;
        let Some((path, name)) = self.reference_routine(catalog, &parts) else {
            return Ok(None);
        };
        if !catalog.has_operator_taking(name, GEOMETRY) {
            return Ok(None);
        }
        if self.catalog.symbol(&parts, true, a.location).is_err() {
            return Ok(None);
        }
        let types = [self.peek(left, scope), self.peek(right, scope)];
        let Some(inputs) = [left, right]
            .into_iter()
            .zip(&types)
            .map(|(operand, ty)| self.reference_type(operand, ty.as_ref()))
            .collect::<Option<Vec<_>>>()
            .filter(|inputs| inputs.contains(&BYTEA))
        else {
            return Ok(None);
        };
        let resolution = catalog.resolve_operator(&path, name, inputs[0], inputs[1]);
        let operator = format!("{} {} {}", inputs[0], parts.join("."), inputs[1]);
        let messages = [
            format!("operator is not unique: {operator}"),
            format!("operator does not exist: {operator}"),
        ];
        let Some(params) = self.chosen(resolution, &parts, &inputs, &messages, a.location)? else {
            return Ok(None);
        };
        let mut expression = a.clone();
        for ((operand, param), input) in [&mut expression.lexpr, &mut expression.rexpr]
            .into_iter()
            .zip(params)
            .zip(&inputs)
        {
            let operand = operand.as_mut().expect("binary operator");
            if param == GEOMETRY && *input == BYTEA {
                **operand = self.geometry_cast((**operand).clone());
            }
        }
        Ok(Some(expression))
    }

    /// The parameter types the resolved overload takes at each argument,
    /// when it casts a bytea argument to `geometry`. `messages` are
    /// PostgreSQL's ambiguous and undefined messages for the call.
    fn chosen<'a>(
        &self,
        resolution: Resolution<'a>,
        parts: &[String],
        inputs: &[&str],
        messages: &[String; 2],
        location: i32,
    ) -> Result<Option<Vec<&'a str>>> {
        let [ambiguous, undefined] = messages;
        match resolution {
            Resolution::Unique(chosen) => {
                if let Some(other) = inputs
                    .iter()
                    .zip(&chosen.params)
                    .find(|(input, param)| **input == BYTEA && ![BYTEA, GEOMETRY].contains(*param))
                {
                    return Err(D::symbol(
                        Code::UnadmittedType,
                        location,
                        parts,
                        format!(
                            "{}({}) casts a bytea argument to {}, which has no admitted value \
                             contract",
                            parts.join("."),
                            inputs.join(", "),
                            other.1
                        ),
                    ));
                }
                Ok(inputs
                    .iter()
                    .zip(&chosen.params)
                    .any(|(input, param)| *input == BYTEA && *param == GEOMETRY)
                    .then_some(chosen.params))
            }
            Resolution::Ambiguous => Err(D::symbol(
                Code::AmbiguousFunction,
                location,
                parts,
                ambiguous,
            )),
            Resolution::Undefined => Err(D::symbol(
                Code::UndefinedFunction,
                location,
                parts,
                undefined,
            )),
            Resolution::Coercion => Ok(None),
        }
    }

    /// The reference type of every argument, or `None` when one has no
    /// reference type the frontend can name.
    pub(super) fn reference_inputs<'n>(
        &self,
        arguments: impl Iterator<Item = &'n pg::Node>,
        scope: &Scope,
    ) -> Option<Vec<&'static str>> {
        arguments
            .map(|argument| self.reference_type(argument, self.peek(argument, scope).as_ref()))
            .collect()
    }

    /// The reference type name of `argument`, whose peeked type is `ty`:
    /// `unknown` for an untyped string or NULL literal, the PostgreSQL type
    /// of `ty`, or, for a cast to a type the catalog gives no value contract,
    /// the reference's name for the cast's type, which the reference resolves
    /// the call over.
    pub(super) fn reference_type(
        &self,
        argument: &pg::Node,
        ty: Option<&DataType>,
    ) -> Option<&'static str> {
        match argument.node.as_ref() {
            Some(N::AConst(constant))
                if constant.isnull || matches!(constant.val, Some(pg::a_const::Val::Sval(_))) =>
            {
                return Some(UNKNOWN);
            }
            Some(N::TypeCast(cast)) if ty.is_none() => return self.reference_cast_type(cast),
            _ => {}
        }
        Some(match ty? {
            DataType::Boolean => "boolean",
            DataType::Int32 => "integer",
            DataType::Int64 => "bigint",
            DataType::Float64 => "double precision",
            DataType::Binary => BYTEA,
            DataType::Text { .. } => "text",
            DataType::Decimal { .. } | DataType::Numeric => "numeric",
            DataType::Timestamp { .. } => "timestamp without time zone",
            DataType::Date => "date",
            DataType::Duration { .. } => "interval",
            DataType::Geometry(_) => GEOMETRY,
            DataType::Geography(_) => "geography",
            DataType::Opaque { .. } => return None,
        })
    }

    /// The reference's name for the scalar type `cast` names, found by
    /// `typname` in the reference schemas the cast's schema, or the search
    /// path, maps to; `None` when no such schema declares it.
    fn reference_cast_type(&self, cast: &pg::TypeCast) -> Option<&'static str> {
        let type_name = cast.type_name.as_ref()?;
        if type_name.setof || type_name.pct_type || !type_name.array_bounds.is_empty() {
            return None;
        }
        let parts = names(&type_name.names).ok()?;
        let reference = reference_catalog().ok()?;
        let (path, name) = self.reference_routine(reference, &parts)?;
        reference.type_named(&path, name)
    }

    /// The type of the binary operator expression `a` as the reference
    /// resolves it: the chosen operator's result type or, when an operand
    /// has no reference type the frontend can name, the result type every
    /// operator of the name on the path returns. `None` when the operator
    /// does not resolve or its result is a type the frontend does not
    /// represent.
    pub(in crate::frontend) fn peek_operator(
        &self,
        a: &pg::AExpr,
        scope: &Scope,
    ) -> Option<DataType> {
        let parts = names(&a.name).ok()?;
        let catalog = reference_catalog().ok()?;
        let (path, name) = self.reference_routine(catalog, &parts)?;
        let operands = [a.lexpr.as_deref()?, a.rexpr.as_deref()?];
        let inputs = operands
            .map(|operand| self.reference_type(operand, self.peek(operand, scope).as_ref()));
        let result = match inputs {
            [Some(left), Some(right)] => match catalog.resolve_operator(&path, name, left, right) {
                Resolution::Unique(chosen) => chosen.result?,
                _ => return None,
            },
            _ => catalog.operator_result(&path, name)?,
        };
        Some(match result {
            "boolean" => DataType::Boolean,
            "integer" => DataType::Int32,
            "bigint" => DataType::Int64,
            "double precision" => DataType::Float64,
            "numeric" => DataType::Numeric,
            "text" => ValueType::text(false).data,
            BYTEA => DataType::Binary,
            "date" => DataType::Date,
            "timestamp without time zone" => DataType::Timestamp {
                unit: TimeUnit::Microsecond,
            },
            "interval" => DataType::Duration {
                unit: TimeUnit::Microsecond,
            },
            GEOMETRY => generic_geometry().data,
            _ => return None,
        })
    }

    /// The reference schemas and bare name of the routine `parts` names;
    /// `None` for a name of more than two parts, or one qualified by a schema
    /// that maps to no reference schema and has no admitted function contract.
    /// A declared function in such a schema has its canonical reference meaning.
    pub(super) fn reference_routine<'p>(
        &self,
        reference: &'static ReferenceCatalog,
        parts: &'p [String],
    ) -> Option<(Vec<&'static str>, &'p str)> {
        let (schema, name) = match parts {
            [name] => (None, name),
            [schema, name] => (Some(schema.as_str()), name),
            _ => return None,
        };
        Some((
            self.catalog.reference_path(reference, schema).or_else(|| {
                self.catalog.symbol(parts, false, -1).ok()?;
                Some(reference.search_path())
            })?,
            name.as_str(),
        ))
    }

    /// `argument::geometry`, naming the geometry type the catalog declares
    /// first on the search path.
    fn geometry_cast(&self, argument: pg::Node) -> pg::Node {
        let location = location(&argument);
        let names = self
            .catalog
            .search_path
            .iter()
            .find_map(|schema| {
                self.catalog
                    .types
                    .iter()
                    .find(|t| t.schema == *schema && t.meaning == SqlTypeMeaning::Geometry)
            })
            .map_or_else(
                || vec![GEOMETRY.to_owned()],
                |t| vec![t.schema.clone(), t.name.clone()],
            );
        pg::Node {
            node: Some(N::TypeCast(Box::new(pg::TypeCast {
                arg: Some(Box::new(argument)),
                type_name: Some(pg::TypeName {
                    names: names
                        .into_iter()
                        .map(|sval| pg::Node {
                            node: Some(N::String(pg::String { sval })),
                        })
                        .collect(),
                    typemod: -1,
                    location,
                    ..Default::default()
                }),
                location,
            }))),
        }
    }
}

fn inventory(location: i32) -> Result<&'static crate::reference_catalog::ReferenceCatalog> {
    reference_catalog().map_err(|error| {
        D::new(
            Code::Unsupported,
            location,
            "reference inventory",
            format!("the embedded reference inventory failed to load: {error:?}"),
        )
    })
}
