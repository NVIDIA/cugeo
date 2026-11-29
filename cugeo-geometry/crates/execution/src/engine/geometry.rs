// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed geometry requests over declared input occurrence relations.
//!
//! Geometry values remain native-owned. Binary ingress uses canonical WKB
//! decode; a scalar is a retained one-row relation, not an expression parser.
use super::{EngineBuilder, EngineError, EngineJoin, ExprHandle, RelationHandle};
use cugeo_geometry_plan::{catalog::Operation, *};
use std::collections::BTreeMap;

pub enum GeometryRequest {
    Nearest {
        left: String,
        right: String,
        max_distance: Option<f64>,
    },
    GeometryType {
        column: String,
    },
    NPoints {
        column: String,
    },
    Paired {
        operation: Operation,
        left: String,
        right: String,
    },
    DWithin {
        column: String,
        radius: f64,
    },
    Join {
        left: String,
        right: String,
        how: EngineJoin,
    },
    IsEmpty {
        column: String,
    },
    Project {
        columns: Vec<String>,
    },
    IsNull {
        columns: Vec<String>,
    },
    Area {
        column: String,
    },
    Length {
        column: String,
    },
    Bounds {
        column: String,
    },
    Centroid {
        column: String,
    },
    Envelope {
        column: String,
    },
    Buffer {
        column: String,
        distance: Option<f64>,
        resolution: i32,
    },
    SetSrid {
        column: String,
        srid: i32,
    },
    Intersects {
        column: String,
        scalar_left: bool,
    },
    Within {
        column: String,
    },
    Contains {
        column: String,
    },
    Covers {
        column: String,
    },
    CoveredBy {
        column: String,
    },
    Touches {
        column: String,
    },
    Disjoint {
        column: String,
    },
    Distance {
        column: String,
    },
}

fn geometry_field<'a>(
    schema: &'a SchemaSnapshot,
    input: &str,
    column: &str,
) -> Result<&'a Field, EngineError> {
    let declaration = schema
        .inputs
        .iter()
        .find(|s| s.name == input)
        .ok_or_else(|| EngineError::MissingInput(input.into()))?;
    let mut fields = declaration.fields.iter().filter(|f| f.name == column);
    let field = fields.next().ok_or(EngineError::MissingField)?;
    if fields.next().is_some() {
        return Err(EngineError::AmbiguousField);
    }
    Ok(field)
}

fn geometry_value(
    builder: &mut EngineBuilder<'_>,
    read: &RelationHandle,
    field: &Field,
) -> Result<ExprHandle, EngineError> {
    let value = builder.field(&builder.source_field(read, field.id)?)?;
    if field.value_type.data == DataType::Binary {
        builder.call(Operation::GeomFromWkb, &[&value])
    } else {
        Ok(value)
    }
}

fn geometry(
    builder: &mut EngineBuilder<'_>,
    schema: &SchemaSnapshot,
    input: &str,
    read: &RelationHandle,
    column: &str,
) -> Result<ExprHandle, EngineError> {
    geometry_value(builder, read, geometry_field(schema, input, column)?)
}

/// Compile projection, row state, measures, scalar work or spatial pair ranks
/// through the shared binder. `rows` identifies the left occurrence relation.
/// For Join, `scalar` identifies the right relation with unrestricted row count;
/// each whole Read is numbered before matching. The registered native Read and
/// Window row-identity contract maps these 1-based ranks to input positions.
/// The two Int64 output fields are `left` and `right`; a left-unmatched row has
/// a present left rank and a NULL right rank. No geometry is published.
/// Nearest publishes the same two ranks and a nonnullable native distance.
/// Left completion belongs to the caller. Paired requires equal-length
/// occurrence inputs and pairs their ordered occurrences, returning `value`
/// in that order. Other binary requests require a
/// caller-validated single-row `scalar` input whose geometry field is `geometry`.
/// `stored_srids` carries the readers' actual stored identities; the owned
/// scalar is interpreted in receiver coordinates, independently of CRS text.
/// A missing stored identity for scalar work returns `EngineError::MissingField`.
/// NULL propagation, operation domains and errors remain binder/native-owned.
///
/// # Errors
/// Returns `EngineError` for missing/ambiguous input geometry or stored SRIDs,
/// or builder ownership and extent limits. Semantic refusals remain in `BindingOutcome`.
pub fn compile(
    request: &GeometryRequest,
    rows: &str,
    scalar: &str,
    stored_srids: &BTreeMap<(String, String), i32>,
    schema: &SchemaSnapshot,
    environment: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> Result<BindingOutcome, EngineError> {
    let mut builder = EngineBuilder::new(schema, environment, limits);
    let read = builder.read(rows)?;
    let (input, names, expressions) = match request {
        GeometryRequest::Nearest {
            left,
            right,
            max_distance,
        } => {
            let left_value = geometry(&mut builder, schema, rows, &read, left)?;
            let left_numbered = numbered_geometry(&mut builder, schema, rows, &read, &left_value)?;
            let right_read = builder.read(scalar)?;
            let right_value = geometry(&mut builder, schema, scalar, &right_read, right)?;
            let right_numbered =
                numbered_geometry(&mut builder, schema, scalar, &right_read, &right_value)?;
            let query = builder.field(&builder.output_field(&left_numbered, 0)?)?;
            let target = builder.field(&builder.output_field(&right_numbered, 0)?)?;
            let joined = builder.nearest(
                &left_numbered,
                &right_numbered,
                &query,
                &target,
                KnnSelection::AllMinimum {
                    max_distance: max_distance.map(f64::to_bits),
                },
            )?;
            let a = builder.field(&builder.output_field(&joined, 1)?)?;
            let b = builder.field(&builder.output_field(&joined, 3)?)?;
            let distance = builder.call(Operation::Distance, &[&query, &target])?;
            (
                joined,
                vec!["left".into(), "right".into(), "distance".into()],
                vec![a, b, distance],
            )
        }
        GeometryRequest::GeometryType { column } | GeometryRequest::NPoints { column } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let operation = if matches!(request, GeometryRequest::GeometryType { .. }) {
                Operation::StGeometryType
            } else {
                Operation::NPoints
            };
            let result = builder.call(operation, &[&value])?;
            (read, vec![column.clone()], vec![result])
        }
        GeometryRequest::Paired {
            left,
            right,
            operation,
        } => {
            let a = geometry(&mut builder, schema, rows, &read, left)?;
            let left = numbered_geometry(&mut builder, schema, rows, &read, &a)?;
            let right_read = builder.read(scalar)?;
            let b = geometry(&mut builder, schema, scalar, &right_read, right)?;
            let right = numbered_geometry(&mut builder, schema, scalar, &right_read, &b)?;
            let a_rank = builder.field(&builder.output_field(&left, 1)?)?;
            let b_rank = builder.field(&builder.output_field(&right, 1)?)?;
            let equal = builder.call(Operation::Equal, &[&a_rank, &b_rank])?;
            let joined = builder.join(&left, &right, EngineJoin::Inner, &equal)?;
            let ordered = builder.sort(
                &joined,
                &[(&a_rank, SortDirection::Ascending, NullPlacement::Last)],
            )?;
            let a = builder.field(&builder.output_field(&ordered, 0)?)?;
            let b = builder.field(&builder.output_field(&ordered, 2)?)?;
            let value = builder.call(*operation, &[&a, &b])?;
            (ordered, vec!["value".into()], vec![value])
        }
        GeometryRequest::Join { left, right, how } => {
            let left_value = geometry(&mut builder, schema, rows, &read, left)?;
            let left_numbered = numbered_geometry(&mut builder, schema, rows, &read, &left_value)?;
            let right_read = builder.read(scalar)?;
            let right_value = geometry(&mut builder, schema, scalar, &right_read, right)?;
            let right_numbered =
                numbered_geometry(&mut builder, schema, scalar, &right_read, &right_value)?;
            let joined = spatial_join(
                &mut builder,
                &left_numbered,
                &right_numbered,
                0,
                0,
                *how,
                Operation::Intersects,
            )?;
            let a = builder.field(&builder.output_field(&joined, 1)?)?;
            let b = builder.field(&builder.output_field(&joined, 3)?)?;
            (joined, vec!["left".into(), "right".into()], vec![a, b])
        }
        GeometryRequest::IsEmpty { column } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let empty = builder.call(Operation::IsEmpty, &[&value])?;
            (read, vec![column.clone()], vec![empty])
        }
        GeometryRequest::Project { columns } => {
            let values = columns
                .iter()
                .map(|name| geometry(&mut builder, schema, rows, &read, name))
                .collect::<Result<Vec<_>, _>>()?;
            (read, columns.clone(), values)
        }
        GeometryRequest::Area { column } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let area = builder.call(Operation::Area, &[&value])?;
            (read, vec![column.clone()], vec![area])
        }
        GeometryRequest::Length { column } => {
            let field = geometry_field(schema, rows, column)?;
            let value = geometry_value(&mut builder, &read, field)?;
            let measured = match &field.value_type.data {
                DataType::Geometry(ty)
                    if !ty.families.is_empty()
                        && ty.families.iter().all(|family| {
                            matches!(
                                family,
                                Family::Point
                                    | Family::MultiPoint
                                    | Family::Polygon
                                    | Family::MultiPolygon
                            )
                        }) =>
                {
                    builder.call(Operation::Perimeter, &[&value])?
                }
                DataType::Geometry(ty)
                    if !ty.families.is_empty()
                        && ty.families.iter().all(|family| {
                            matches!(
                                family,
                                Family::Point
                                    | Family::MultiPoint
                                    | Family::LineString
                                    | Family::MultiLineString
                            )
                        }) =>
                {
                    builder.call(Operation::Length, &[&value])?
                }
                _ => {
                    let length = builder.call(Operation::Length, &[&value])?;
                    let perimeter = builder.call(Operation::Perimeter, &[&value])?;
                    builder.call(Operation::Add, &[&length, &perimeter])?
                }
            };
            (read, vec![column.clone()], vec![measured])
        }
        GeometryRequest::Centroid { column } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let centroid = builder.call(Operation::Centroid, &[&value])?;
            (read, vec!["0".into()], vec![centroid])
        }
        GeometryRequest::Envelope { column } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let envelope = builder.call(Operation::Envelope, &[&value])?;
            (read, vec!["0".into()], vec![envelope])
        }
        GeometryRequest::Buffer {
            column,
            distance,
            resolution,
        } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let distance = builder.literal(
                &distance.map_or(Literal::Null, |value| Literal::Float64(value.to_bits())),
                &ValueType::float64(distance.is_none()),
            )?;
            let resolution =
                builder.literal(&Literal::Int32(*resolution), &ValueType::int32(false))?;
            let buffered = builder.call(Operation::Buffer, &[&value, &distance, &resolution])?;
            (read, vec!["0".into()], vec![buffered])
        }
        GeometryRequest::SetSrid { column, srid } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let srid = builder.literal(&Literal::Int32(*srid), &ValueType::int32(false))?;
            let labelled = builder.call(Operation::SetSrid, &[&value, &srid])?;
            (read, vec![column.clone()], vec![labelled])
        }
        GeometryRequest::Bounds { column } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let values = [
                Operation::XMin,
                Operation::YMin,
                Operation::XMax,
                Operation::YMax,
            ]
            .into_iter()
            .map(|operation| builder.call(operation, &[&value]))
            .collect::<Result<Vec<_>, _>>()?;
            let names = ["minx", "miny", "maxx", "maxy"]
                .into_iter()
                .map(String::from)
                .collect();
            (read, names, values)
        }
        GeometryRequest::IsNull { columns } => {
            let values = columns
                .iter()
                .map(|name| {
                    let value = geometry(&mut builder, schema, rows, &read, name)?;
                    builder.call(Operation::IsNull, &[&value])
                })
                .collect::<Result<Vec<_>, _>>()?;
            (read, columns.clone(), values)
        }
        GeometryRequest::Intersects { column, .. }
        | GeometryRequest::Contains { column }
        | GeometryRequest::Covers { column }
        | GeometryRequest::CoveredBy { column }
        | GeometryRequest::Touches { column }
        | GeometryRequest::Disjoint { column }
        | GeometryRequest::Within { column }
        | GeometryRequest::Distance { column }
        | GeometryRequest::DWithin { column, .. } => {
            let value = geometry(&mut builder, schema, rows, &read, column)?;
            let scalar_read = builder.read(scalar)?;
            let literal = geometry(&mut builder, schema, scalar, &scalar_read, "geometry")?;
            let row_srid = stored_srids
                .get(&(rows.into(), column.clone()))
                .ok_or(EngineError::MissingField)?;
            let scalar_srid = stored_srids
                .get(&(scalar.into(), "geometry".into()))
                .ok_or(EngineError::MissingField)?;
            let literal = if row_srid == scalar_srid {
                literal
            } else {
                let srid = builder.literal(&Literal::Int32(*row_srid), &ValueType::int32(false))?;
                builder.call(Operation::SetSrid, &[&literal, &srid])?
            };
            let scalar_read = builder.limit(&scalar_read, 1)?;
            let condition = builder.literal(&Literal::Boolean(true), &ValueType::boolean(false))?;
            let input = builder.join(&read, &scalar_read, EngineJoin::Inner, &condition)?;
            let arguments = if matches!(
                request,
                GeometryRequest::Intersects {
                    scalar_left: true,
                    ..
                }
            ) {
                [&literal, &value]
            } else {
                [&value, &literal]
            };
            let operation = match request {
                GeometryRequest::Within { .. } => Operation::Within,
                GeometryRequest::Contains { .. } => Operation::Contains,
                GeometryRequest::Covers { .. } => Operation::Covers,
                GeometryRequest::CoveredBy { .. } => Operation::CoveredBy,
                GeometryRequest::Touches { .. } => Operation::Touches,
                GeometryRequest::Distance { .. } => Operation::Distance,
                _ => Operation::Intersects,
            };
            let predicate = if let GeometryRequest::DWithin { radius, .. } = request {
                let radius = builder.literal(
                    &Literal::Float64(radius.to_bits()),
                    &ValueType::float64(false),
                )?;
                builder.call(Operation::DWithin, &[arguments[0], arguments[1], &radius])?
            } else {
                builder.call(operation, &arguments)?
            };
            let predicate = if matches!(request, GeometryRequest::Disjoint { .. }) {
                builder.call(Operation::Not, &[&predicate])?
            } else {
                predicate
            };
            (input, vec![column.clone()], vec![predicate])
        }
    };
    let projection = names
        .iter()
        .zip(&expressions)
        .map(|(name, value)| (name.as_str(), value))
        .collect::<Vec<_>>();
    let root = builder.project(&input, &projection)?;
    builder.bind(&root)
}

fn numbered_geometry(
    builder: &mut EngineBuilder<'_>,
    schema: &SchemaSnapshot,
    input: &str,
    read: &RelationHandle,
    value: &ExprHandle,
) -> Result<RelationHandle, EngineError> {
    let numbered = builder.number_occurrences(read)?;
    let count = schema
        .inputs
        .iter()
        .find(|s| s.name == input)
        .ok_or_else(|| EngineError::MissingInput(input.into()))?
        .fields
        .len();
    let rank = builder.field(&builder.output_field(&numbered, count)?)?;
    builder.project(&numbered, &[("geometry", value), ("occurrence", &rank)])
}

pub(crate) fn spatial_join(
    builder: &mut EngineBuilder<'_>,
    left: &RelationHandle,
    right: &RelationHandle,
    left_geometry: usize,
    right_geometry: usize,
    how: EngineJoin,
    operation: Operation,
) -> Result<RelationHandle, EngineError> {
    let a = builder.field(&builder.output_field(left, left_geometry)?)?;
    let b = builder.field(&builder.output_field(right, right_geometry)?)?;
    let predicate = builder.call(operation, &[&a, &b])?;
    builder.join(left, right, how, &predicate)
}
