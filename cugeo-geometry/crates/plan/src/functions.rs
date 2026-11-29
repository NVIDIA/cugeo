// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owns: the overloads and result types of the unary geometry functions
//! (centroid, envelope, buffer, point count, geometry type, box ordinates,
//! SRID, WKB and EWKB),
//! the Touches and Equals predicates' operands, ST_DistanceSphere's overloads,
//! the overlays ST_Difference, ST_Union
//! and ST_SymDifference, the ST_Union aggregate's result type, ST_MakeValid
//! and its option strings, literal SRID labeling/transform, floor and
//! extract/date_part.
//! The binder and every frontend share these, so a frontend's result type is
//! the binder's.
//! Does not own: the generic call binding that consumes them
//! (binder/expressions.rs) or interpretation requirements
//! (binder/requirements.rs).

use crate::catalog::{Operation, EXTRACT_FIELDS};
use crate::{Axes, DataType, Family, GeometryType, PropertyState, TimeUnit, ValueType};

/// Explicit geography construction. Preserve stored shape and interpretation;
/// the operation body normalizes XY and validates geographic SRIDs under demand.
/// An absent or zero SRID becomes 4326; explicit labels survive. A per-value
/// CRS becomes unknown because its zero labels change during construction.
///
/// # Errors
/// Returns a reason when the source is not Geometry or lacks an explicit CRS
/// declaration.
pub fn geography_cast_type(source: &ValueType) -> Result<ValueType, &'static str> {
    let DataType::Geometry(mut geometry) = source.data.clone() else {
        return Err("geography construction requires Geometry");
    };
    let crs = geometry
        .properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .ok_or("geography construction requires an explicit CRS declaration")?;
    if crs.value == crate::PropertyState::Absent
        || matches!(&crs.value, crate::PropertyState::Uniform(Some(crate::PropertyValue::Crs(crate::Crs::Opaque { producer, identity }))) if producer == "postgis:srid" && identity == "0")
    {
        crs.value =
            crate::PropertyState::Uniform(Some(crate::PropertyValue::Crs(crate::Crs::Opaque {
                producer: "postgis:srid".into(),
                identity: "4326".into(),
            })));
    } else if matches!(crs.value, crate::PropertyState::PerValue(_)) {
        crs.value = crate::PropertyState::Unknown;
    }
    Ok(ValueType {
        data: DataType::Geography(geometry),
        nullable: source.nullable,
    })
}

/// Planar distance uses two Geometry operands; geography uses two Geography
/// operands and an optional Boolean mode (omitted means spheroid). Every form
/// returns nullable Float64 because EMPTY yields NULL. No SRID selects a mode.
///
/// # Errors
/// Returns a reason for any other arity or operand types, including a mode on
/// Geometry or a non-Boolean mode.
pub fn distance_signature(args: &[&ValueType]) -> Result<(&'static str, ValueType), &'static str> {
    let overload =
        match args {
            [a, b]
                if matches!(
                    (&a.data, &b.data),
                    (DataType::Geometry(_), DataType::Geometry(_))
                ) =>
            {
                "geometry_geometry"
            }
            [a, b]
                if matches!(
                    (&a.data, &b.data),
                    (DataType::Geography(_), DataType::Geography(_))
                ) =>
            {
                "geography_geography"
            }
            [a, b, mode]
                if matches!(
                    (&a.data, &b.data),
                    (DataType::Geography(_), DataType::Geography(_))
                ) && mode.data == DataType::Boolean =>
            {
                "geography_geography_boolean"
            }
            _ => return Err(
                "Distance requires Geometry pairs or Geography pairs with optional Boolean mode",
            ),
        };
    Ok((overload, ValueType::float64(true)))
}

/// DWithin takes a Float64 radius in coordinate units for Geometry or meters
/// for Geography. Only Geography accepts a Boolean mode (default spheroid).
/// Every operand is strict; EMPTY does not add result nullability.
///
/// # Errors
/// Returns a reason, checked in this order, for arity other than three or four,
/// operands and mode that `distance_signature` rejects, or a non-Float64 radius.
pub fn dwithin_signature(args: &[&ValueType]) -> Result<(&'static str, ValueType), &'static str> {
    let (pair, radius) =
        match args {
            [a, b, radius] => (distance_signature(&[a, b]), radius),
            [a, b, radius, mode] => (distance_signature(&[a, b, mode]), radius),
            _ => return Err(
                "DWithin requires two spatial operands, Float64 radius and optional Boolean mode",
            ),
        };
    let (pair, _) = pair.map_err(|_| {
        "DWithin requires Geometry pairs or Geography pairs with optional Boolean mode"
    })?;
    if radius.data != DataType::Float64 {
        return Err("DWithin requires an explicit Float64 radius");
    }
    let overload = match pair {
        "geometry_geometry" => "geometry_geometry_float64",
        "geography_geography" => "geography_geography_float64",
        "geography_geography_boolean" => "geography_geography_float64_boolean",
        _ => unreachable!(),
    };
    Ok((
        overload,
        ValueType::boolean(args.iter().any(|arg| arg.nullable)),
    ))
}

/// WKB interpretation: unary preserves each record's EWKB SRID, zero without
/// one; an explicit normalized label overrides it without moving coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum WkbDecodePolicy {
    Unary,
    Explicit { srid: i32 },
}

impl WkbDecodePolicy {
    pub const fn srid(self) -> i32 {
        match self {
            Self::Unary => 0,
            Self::Explicit { srid } => srid,
        }
    }
}

/// Binary WKB with an optional literal int4 label. The explicit overload
/// overrides encoded SRID, including an explicit zero. Unary Geometry is an
/// identity; labeling Geometry is a different operation.
///
/// # Errors
/// Returns a reason for wrong arity, source or label types, a nonliteral label,
/// or a geometry lacking the CRS declaration needed for labeling.
pub fn wkb_decode_signature(
    args: &[&ValueType],
    label: Option<&crate::Literal>,
) -> Result<(&'static str, ValueType), &'static str> {
    match (args, label) {
        ([source], None) => match source.data {
            DataType::Binary => Ok((
                "binary_wkb",
                ValueType {
                    data: DataType::Geometry(
                        GeometryType::planar(Family::all()).with_crs(PropertyState::Unknown),
                    ),
                    nullable: source.nullable,
                },
            )),
            DataType::Geometry(_) => Ok(("geometry_identity", (*source).clone())),
            _ => Err("ST_GeomFromWKB requires Binary or Geometry"),
        },
        ([source, label_type], Some(crate::Literal::Int32(label)))
            if source.data == DataType::Binary && **label_type == ValueType::int32(false) =>
        {
            let geometry = ValueType::geometry(Family::all(), source.nullable);
            let (_, result) =
                set_srid_signature(&[&geometry, label_type], &crate::Literal::Int32(*label))
                    .map_err(|_| "WKB label requires an explicit CRS contract")?;
            Ok(("binary_wkb_srid_literal", result))
        }
        _ => Err("ST_GeomFromWKB requires Binary and a non-null Int32 literal"),
    }
}

/// Read the exact policy of a verified Binary decode, preserving the distinction
/// between unary and explicit zero. Geometry identity calls return `None`.
pub fn wkb_decode(
    expression: &crate::BoundExpression,
    expressions: &[crate::BoundExpression],
) -> Option<(crate::OccurrenceId, WkbDecodePolicy)> {
    let crate::BoundExprKind::Call {
        operation: Operation::GeomFromWkb,
        overload,
        arguments,
        ..
    } = &expression.kind
    else {
        return None;
    };
    match (overload.as_str(), arguments.as_slice()) {
        ("binary_wkb", [source]) => Some((*source, WkbDecodePolicy::Unary)),
        ("binary_wkb_srid_literal", [source, label]) => {
            let label = expressions.iter().find(|value| value.id == *label)?;
            let crate::BoundExprKind::Literal {
                value: crate::Literal::Int32(srid),
            } = label.kind
            else {
                return None;
            };
            Some((
                *source,
                WkbDecodePolicy::Explicit {
                    srid: postgis_srid(srid),
                },
            ))
        }
        _ => None,
    }
}

/// Maps nonpositive int4 labels to 0 and labels above 999999 to
/// `999000 + label % 999`. Coordinates are unchanged.
pub const fn postgis_srid(srid: i32) -> i32 {
    if srid <= 0 {
        0
    } else if srid > 999_999 {
        999_000 + srid % 999
    } else {
        srid
    }
}

/// The bound overload and result type of `operation` over operands of types
/// `args` (`field`: the first operand's text when it is a non-null text
/// literal), or the reason the operands do not match it; `None` for
/// operations bound elsewhere.
pub fn signature(
    operation: Operation,
    args: &[&ValueType],
    field: Option<&str>,
) -> Option<Result<(&'static str, ValueType), &'static str>> {
    signature_of(operation, args, Some(field))
}

/// SetSRID's literal overload and result type. `srid` is a typed Int32
/// literal or NULL; only the CRS and strict nullability change. Coordinates,
/// families, stored axes and all other interpretation properties are preserved.
///
/// # Errors
/// Returns `TypeMismatch` for wrong arity, types or literal kinds, and
/// `MissingDeclaration` when geometry lacks an explicit CRS property.
pub fn set_srid_signature(
    args: &[&ValueType],
    srid: &crate::Literal,
) -> Result<(&'static str, ValueType), crate::DiagnosticCode> {
    use crate::DiagnosticCode::TypeMismatch;
    let [geometry, label] = args else {
        return Err(TypeMismatch);
    };
    let srid = match srid {
        crate::Literal::Int32(value) => Some(*value),
        crate::Literal::Null => None,
        _ => return Err(TypeMismatch),
    };
    if label.data != DataType::Int32 {
        return Err(TypeMismatch);
    }
    let normalized = postgis_srid(srid.unwrap_or(0));
    srid_result(
        geometry,
        label,
        srid.is_none(),
        normalized,
        "geometry_srid_literal",
    )
}

/// Transform's literal-target overload. Preserve geometry facts and strict
/// nullability, replacing only the CRS with the exact stored target SRID.
/// Zero, unknown and reserved SRIDs are guarded body errors, never bind errors.
///
/// # Errors
/// Returns `TypeMismatch` for wrong arity, types or literal kinds, and
/// `MissingDeclaration` when geometry lacks an explicit CRS property.
pub fn transform_signature(
    args: &[&ValueType],
    target: &crate::Literal,
) -> Result<(&'static str, ValueType), crate::DiagnosticCode> {
    let [geometry, label] = args else {
        return Err(crate::DiagnosticCode::TypeMismatch);
    };
    let srid = match target {
        crate::Literal::Int32(value) => Some(*value),
        crate::Literal::Null => None,
        _ => return Err(crate::DiagnosticCode::TypeMismatch),
    };
    if label.data != DataType::Int32 {
        return Err(crate::DiagnosticCode::TypeMismatch);
    }
    srid_result(
        geometry,
        label,
        srid.is_none(),
        srid.unwrap_or(0),
        "geometry_target_literal",
    )
}

fn srid_result(
    geometry: &ValueType,
    label: &ValueType,
    null: bool,
    srid: i32,
    overload: &'static str,
) -> Result<(&'static str, ValueType), crate::DiagnosticCode> {
    let mut out = geometry.clone();
    let DataType::Geometry(shape) = &mut out.data else {
        return Err(crate::DiagnosticCode::TypeMismatch);
    };
    let crs = shape
        .properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .ok_or(crate::DiagnosticCode::MissingDeclaration)?;
    crs.value = if srid == 0 {
        crate::PropertyState::Absent
    } else {
        crate::PropertyState::Uniform(Some(crate::PropertyValue::Crs(crate::Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: srid.to_string(),
        })))
    };
    out.nullable |= label.nullable || null;
    Ok((overload, out))
}

/// The geometry type a searched CASE yields over arms of types `then_type`
/// and `else_type`: the union of their families and axes, possibly empty if
/// either arm may be. An arm that is a NULL literal (`then_null`,
/// `else_null`) selects no value and leaves the other arm's type unchanged.
/// Interpretation properties (CRS, units, ...) must be declared identically by
/// both non-NULL arms: a canonical geometry type holds one value of each for
/// the whole column, so arms that differ cannot be represented. The one
/// exception is a CRS its rows decide (Unknown) in either arm, which leaves
/// the result's CRS Unknown: execution resolves it, refusing arms whose rows
/// carry different SRIDs.
///
/// # Errors
/// Returns a reason when both arms are non-NULL and their geometry
/// interpretation properties differ, other than an Unknown CRS.
pub fn case_geometry_type(
    then_type: &GeometryType,
    then_null: bool,
    else_type: &GeometryType,
    else_null: bool,
) -> Result<GeometryType, &'static str> {
    if else_null {
        return Ok(then_type.clone());
    }
    if then_null {
        return Ok(else_type.clone());
    }
    let crs = |geometry: &GeometryType| {
        geometry
            .properties
            .iter()
            .find(|property| property.id == "spatial:crs")
            .map(|property| property.value.clone())
    };
    let row_decided = crs(then_type) == Some(PropertyState::Unknown)
        || crs(else_type) == Some(PropertyState::Unknown);
    let sorted = |geometry: &GeometryType| {
        let mut properties: Vec<_> = geometry
            .properties
            .iter()
            .filter(|property| !(row_decided && property.id == "spatial:crs"))
            .cloned()
            .collect();
        properties.sort_by(|a, b| a.id.cmp(&b.id));
        properties
    };
    if sorted(then_type) != sorted(else_type)
        || crs(then_type).is_some() != crs(else_type).is_some()
    {
        return Err("searched CASE arms declare different geometry interpretation properties");
    }
    let mut geometry = then_type.clone();
    if row_decided {
        geometry = geometry.with_crs(PropertyState::Unknown);
    }
    geometry.families.extend(else_type.families.iter().copied());
    geometry.axes.extend(else_type.axes.iter().copied());
    geometry.may_be_empty |= else_type.may_be_empty;
    Ok(geometry)
}

/// The result type of scalar or aggregate union over `geometry`: polygonal
/// members yield Polygon or MultiPolygon, other mixes any family, and the
/// result may be EMPTY. The result is planar XY, the only union evaluated;
/// interpretation properties are the argument's.
pub fn union_result_type(mut geometry: GeometryType) -> GeometryType {
    geometry.families = if geometry
        .families
        .iter()
        .all(|f| matches!(f, Family::Polygon | Family::MultiPolygon))
    {
        [Family::Polygon, Family::MultiPolygon].into()
    } else {
        Family::all()
    };
    geometry.axes = [Axes::XY].into();
    geometry.may_be_empty = true;
    geometry
}

/// The `core:greatest` / `core:least` overload ordering values of `data`:
/// the types whose PostgreSQL btree order has an ordering contract here.
/// `None` for a type PostgreSQL orders that none covers (Boolean, text,
/// bytea, geometry) or that has no order.
pub fn min_max_overload(data: &DataType) -> Option<&'static str> {
    Some(match data {
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::Float64 => "float64",
        DataType::Decimal { .. } => "decimal",
        DataType::Numeric => "numeric",
        DataType::Date => "date",
        DataType::Timestamp { .. } => "timestamp",
        DataType::Duration { .. } => "duration",
        _ => return None,
    })
}

/// Whether [`signature`] binds `operation`.
pub fn binds(operation: Operation) -> bool {
    use Operation::*;
    matches!(
        operation,
        UnaryUnion
            | ToGeography
            | Distance
            | DWithin
            | CollectionExtract
            | GeomFromWkb
            | Centroid
            | Envelope
            | Boundary
            | Buffer
            | NPoints
            | GeometryType
            | StGeometryType
            | AsText
            | AsEwkt
            | XMin
            | YMin
            | XMax
            | YMax
            | Srid
            | AsBinary
            | AsEwkb
            | Touches
            | Equals
            | Difference
            | Union
            | SymDifference
            | MakeValid
            | Floor
            | ToText
            | TextConcat
            | Replace
            | Greatest
            | Least
            | Extract
            | DatePart
            | DistanceSphere
    )
}

/// [`signature`] where the operands are known only by type (a bound plan's
/// value contracts): Extract fields and Buffer options are checked by type;
/// binding checks their canonical literals before normalization.
pub fn typed_signature(
    operation: Operation,
    args: &[&ValueType],
) -> Option<Result<(&'static str, ValueType), &'static str>> {
    signature_of(operation, args, None)
}

fn signature_of(
    operation: Operation,
    args: &[&ValueType],
    field: Option<Option<&str>>,
) -> Option<Result<(&'static str, ValueType), &'static str>> {
    use Operation::*;
    if !binds(operation) {
        return None;
    }
    if !operation.accepts_arity(args.len()) {
        return Some(Err("operation arity"));
    }
    let nullable = args.iter().any(|argument| argument.nullable);
    // Derived geometries ignore Z and M; a nonempty result is XY.
    let planar = |index: usize| match &args[index].data {
        DataType::Geometry(geometry) => Some(geometry),
        _ => None,
    };
    Some(match operation {
        ToGeography => geography_cast_type(args[0]).map(|ty| ("geometry", ty)),
        Distance => distance_signature(args),
        DWithin => dwithin_signature(args),
        GeomFromWkb => wkb_decode_signature(args, None),
        CollectionExtract => match (planar(0), &args[1].data) {
            (Some(geometry), DataType::Int32) => {
                let mut out = geometry.clone();
                out.families = geometry
                    .families
                    .iter()
                    .map(|family| match family {
                        Family::Point | Family::LineString | Family::Polygon => Family::Polygon,
                        _ => Family::MultiPolygon,
                    })
                    .collect();
                out.may_be_empty = true;
                Ok(("geometry_polygon_literal", geometry_value(out, nullable)))
            }
            _ => Err("ST_CollectionExtract requires Geometry and Int32"),
        },
        UnaryUnion => planar(0)
            .map(|geometry| {
                (
                    "planar_geometry",
                    geometry_value(union_result_type(geometry.clone()), nullable),
                )
            })
            .ok_or("ST_UnaryUnion requires a Geometry operand"),
        Centroid => planar(0)
            .map(|geometry| {
                let mut out = geometry.clone();
                out.families = [Family::Point].into();
                out.axes = [Axes::XY].into();
                out.may_be_empty = true;
                ("planar_geometry", geometry_value(out, nullable))
            })
            .ok_or("ST_Centroid requires a Geometry operand"),
        Envelope => planar(0)
            .map(|geometry| {
                let mut out = geometry.clone();
                out.families
                    .extend([Family::Point, Family::LineString, Family::Polygon]);
                out.axes.insert(Axes::XY);
                ("planar_geometry", geometry_value(out, nullable))
            })
            .ok_or("ST_Envelope requires a Geometry operand"),
        Boundary => planar(0)
            .map(|geometry| {
                let mut out = geometry.clone();
                out.families = [
                    Family::Point,
                    Family::MultiPoint,
                    Family::LineString,
                    Family::MultiLineString,
                    Family::GeometryCollection,
                ]
                .into();
                out.may_be_empty = true;
                ("planar_geometry", geometry_value(out, nullable))
            })
            .ok_or("ST_Boundary requires a Geometry operand"),
        Buffer => match (planar(0), &args[1].data) {
            (Some(geometry), DataType::Float64) => {
                let mut out = geometry.clone();
                out.families = if geometry.families.iter().all(|f| *f == Family::Point) {
                    [Family::Polygon].into()
                } else {
                    [Family::Polygon, Family::MultiPolygon].into()
                };
                out.axes = [Axes::XY].into();
                out.may_be_empty = true;
                let overload = match args.get(2) {
                    None => "geometry_float64",
                    Some(option) if option.data == DataType::Int32 => "geometry_float64_int32",
                    Some(option) if matches!(option.data, DataType::Text { .. }) => {
                        "geometry_float64_text"
                    }
                    _ => {
                        return Some(Err(
                            "ST_Buffer option requires an Int32 or closed Text literal",
                        ))
                    }
                };
                Ok((overload, geometry_value(out, nullable)))
            }
            _ => Err("ST_Buffer requires a Geometry and a Float64 distance"),
        },
        NPoints => geometry(args[0])
            .map(|_| ("geometry", ValueType::int32(nullable)))
            .ok_or("ST_NPoints requires a Geometry operand"),
        GeometryType | StGeometryType => geometry(args[0])
            .map(|_| ("geometry", ValueType::text(nullable)))
            .ok_or("GeometryType requires a Geometry operand"),
        AsText | AsEwkt => match (geometry(args[0]), args.get(1).map(|digits| &digits.data)) {
            (Some(_), None) => Ok(("geometry", ValueType::text(nullable))),
            (Some(_), Some(DataType::Int32)) => Ok(("geometry_int32", ValueType::text(nullable))),
            _ => Err(
                "ST_AsText and ST_AsEWKT require a Geometry and an optional Int32 maxdecimaldigits",
            ),
        },
        XMin | YMin | XMax | YMax => geometry(args[0])
            .map(|_| ("geometry", ValueType::float64(true)))
            .ok_or("box ordinate accessors require a Geometry operand"),
        Srid => geometry(args[0])
            .map(|_| ("geometry", ValueType::int32(nullable)))
            .ok_or("ST_SRID requires a Geometry operand"),
        AsBinary | AsEwkb => match (geometry(args[0]), args.get(1).map(|order| &order.data)) {
            (Some(_), None) => Ok(("geometry", ValueType::binary(nullable))),
            (Some(_), Some(DataType::Text { .. })) => {
                Ok(("geometry_text", ValueType::binary(nullable)))
            }
            _ => Err("WKB output requires a Geometry and an optional Text byte order"),
        },
        Touches => {
            if args.iter().all(|argument| geometry(argument).is_some()) {
                Ok(("geometry_geometry", ValueType::boolean(nullable)))
            } else {
                Err("ST_Touches requires two Geometry operands")
            }
        }
        Equals => {
            if args.iter().all(|argument| geometry(argument).is_some()) {
                Ok(("geometry_geometry", ValueType::boolean(nullable)))
            } else {
                Err("ST_Equals requires two Geometry operands")
            }
        }
        DistanceSphere => match args {
            [a, b] if geometry(a).is_some() && geometry(b).is_some() => {
                Ok(("geometry_geometry", ValueType::float64(true)))
            }
            [a, b, radius]
                if geometry(a).is_some()
                    && geometry(b).is_some()
                    && radius.data == DataType::Float64 =>
            {
                Ok(("geometry_geometry_radius", ValueType::float64(nullable)))
            }
            _ => Err(
                "ST_DistanceSphere requires two Geometry operands and an optional Float64 radius",
            ),
        },
        Difference | Union | SymDifference => {
            let operands: Option<Vec<_>> = args.iter().map(|argument| geometry(argument)).collect();
            match operands {
                Some(operands) if operands.iter().all(|g| g.axes.contains(&Axes::XY)) => {
                    let mut out = operands[0].clone();
                    // An EMPTY operand's partner is returned unchanged.
                    let polygonal = |g: &crate::GeometryType| {
                        g.families
                            .iter()
                            .all(|f| matches!(f, Family::Polygon | Family::MultiPolygon))
                    };
                    out.families = if operands.iter().all(|g| polygonal(g)) {
                        [Family::Polygon, Family::MultiPolygon].into()
                    } else {
                        Family::all()
                    };
                    out.axes = [Axes::XY].into();
                    out.may_be_empty = true;
                    Ok(("geometry_geometry", geometry_value(out, nullable)))
                }
                Some(_) => Err("geometry overlays require planar XY geometry operands"),
                None => Err("geometry overlays require two Geometry operands"),
            }
        }
        MakeValid => match (geometry(args[0]), args.get(1).map(|option| &option.data)) {
            (Some(operand), None | Some(DataType::Text { .. }))
                if operand.axes.contains(&Axes::XY) =>
            {
                let mut out = operand.clone();
                out.families = Family::all();
                out.axes = [Axes::XY].into();
                out.may_be_empty = true;
                // A row whose repair fails is NULL.
                let overload = if args.len() == 1 {
                    "geometry"
                } else {
                    "geometry_text"
                };
                Ok((overload, geometry_value(out, true)))
            }
            (Some(_), None | Some(DataType::Text { .. })) => {
                Err("ST_MakeValid requires a planar XY geometry operand")
            }
            _ => Err("ST_MakeValid requires a Geometry and an optional Text parameter literal"),
        },
        Greatest | Least => {
            let data = &args[0].data;
            let Some(overload) = min_max_overload(data) else {
                return Some(Err("GREATEST/LEAST is admitted over Int32, Int64, Float64, Decimal, Numeric, Date, Timestamp and Duration"));
            };
            if args.iter().any(|argument| argument.data != *data) {
                Err("GREATEST/LEAST requires operands of one value type")
            } else {
                Ok((
                    overload,
                    ValueType {
                        data: data.clone(),
                        nullable: args.iter().all(|argument| argument.nullable),
                    },
                ))
            }
        }
        TextConcat | Replace => {
            if args
                .iter()
                .all(|argument| matches!(argument.data, DataType::Text { .. }))
            {
                let overload = if operation == TextConcat {
                    "text_text"
                } else {
                    "text_text_text"
                };
                Ok((overload, ValueType::text(nullable)))
            } else if operation == TextConcat {
                Err("text_concat is admitted over Text operands only")
            } else {
                Err("replace is admitted over Text operands only")
            }
        }
        ToText => match args[0].data {
            DataType::Int32 | DataType::Int64 => Ok(("integer_to_text", ValueType::text(nullable))),
            _ => Err("to_text is admitted over Int32 and Int64"),
        },
        Floor => match args[0].data {
            DataType::Float64 => Ok(("float64", ValueType::float64(nullable))),
            _ => Err("floor is admitted over Float64 only"),
        },
        Extract | DatePart => {
            let field = field
                .is_none_or(|field| field.is_some_and(|field| EXTRACT_FIELDS.contains(&field)))
                && *args[0] == ValueType::text(false);
            let timestamp = matches!(
                args[1].data,
                DataType::Timestamp {
                    unit: TimeUnit::Millisecond | TimeUnit::Microsecond
                }
            );
            if !(field && timestamp) {
                Err("extract/date_part requires a non-null canonical Text field literal and a millisecond/microsecond Timestamp")
            } else if operation == Extract {
                Ok(("text_timestamp", ValueType::numeric(nullable)))
            } else {
                Ok(("text_timestamp", ValueType::float64(nullable)))
            }
        }
        _ => return None,
    })
}

fn geometry(argument: &ValueType) -> Option<&crate::GeometryType> {
    match &argument.data {
        DataType::Geometry(geometry) => Some(geometry),
        _ => None,
    }
}

fn geometry_value(geometry: crate::GeometryType, nullable: bool) -> ValueType {
    ValueType {
        data: DataType::Geometry(geometry),
        nullable,
    }
}

/// Whether ST_MakeValid accepts `parameters` as its option
/// string: its first 127 bytes split on spaces into `key=value` tokens; a token without `=` is rejected; the first
/// `method` (case-insensitive key) must be `linework` or `structure` and the
/// first `keepcollapsed` `true` or `false`, values case-insensitive; other
/// keys are ignored. NULL is handled by strict-call normalization.
pub fn make_valid_parameters_accepted(parameters: &str) -> bool {
    let bytes = &parameters.as_bytes()[..parameters.len().min(127)];
    let mut tokens = Vec::new();
    for token in bytes
        .split(|byte| *byte == b' ')
        .filter(|token| !token.is_empty())
    {
        let Some(separator) = token.iter().position(|byte| *byte == b'=') else {
            return false;
        };
        tokens.push((&token[..separator], &token[separator + 1..]));
    }
    let first = |key: &[u8]| {
        tokens
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(key))
            .map(|(_, value)| *value)
    };
    let one_of = |value: Option<&[u8]>, allowed: [&[u8]; 2]| {
        value.is_none_or(|value| allowed.iter().any(|a| value.eq_ignore_ascii_case(a)))
    };
    one_of(first(b"method"), [b"linework", b"structure"])
        && one_of(first(b"keepcollapsed"), [b"true", b"false"])
}

/// The meaning of a ST_Buffer style. Round is both-sided with round
/// caps and joins; Other is valid style meaning outside that family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferStyle {
    Round { quadrant_segments: i32 },
    Other,
    Invalid,
}

/// Classify case-sensitive, space-separated ST_Buffer parameters.
/// Numeric values consume a signed decimal prefix. Later keys replace earlier
/// values; each right-side token also reverses the distance sign persistently.
/// NULL is handled by strict-call normalization, not by this parser.
pub fn classify_buffer_style(style: &str) -> BufferStyle {
    let (mut q, mut cap_round, mut join_round, mut both, mut reversed) =
        (8, true, true, true, false);
    for token in style.split(' ').filter(|token| !token.is_empty()) {
        let Some((key, value)) = token.split_once('=') else {
            return BufferStyle::Invalid;
        };
        if value.is_empty() {
            return BufferStyle::Invalid;
        }
        match key {
            "quad_segs" => q = buffer_integer_prefix(value),
            "endcap" => {
                cap_round = match value {
                    "round" => true,
                    "flat" | "butt" | "square" => false,
                    _ => return BufferStyle::Invalid,
                }
            }
            "join" => {
                join_round = match value {
                    "round" => true,
                    "mitre" | "miter" | "bevel" => false,
                    _ => return BufferStyle::Invalid,
                }
            }
            "side" => match value {
                "both" => both = true,
                "left" => both = false,
                "right" => {
                    both = false;
                    reversed = !reversed;
                }
                _ => return BufferStyle::Invalid,
            },
            "mitre_limit" | "miter_limit" => {}
            _ => return BufferStyle::Invalid,
        }
    }
    if cap_round && join_round && both && !reversed {
        BufferStyle::Round {
            quadrant_segments: q,
        }
    } else {
        BufferStyle::Other
    }
}

fn buffer_integer_prefix(value: &str) -> i32 {
    let bytes = value
        .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '\u{b}')
        .as_bytes();
    let (negative, digits) = match bytes.first() {
        Some(b'-') => (true, &bytes[1..]),
        Some(b'+') => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    // Saturates at the 64-bit bounds, then wraps to 32 bits, as the reference
    // parses a style's integer.
    digits
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .fold(0i64, |value, byte| {
            let digit = i64::from(byte - b'0');
            if negative {
                value.saturating_mul(10).saturating_sub(digit)
            } else {
                value.saturating_mul(10).saturating_add(digit)
            }
        }) as i32
}
