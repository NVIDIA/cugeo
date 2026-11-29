// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The authoritative operation meanings. Physical capability is deliberately absent.
use serde::{Deserialize, Serialize};

/// Canonical `core:date_trunc` unit literals. Frontends resolve their own
/// spellings (PostgreSQL's 'MONTH', 'mons', 'qtr', ...) to these names.
pub const DATE_TRUNC_UNITS: [&str; 13] = [
    "microseconds",
    "milliseconds",
    "second",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "quarter",
    "year",
    "decade",
    "century",
    "millennium",
];

/// Canonical `core:extract` / `core:date_part` field literals. Frontends
/// resolve their own spellings (PostgreSQL's 'HOURS', 'dow', ...) to these.
pub const EXTRACT_FIELDS: [&str; 19] = [
    "microsecond",
    "millisecond",
    "second",
    "minute",
    "hour",
    "day",
    "dow",
    "isodow",
    "doy",
    "week",
    "month",
    "quarter",
    "year",
    "isoyear",
    "decade",
    "century",
    "millennium",
    "epoch",
    "julian",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Operation {
    Intersects,
    Contains,
    Within,
    Covers,
    CoveredBy,
    DWithin,
    Distance,
    ToGeography,
    X,
    Y,
    MakeLine,
    Length,
    Intersection,
    Area,
    ConvexHull,
    And,
    Or,
    Not,
    Equal,
    LessThan,
    IsNull,
    ToInt64,
    ToFloat64,
    Add,
    Subtract,
    Divide,
    NullIf,
    CaseWhen,
    GeomFromWkb,
    SubtractTimestamp,
    DateTrunc,
    LessEqual,
    InList,
    MakePoint,
    MakeEnvelope,
    SetSrid,
    Transform,
    CollectionExtract,
    UnaryUnion,
    GeomFromText,
    Modulo,
    ToNumeric,
    Multiply,
    ToDecimal,
    IsEmpty,
    NotDistinct,
    Centroid,
    Envelope,
    Boundary,
    Buffer,
    NPoints,
    GeometryType,
    StGeometryType,
    XMin,
    YMin,
    XMax,
    YMax,
    Touches,
    Equals,
    Floor,
    Extract,
    DatePart,
    ToTimestamp,
    AddDays,
    SubtractDays,
    SubtractDate,
    Difference,
    Union,
    SymDifference,
    AsText,
    AsEwkt,
    Srid,
    AsBinary,
    AsEwkb,
    Greatest,
    Least,
    ToText,
    MakeValid,
    Perimeter,
    Coalesce,
    TextConcat,
    Replace,
    DistanceSphere,
}
impl Operation {
    pub const ALL: [Self; 83] = [
        Self::Intersects,
        Self::And,
        Self::Or,
        Self::Not,
        Self::Equal,
        Self::IsNull,
        Self::ToInt64,
        Self::Contains,
        Self::Within,
        Self::Covers,
        Self::CoveredBy,
        Self::DWithin,
        Self::Distance,
        Self::ToGeography,
        Self::X,
        Self::Y,
        Self::MakeLine,
        Self::Length,
        Self::Intersection,
        Self::Area,
        Self::ConvexHull,
        Self::LessThan,
        Self::ToFloat64,
        Self::Add,
        Self::Subtract,
        Self::Divide,
        Self::NullIf,
        Self::CaseWhen,
        Self::GeomFromWkb,
        Self::SubtractTimestamp,
        Self::DateTrunc,
        Self::LessEqual,
        Self::InList,
        Self::MakePoint,
        Self::MakeEnvelope,
        Self::SetSrid,
        Self::Transform,
        Self::CollectionExtract,
        Self::UnaryUnion,
        Self::GeomFromText,
        Self::Modulo,
        Self::ToNumeric,
        Self::Multiply,
        Self::ToDecimal,
        Self::IsEmpty,
        Self::NotDistinct,
        Self::Centroid,
        Self::Envelope,
        Self::Boundary,
        Self::Buffer,
        Self::NPoints,
        Self::GeometryType,
        Self::StGeometryType,
        Self::XMin,
        Self::YMin,
        Self::XMax,
        Self::YMax,
        Self::Touches,
        Self::Equals,
        Self::Floor,
        Self::Extract,
        Self::DatePart,
        Self::ToTimestamp,
        Self::AddDays,
        Self::SubtractDays,
        Self::SubtractDate,
        Self::Difference,
        Self::Union,
        Self::SymDifference,
        Self::AsText,
        Self::AsEwkt,
        Self::Srid,
        Self::AsBinary,
        Self::AsEwkb,
        Self::Greatest,
        Self::Least,
        Self::ToText,
        Self::MakeValid,
        Self::Perimeter,
        Self::Coalesce,
        Self::TextConcat,
        Self::Replace,
        Self::DistanceSphere,
    ];
    pub fn is_spatial(self) -> bool {
        matches!(
            self,
            Self::UnaryUnion
                | Self::CollectionExtract
                | Self::Transform
                | Self::ToGeography
                | Self::Intersects
                | Self::Contains
                | Self::Within
                | Self::Covers
                | Self::CoveredBy
                | Self::DWithin
                | Self::Distance
                | Self::X
                | Self::Y
                | Self::MakeLine
                | Self::Length
                | Self::Perimeter
                | Self::Intersection
                | Self::Area
                | Self::ConvexHull
                | Self::IsEmpty
                | Self::Centroid
                | Self::Envelope
                | Self::Boundary
                | Self::Buffer
                | Self::NPoints
                | Self::GeometryType
                | Self::StGeometryType
                | Self::AsText
                | Self::AsEwkt
                | Self::XMin
                | Self::YMin
                | Self::XMax
                | Self::YMax
                | Self::Touches
                | Self::Equals
                | Self::Difference
                | Self::Union
                | Self::SymDifference
                | Self::Srid
                | Self::AsBinary
                | Self::AsEwkb
                | Self::MakeValid
                | Self::DistanceSphere
        )
    }
    pub fn id(self) -> &'static str {
        match self {
            Self::Intersects => "spatial:intersects",
            Self::Contains => "spatial:contains",
            Self::Within => "spatial:within",
            Self::Covers => "spatial:covers",
            Self::CoveredBy => "spatial:covered_by",
            Self::DWithin => "spatial:dwithin",
            Self::Distance => "spatial:distance",
            Self::ToGeography => "spatial:to_geography",
            Self::X => "spatial:x",
            Self::Y => "spatial:y",
            Self::MakeLine => "spatial:make_line",
            Self::Length => "spatial:length",
            Self::Perimeter => "spatial:perimeter",
            Self::Intersection => "spatial:intersection",
            Self::Area => "spatial:area",
            Self::ConvexHull => "spatial:convex_hull",
            Self::And => "core:and",
            Self::Or => "core:or",
            Self::Not => "core:not",
            Self::Equal => "core:equal",
            Self::LessThan => "core:less_than",
            Self::IsNull => "core:is_null",
            Self::ToInt64 => "core:to_int64",
            Self::ToFloat64 => "core:to_float64",
            Self::Add => "core:add",
            Self::Subtract => "core:subtract",
            Self::Divide => "core:divide",
            Self::NullIf => "core:null_if",
            Self::CaseWhen => "core:case_when",
            Self::GeomFromWkb => "spatial:geom_from_wkb",
            Self::SubtractTimestamp => "core:subtract_timestamp",
            Self::DateTrunc => "core:date_trunc",
            Self::LessEqual => "core:less_equal",
            Self::InList => "core:in_list",
            Self::MakePoint => "spatial:make_point",
            Self::MakeEnvelope => "spatial:make_envelope",
            Self::SetSrid => "spatial:set_srid",
            Self::Transform => "spatial:transform",
            Self::CollectionExtract => "spatial:collection_extract",
            Self::UnaryUnion => "spatial:unary_union",
            Self::GeomFromText => "spatial:geom_from_text",
            Self::Modulo => "core:modulo",
            Self::ToNumeric => "core:to_numeric",
            Self::Multiply => "core:multiply",
            Self::ToDecimal => "core:to_decimal",
            Self::IsEmpty => "spatial:is_empty",
            Self::NotDistinct => "core:not_distinct",
            Self::Centroid => "spatial:centroid",
            Self::Envelope => "spatial:envelope",
            Self::Boundary => "spatial:boundary",
            Self::Buffer => "spatial:buffer",
            Self::NPoints => "spatial:npoints",
            Self::GeometryType => "spatial:geometry_type",
            Self::StGeometryType => "spatial:st_geometry_type",
            Self::XMin => "spatial:xmin",
            Self::YMin => "spatial:ymin",
            Self::XMax => "spatial:xmax",
            Self::YMax => "spatial:ymax",
            Self::Touches => "spatial:touches",
            Self::Equals => "spatial:equals",
            Self::Floor => "core:floor",
            Self::Extract => "core:extract",
            Self::DatePart => "core:date_part",
            Self::ToTimestamp => "core:to_timestamp",
            Self::AddDays => "core:add_days",
            Self::SubtractDays => "core:subtract_days",
            Self::SubtractDate => "core:subtract_date",
            Self::Difference => "spatial:difference",
            Self::Union => "spatial:union",
            Self::SymDifference => "spatial:sym_difference",
            Self::AsText => "spatial:as_text",
            Self::AsEwkt => "spatial:as_ewkt",
            Self::Srid => "spatial:srid",
            Self::AsBinary => "spatial:as_binary",
            Self::AsEwkb => "spatial:as_ewkb",
            Self::Greatest => "core:greatest",
            Self::Least => "core:least",
            Self::ToText => "core:to_text",
            Self::MakeValid => "spatial:make_valid",
            Self::Coalesce => "core:coalesce",
            Self::TextConcat => "core:text_concat",
            Self::Replace => "core:replace",
            Self::DistanceSphere => "spatial:distance_sphere",
        }
    }
    pub fn resolve(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.id() == id)
    }
    /// The minimum operand count; `accepts_arity` checks declared counts.
    pub fn arity(self) -> usize {
        match self {
            Self::Not
            | Self::IsNull
            | Self::ToInt64
            | Self::ToText
            | Self::ToFloat64
            | Self::ToGeography
            | Self::ToNumeric
            | Self::ToDecimal
            | Self::ToTimestamp
            | Self::GeomFromWkb
            | Self::GeomFromText
            | Self::X
            | Self::Y
            | Self::Length
            | Self::Perimeter
            | Self::Area
            | Self::ConvexHull
            | Self::IsEmpty
            | Self::Centroid
            | Self::UnaryUnion
            | Self::Envelope
            | Self::Boundary
            | Self::NPoints
            | Self::GeometryType
            | Self::StGeometryType
            | Self::AsText
            | Self::AsEwkt
            | Self::XMin
            | Self::YMin
            | Self::XMax
            | Self::YMax
            | Self::Srid
            | Self::AsBinary
            | Self::AsEwkb
            | Self::Floor
            | Self::MakeValid => 1,
            Self::DWithin | Self::CaseWhen | Self::Replace => 3,
            Self::MakeEnvelope => 4,
            _ => 2,
        }
    }
    /// Whether the operand count matches a catalog overload.
    pub fn accepts_arity(self, count: usize) -> bool {
        if self == Self::DWithin {
            matches!(count, 3 | 4)
        } else if matches!(self, Self::Buffer | Self::Distance | Self::DistanceSphere) {
            matches!(count, 2 | 3)
        } else if matches!(
            self,
            Self::GeomFromWkb
                | Self::AsText
                | Self::AsEwkt
                | Self::AsBinary
                | Self::AsEwkb
                | Self::MakeValid
        ) {
            matches!(count, 1 | 2)
        } else if self.variadic() {
            count >= self.arity()
        } else {
            count == self.arity()
        }
    }
    /// Whether the operation takes `arity()` or more operands.
    pub fn variadic(self) -> bool {
        matches!(
            self,
            Self::InList | Self::Greatest | Self::Least | Self::Coalesce
        )
    }
    /// Whether the operation's result is unchanged by exchanging its two
    /// geometry operands (catalog algebra), so Normalize may order them.
    pub fn symmetric_geometry_operands(self) -> bool {
        matches!(
            self,
            Self::Intersects | Self::DWithin | Self::Distance | Self::Touches
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct OperationContract {
    pub operation: Operation,
    pub id: &'static str,
    pub signatures: Vec<&'static str>,
    pub result_inference: &'static str,
    pub nulls: &'static str,
    pub empties: &'static str,
    pub dimensions: &'static str,
    pub boundary: &'static str,
    pub precision: &'static str,
    pub errors: &'static str,
    pub operand_evaluation: &'static str,
    pub effects: &'static str,
    pub algebra: Vec<&'static str>,
}

/// The value types a searched CASE (`searched_value`) selects between, Float64
/// (`searched_float64`) and Geometry (`searched_geometry`) excepted: both arms
/// and the result share one type.
pub fn case_value_type(data: &crate::DataType) -> bool {
    use crate::DataType;
    matches!(
        data,
        DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Decimal { .. }
            | DataType::Numeric
            | DataType::Text {
                comparison: crate::TextComparison::Binary,
                ..
            }
            | DataType::Date
            | DataType::Timestamp { .. }
            | DataType::Duration { .. }
    )
}

/// The value types an Aggregate key (GROUP BY, SELECT DISTINCT) groups by:
/// NULLs group together, equal exact numerics group at any display scale,
/// and float8 groups under PostgreSQL float8 equality (NaN = NaN, -0 = +0).
/// Other SQL-comparable types (interval, geometry, bytea) are valid keys in
/// SQL that this contract does not define yet.
pub fn grouping_key_type(data: &crate::DataType) -> bool {
    use crate::DataType;
    matches!(
        data,
        DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Numeric
            | DataType::Text { .. }
            | DataType::Date
            | DataType::Timestamp { .. }
    )
}

pub fn operations() -> Vec<OperationContract> {
    use Operation::*;
    Operation::ALL.into_iter().map(|operation| {
        let mut c = OperationContract { operation, id: operation.id(),
            signatures: vec![], result_inference: "Boolean; nullable if any operand nullable",
            nulls: "strict: NULL operand yields NULL", empties: "not applicable",
            dimensions: "not applicable", boundary: "not applicable", precision: "not applicable",
            errors: "operand errors remain observable; no implicit coercions",
            operand_evaluation: "no evaluation order or short-circuit guarantee", effects: "pure operation body; operand occurrences remain distinct", algebra: vec![] };
        match operation {
            Intersects | Contains | Within | Covers | CoveredBy | DWithin => {
                c.signatures = vec!["Geometry × Geometry -> nullable Boolean"];
                c.result_inference = "Boolean; nullable if either operand nullable or pairing permits missing rows";
                c.empties = "a typed empty operand yields false after strict NULL propagation and operation-body CRS compatibility checks";
                c.dimensions = "XY topology; stored Z/M retained in types and ignored by this predicate";
                c.boundary = "shell and hole boundaries intersect; hole interiors do not";
                c.precision = "PostGIS 3.6.4 94d984b / GEOS 3.14.1; original binary64 XY and rounded PostGIS edge arithmetic; no exact-real substitution";
                c.errors = "operation-body compatibility and evaluation errors under the pinned profile; do not promote to whole-input topology validation; invalid geometry has no valid-input result guarantee; operand decode errors are raised only for rows that survive source statistics pruning (see geom_from_wkb)";
                c.boundary = match operation {
                    Intersects => "shell and hole boundaries intersect; hole interiors do not",
                    Contains => "A contains B when no B point lies outside A and their interiors intersect; boundary-only membership is false",
                    Within => "A is within B when no A point lies outside B and their interiors intersect; boundary-only membership is false",
                    Covers => "A covers B when no point of B lies outside A, including boundary membership",
                    CoveredBy => "A is covered by B when no point of A lies outside B, including boundary membership",
                    DWithin => "minimum planar XY distance <= threshold in coordinate units; no CRS transform or degrees-to-meters conversion",
                    _ => unreachable!(),
                };
                if matches!(operation, Intersects | DWithin) {
                    c.algebra = vec!["symmetric geometry result for admitted interpretations; retain original argument evaluation occurrences and row identities"];
                }
                if operation == Covers {
                    c.empties = "a typed empty operand yields false after strict NULL propagation, before CRS compatibility checks";
                    c.errors = "operation-specific ProfileEvaluation includes the CRS check only when both geometries are nonempty; do not promote it to a non-NULL-only or whole-input check; other compatibility/evaluation errors retain the pinned profile and invalid geometry has no valid-input result guarantee; operand decode errors are raised only for rows that survive source statistics pruning (see geom_from_wkb)";
                }
                if operation == DWithin {
                    c.signatures = vec!["Geometry × Geometry × Float64 -> nullable Boolean", "Geography × Geography × Float64 -> nullable Boolean", "Geography × Geography × Float64 × Boolean -> nullable Boolean"];
                    c.result_inference = "Boolean; nullable if any operand nullable or pairing permits missing rows";
                    c.nulls = "strict across every operand, including radius and mode; any NULL skips operation-body distance and CRS checks";
                    c.empties = "typed empty yields false after strict NULL and operation-specific radius and CRS checks under the pinned profile";
                    c.dimensions = "Geometry: planar XY distance and radius in coordinate units; Geography: horizontal distance and radius in meters, default/true uses the spheroid of the stored geographic SRID, false its mean-radius sphere; execution profile is WGS84 only; stored Z/M ignored";
                    c.boundary = "Geometry: minimum planar XY distance <= radius; Geography: mathematical WGS84 minimum distance <= the binary64 radius";
                    c.precision = "Geometry: true when the threshold is at least the binary64 ST_Distance value; radius 0 is the exact intersection test; agrees with PostGIS 3.6.4 94d984b wherever the threshold lies more than 2^-45 S + 2^-510 from PostGIS's distance, S the pair's largest finite coordinate magnitude; differences are listed in backends/cuda/contracts/distance-pairs.md; Geography: mathematical comparison without a radius epsilon; unresolved evaluations return a typed numerical error";
                    c.errors = "Geometry: negative present threshold raises operation-body error, including empty operands; NULL operands suppress operation body; CRS compatibility is checked for the two geometries; NaN/+Infinity retain pinned PostGIS behavior; no nonnegative or finite precondition promoted to whole-input validation; operand decode errors are raised only for rows that survive source statistics pruning (see geom_from_wkb); Geography: after strict NULL, mixed stored SRIDs raise XX000 before radius and EMPTY handling; same-SRID negative or NaN radius yields false, EMPTY yields false; no CRS transformation";
                }
            }
            DistanceSphere => {
                c.signatures = vec![
                    "Geometry × Geometry -> nullable Float64",
                    "Geometry × Geometry × Float64 -> Float64",
                ];
                c.result_inference = "two operands: always nullable Float64 because a typed empty operand yields NULL; three operands: Float64, nullable if any operand nullable";
                c.nulls = "strict across every operand: a NULL operand or radius yields NULL without operation-body CRS checks";
                c.empties = "two operands: a typed empty operand yields NULL; three operands: a typed empty operand yields -1 after strict NULL propagation and the CRS check, whatever the radius";
                c.dimensions = "great-circle distance between two Points read as X longitude and Y latitude in degrees, on a sphere: of the given radius, in its units, for three operands, out-of-range ordinates wrapped and reflected in radians as PostGIS does; of WGS 84's mean radius (2a + b) / 3 in metres for two operands, PostGIS's geography distance on SRID 4326 (SRID 0 read as 4326) after its geography cast reduces out-of-range ordinates in degrees; Z/M ignored";
                c.boundary = "zero for Points whose normalized radian ordinates differ by at most 1e-12";
                c.precision = "the radius times the central angle PostGIS 3.6.4's ST_DistanceSphere(a, b, 1.0) returns, within 2^-50 radians of the angle PostGIS computes; PostGIS's two-operand form rounds its result to 1e-8 metres and this result is not rounded; a negative, NaN or infinite radius scales the angle as binary64 multiplication does; a NaN ordinate gives NaN, where PostGIS's two-operand form returns 0";
                c.errors = "three operands: mixed present SRIDs raise PostGIS's mixed-SRID error, including when either geometry is empty, unless the radius is NULL; two operands: PostGIS raises for SRIDs that are not geographic, and execution admits each operand of SRID 4326 or 0, which the geography cast reads as 4326; non-Point operands are outside the admitted overload";
            }
            Distance => {
                c.signatures = vec!["Geometry × Geometry -> nullable Float64", "Geography × Geography -> nullable Float64", "Geography × Geography × Boolean -> nullable Float64"];
                c.result_inference = "always nullable Float64 because a typed empty operand yields NULL";
                c.nulls = "strict: NULL operand yields NULL without operation-body distance or CRS checks";
                c.empties = "a typed empty operand yields NULL after strict NULL propagation and operation-body CRS compatibility checks";
                c.dimensions = "Geometry: minimum planar XY distance in coordinate units; Geography: horizontal geodesic distance in meters, default/true uses the spheroid of the stored geographic SRID, false its mean-radius sphere; execution profile is WGS84 only; stored Z/M retained and ignored";
                c.boundary = "minimum distance includes geometry boundaries and is zero for intersecting geometries";
                c.precision = "Geometry: binary64 planar distance in coordinate units within 2^-45 S + 2^-510 of PostGIS 3.6.4 94d984b, S the pair's largest finite coordinate magnitude; zero exactly when the exact distance is zero; no CRS transform or degrees-to-meters conversion; differences from PostGIS (zeros for disjoint input, positive values on an edge, hole choice, one-vertex lines, exact boxes, non-finite input) are listed in backends/cuda/contracts/distance-pairs.md; Geography: 1e-6 meter absolute acceptance for Point and sphere distances; ellipsoidal shape distances use a 32e-6 meter enclosing interval under backends/cuda/contracts/distance-pairs.md";
                c.algebra = vec!["symmetric geometry result for admitted interpretations; distinct from the Boolean DWithin threshold operation"];
                c.errors = "strict across every operand including mode; mixed present SRIDs raise XX000 even for EMPTY, comparing stored labels; Geometry: invalid geometry and other operation-body evaluation errors retain the pinned profile; Geography: after NULL and mixed-SRID guards, equal non-WGS84 SRIDs, nonfinite XY and nonunique antipodal edges require MissingCapability; no CRS transformation";
            }
            ToGeography => {
                c.signatures = vec!["Geometry -> Geography"];
                c.result_inference = "preserve family, stored axes, Z/M, EMPTY and nullability; absent or zero SRID becomes 4326, explicit geographic SRID is preserved";
                c.nulls = "strict: NULL skips construction and SRID checks";
                c.empties = "preserve typed EMPTY";
                c.dimensions = "longitude X, latitude Y in degrees; normalize finite longitude to [-180,180] and fold latitude to [-90,90] independently; preserve Z/M and signed-zero behavior from the frozen geography corpus";
                c.precision = "binary64 construction specified by backends/cuda/contracts/point-geography.md; no host coordinate evaluation during binding or Normalize";
                c.errors = "projected SRID raises operation-body SQLSTATE 22023; preserve explicit geographic SRID without reprojection; demanded nonempty nonfinite XY requires MissingCapability";
            }
            X | Y => {
                c.signatures = vec!["Geometry -> nullable Float64"];
                c.result_inference = "always nullable Float64 because an empty Point yields NULL";
                c.nulls = "strict: NULL operand yields NULL";
                c.empties = "an empty Point yields NULL";
                c.dimensions = if operation == X {
                    "return the stored X ordinate; retain and ignore Z/M"
                } else {
                    "return the stored Y ordinate; retain and ignore Z/M"
                };
                c.precision = "return the original binary64 ordinate without rounding, transformation or unit conversion";
                c.errors = "a present non-Point geometry, an EMPTY one included, raises an operation-body type error; a statically non-Point family is no binding error; SRID identity is not inspected and cannot cause an error";
            }
            MakeLine => {
                c.signatures = vec!["Geometry × Geometry -> LineString Geometry"];
                c.result_inference = "LineString Geometry with the compatible input interpretation; nullable if either operand nullable";
                c.nulls = "strict: NULL operand yields NULL without family, axes, or SRID checks";
                c.empties = "Point EMPTY with a Point, and two Point EMPTY operands, produce a valid zero-length LineString";
                c.dimensions = "the admitted overload is planar XY and produces planar XY LineString; Point and LineString operands join their vertices in argument order, as PostGIS";
                c.precision = "preserve the input binary64 XY coordinates exactly and in argument order";
                c.errors = "a present value outside Point and LineString, or mixed SRIDs, raises in the operation body; a statically excluded family is no binding error; no CRS transform";
            }
            Length => {
                c.signatures = vec!["Geometry -> Float64"];
                c.result_inference = "Float64; preserve operand nullability";
                c.nulls = "strict: NULL operand yields NULL";
                c.empties = "an empty geometry, and an EMPTY member, has length zero";
                c.dimensions = "planar XY length in coordinate units; no geodesic interpretation or unit conversion; Point, MultiPoint, Polygon and MultiPolygon measure zero; a GeometryCollection sums its members' lengths";
                c.precision = "binary64 planar length within 1e-13 max(1, L) of the exact length L, and within 1e-13 max(1, r) + (n - 1) 2^-53 r of PostGIS 3.6.4's ST_Length r for a row of n segments with (n - 1) 2^-53 <= 5e-11 (longer rows are graded against L only); a zero length is +0 and a sum whose segment lengths and partial sums are all binary64 values is exact; a finite segment whose squared length overflows keeps its finite length where PostGIS returns Infinity, and the result is Infinity only above DBL_MAX; listed in backends/cuda/contracts/geometry-functions.md";
                c.errors = "no operation-body error; non-XY axes are outside the admitted overload";
            }
            Perimeter => {
                c.signatures = vec!["Geometry -> Float64"];
                c.result_inference = "Float64; preserve operand nullability";
                c.nulls = "strict: NULL operand yields NULL";
                c.empties = "an empty geometry or member contributes zero";
                c.dimensions = "planar XY Polygon/MultiPolygon perimeter in source coordinate units: every shell, hole and part; Point and line families measure zero";
                c.precision = "binary64 planar perimeter within 1e-13 max(1, L) of the exact perimeter L, and within 1e-13 max(1, r) + (n - 1) 2^-53 r of PostGIS 3.6.4's ST_Perimeter r for a row of n segments with (n - 1) 2^-53 <= 5e-11 (longer rows are graded against L only); a zero perimeter is +0 and a sum whose segment lengths and partial sums are all binary64 values is exact; a finite segment whose squared length overflows keeps its finite length where PostGIS returns Infinity, and the result is Infinity only above DBL_MAX; listed in backends/cuda/contracts/geometry-functions.md";
                c.errors = "no operation-body topology error; non-XY axes are outside the admitted overload";
            }
            Intersection => {
                c.signatures = vec!["Geometry × Geometry -> Geometry"];
                c.result_inference = "planar XY Geometry that may be empty; nullable if either operand nullable";
                c.nulls = "strict: a NULL operand yields NULL without topology or CRS evaluation";
                c.empties = "a typed empty operand or disjoint present operands yield a typed empty Geometry after compatibility checks";
                c.dimensions = "planar XY overlay; no geography or Z/M interpolation contract";
                c.boundary = "PostGIS/GEOS set-theoretic intersection, which may lower dimension or produce a collection";
                c.precision = "PostGIS 3.6.4 94d984b / GEOS 3.14.1 binary64 overlay with no grid-size argument; rings in GEOS's order; computed crossing vertices are binary64 values computed in double-double, or from exact sums where double-double cannot meet its bound, within 4 eps x S of GEOS's (S the largest operand coordinate magnitude); input vertices exact";
                c.errors = "mixed present SRIDs, unsupported interpretation, topology failures, and invalid input behavior retain the pinned profile";
                c.algebra = vec!["topological set equality under swapped valid operands does not authorize reordering serialized geometry, coordinates, operand occurrences, errors, or row identity"];
            }
            IsEmpty => {
                c.signatures = vec!["Geometry -> Boolean"];
                c.result_inference = "Boolean; preserve operand nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "TRUE exactly for a typed empty geometry (no coordinates); FALSE for every present nonempty geometry, including collections";
                c.dimensions = "independent of axes and stored Z/M";
                c.precision = "exact; no coordinate is read";
                c.errors = "no operation-body error; SRID and interpretation properties are not inspected; operand decode errors are raised only for rows that survive source statistics pruning (see geom_from_wkb)";
            }
            Area => {
                c.signatures = vec!["planar Geometry -> Float64"];
                c.result_inference = "Float64; preserve operand nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry and present non-areal components contribute zero area";
                c.dimensions = "requires XY axes; planar area of polygonal components in squared coordinate units with no Z/M admission";
                c.boundary = "polygon shells contribute positively and holes negatively under the pinned PostGIS profile";
                c.precision = "PostGIS 3.6.4 binary64 planar area; no geography, transform, grid, or exact-real substitution";
                c.errors = "unsupported interpretation and invalid geometry behavior retain the pinned profile";
            }
            ConvexHull => {
                c.signatures = vec!["planar Geometry -> Geometry"];
                c.result_inference = "planar XY Geometry that may be empty or lower-dimensional; preserve operand nullability and interpretation";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry is returned unchanged, keeping its family and empty members, under the pinned PostGIS profile; empty members of a collection contribute nothing";
                c.dimensions = "requires XY axes; a nonempty hull is a Point, LineString, or Polygon";
                c.boundary = "the smallest convex geometry containing every point of the input geometry";
                c.precision = "exact convex hull of the stored binary64 vertices (exact orientation); equal to PostGIS 3.6.4 94d984b / GEOS 3.14.1 wherever its answer is the convex hull; where GEOS collapses or misorders a hull under binary64 overflow or underflow, keeps reflex vertices, or reads past its input, the exact hull; no grid-size substitution";
                c.errors = "unsupported interpretation, topology failures, and invalid input behavior retain the pinned profile";
            }
            Centroid => {
                c.signatures = vec!["planar Geometry -> Point Geometry"];
                c.result_inference = "planar XY Point Geometry with the operand's interpretation; preserve operand nullability; may be empty";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry yields POINT EMPTY; empty members of a collection contribute nothing";
                c.dimensions = "requires XY axes; area-weighted when the area (shells add, holes subtract their absolute area) is nonzero, else length-weighted over every segment (a zero-length segment weighs 0), else the mean of each part's or ring's first point";
                c.precision = "binary64; within the CENTROID tolerance of the exact centroid (backends/cuda/contracts/geometry-functions.md, CENTROID)";
                c.errors = "no operation-body error for admitted families";
            }
            Envelope => {
                c.signatures = vec!["planar Geometry -> Geometry"];
                c.result_inference = "the operand's bounding box as a Polygon (xmin ymin, xmin ymax, xmax ymax, xmax ymin, xmin ymin), a LineString (xmin ymin, xmax ymax) when one extent is zero, or a Point when both are; preserve operand nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry yields itself (an empty geometry of the operand's family)";
                c.dimensions = "requires XY axes; the box of the XY ordinates";
                c.precision = "exact binary64 minima and maxima of the stored ordinates";
            }
            Boundary => {
                c.signatures = vec!["planar Geometry -> Geometry"];
                c.result_inference = "boundary Geometry preserving operand nullability, CRS and stored axes; may be empty";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "Point gives POINT EMPTY; Polygon without rings gives MULTILINESTRING EMPTY; MultiPolygon without surviving rings gives GEOMETRYCOLLECTION EMPTY";
                c.dimensions = "planar boundary in the operand's stored dimensions";
                c.boundary = "one surviving polygonal ring gives LineString, multiple give MultiLineString in source part/ring order, omitting empty members";
                c.precision = "exact copied coordinates, including closure and repeated vertices";
                c.errors = "reference-valid families beyond an executor's profile are classified capability refusals when demanded. Input dimension checks apply before evaluation.";
            }
            Buffer => {
                c.signatures = vec![
                    "planar Geometry × Float64 -> Polygon Geometry",
                    "planar Geometry × Float64 × Int32 literal [1,65536] -> Polygon Geometry",
                    "planar Geometry × Float64 × Text literal invalid -> Polygon Geometry",
                ];
                c.result_inference = "planar XY Polygon or MultiPolygon that may be empty (Polygon for a Point-only operand); nullable if either operand nullable";
                c.nulls = "strict: a NULL operand yields NULL; literal NULL style or distance folds after constant argument folding";
                c.empties = "an empty operand, a distance <= 0 for a Point or line, or a polygon eroded away yields POLYGON EMPTY";
                c.dimensions = "requires XY axes; every family is buffered with round caps and joins on both sides; default quad_segs=8, or the admitted Int32 literal resolution";
                c.precision = "offset curves of each part (round caps and joins; a closed LineString's inner side only when the distance does not erode it; inverted ring curves dropped) noded and unioned in floating precision; against the reference GEOS 3.14.1 vertex counts, ring directions and polygon structure are exact and every vertex lies within 2^-46 max(S, |d|) of the other's rings (S the row's largest finite |ordinate|), not bit for bit; at a right-side reversal (a spike or crack) the engine's arc passes around the tip on either side, where GEOS leaves the region near the tip out, so its answer depends on ring direction; a ring whose signed area overflows binary64 is oriented by the exact turn at its highest vertex, where GEOS reads it as clockwise and can answer a wrong POLYGON EMPTY; rings may start at another vertex and parts come in another order; a row GEOS cannot node in floating point but the engine can is buffered in floating point, not by GEOS's snap-rounding retry; a row the engine cannot node in floating point is snap-rounded on its own grid (pixels of 2^-46 times the least power of two above its largest |ordinate|), equal to GEOS's snap-rounded answer up to the coarser of the two grids";
                c.errors = "the closed invalid Text style raises XX000 only on demanded non-NULL, nonempty rows, before a nonfinite-distance error; a NaN or infinite distance raises the operation-body error (PostGIS's XX000 \"distance must be a finite value\") on each evaluated row that is neither NULL nor empty, after strict NULL and the empty result; a row whose offset curves hold a non-finite ordinate or one of at least 2^1023 (no grid holds it) is refused at run time as not executable; both only on the rows the query evaluates";
            }
            NPoints => {
                c.signatures = vec!["Geometry -> Int32"];
                c.result_inference = "Int32; preserve operand nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry has zero points; empty members of a collection count zero";
                c.dimensions = "independent of axes and stored Z/M";
                c.precision = "exact count of stored vertices, ring closing vertices included";
            }
            GeometryType | StGeometryType => {
                c.signatures = vec!["Geometry -> Text"];
                c.result_inference = "Text(UTF-8, binary); preserve operand nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry reports its declared family";
                c.dimensions = if operation == GeometryType {
                    "the upper-case family name (POINT, LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON), suffixed M for an XYM geometry"
                } else {
                    "ST_ and the family name in PostGIS case (ST_Point, ST_LineString, ST_Polygon, ST_MultiPoint, ST_MultiLineString, ST_MultiPolygon), whatever the axes"
                };
                c.precision = "exact; no coordinate is read";
            }
            AsText | AsEwkt => {
                c.signatures = vec!["Geometry -> Text", "Geometry × Int32 -> Text"];
                c.result_inference = "Text(UTF-8, binary); nullable if either operand nullable";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry is its family name, qualifier and EMPTY (POINT EMPTY, MULTIPOINT Z EMPTY); an empty member of a Multi geometry is EMPTY in its place";
                c.dimensions = if operation == AsText {
                    "ISO WKT of every stored ordinate: Z, M or ZM after the family name of a geometry with Z or M"
                } else {
                    "extended WKT of every stored ordinate: SRID=<srid>; first when the SRID is nonzero, and M after the family name of an XYM geometry, nothing for Z or ZM"
                };
                c.precision = "PostGIS 3.6.4 lwprint_double: each ordinate's shortest round-trip decimal digits rounded half to even to maxdecimaldigits places (default 15; a negative count is 0), in fixed notation for 1e-8 < |v| < 1e15 and otherwise d.ddde[+-]x; no trailing zeros, no sign on a zero result, NaN, Infinity and -Infinity spelled out";
                c.errors = "none: every present geometry has a text";
            }
            XMin | YMin | XMax | YMax => {
                c.signatures = vec!["Geometry -> nullable Float64"];
                c.result_inference = "always nullable Float64 because an empty Geometry has no box";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry yields NULL";
                c.dimensions = "the minimum or maximum stored X or Y ordinate";
                c.precision = "exact binary64 ordinate, as the geometry's box3d cast";
            }
            Srid => {
                c.signatures = vec!["Geometry -> Int32"];
                c.result_inference = "Int32; preserve operand nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty Geometry yields its SRID";
                c.dimensions = "independent of axes and stored Z/M";
                c.precision = "exact: the stored PostGIS SRID (0 for an absent CRS); no coordinate is read";
                c.errors = "a CRS that is neither absent, unknown nor a PostGIS SRID has no stored SRID and is refused";
            }
            AsBinary | AsEwkb => {
                c.signatures = vec!["Geometry -> Binary", "Geometry × Text literal -> Binary"];
                c.result_inference = "Binary; preserve operand nullability";
                c.nulls = "strict: a NULL operand (or a NULL byte-order literal) yields NULL";
                c.empties = if operation == AsBinary {
                    "an empty Point writes NaN ordinates; an empty Multi geometry writes no member; an empty member of a nonempty Multi geometry is written as an empty Point (NaN ordinates), LineString or Polygon"
                } else {
                    "an empty Point writes NaN ordinates; every member of a Multi geometry, empty or not, is written"
                };
                c.dimensions = if operation == AsBinary {
                    "ISO WKB: stored Z/M by the type codes (+1000 Z, +2000 M, +3000 ZM)"
                } else {
                    "PostGIS EWKB: stored Z/M by the 0x80000000 and 0x40000000 type flags; a nonzero SRID sets 0x20000000 on the root and follows its type word"
                };
                c.precision = "exact binary64 ordinates; little-endian (NDR) unless the byte-order literal's first three bytes are xdr or XDR, then big-endian (XDR), as PostGIS's ST_AsBinary does";
            }
            Touches => {
                c.signatures = vec!["Geometry × Geometry -> nullable Boolean"];
                c.result_inference = "Boolean; nullable if either operand nullable or pairing permits missing rows";
                c.empties = "a typed empty operand yields false";
                c.dimensions = "XY topology; stored Z/M ignored";
                c.boundary = "the geometries share a point and their interiors do not intersect (DE-9IM FT*******, F**T*****, or F***T****); two Points never touch";
                c.precision = "PostGIS 3.6.4 94d984b / GEOS 3.14.1 relate on the original binary64 coordinates";
                c.errors = "mixed present SRIDs raise; invalid geometry has no valid-input result guarantee";
                c.algebra = vec!["symmetric geometry result for admitted interpretations; retain original argument evaluation occurrences and row identities"];
            }
            Equals => {
                c.signatures = vec!["Geometry × Geometry -> nullable Boolean"];
                c.result_inference = "Boolean; nullable if either operand nullable or pairing permits missing rows";
                c.empties = "two empty operands, of any families, yield true; one empty operand yields false";
                c.dimensions = "XY topology; stored Z/M ignored";
                c.boundary = "the geometries are the same point set (DE-9IM T*F**FFF*), whatever their vertex order, ring starts, ring orientation, repeated vertices or part order";
                c.precision = "PostGIS 3.6.4 94d984b / GEOS 3.14.1 relate on the original binary64 coordinates";
                c.errors = "mixed SRIDs raise for two present operands, empty ones included; invalid geometry has no valid-input result guarantee";
                c.algebra = vec!["symmetric geometry result for admitted interpretations; retain original argument evaluation occurrences and row identities"];
            }
            Difference | Union | SymDifference => {
                c.signatures = vec!["Geometry × Geometry -> Geometry"];
                c.result_inference = "planar XY Geometry that may be empty; Polygon or MultiPolygon when both operands are; nullable if either operand nullable";
                c.nulls = "strict: a NULL operand yields NULL without topology or CRS evaluation";
                c.empties = match operation {
                    Difference => "an empty operand yields the first operand unchanged",
                    Union => "an empty first operand yields the second unchanged, else an empty second yields the first unchanged",
                    _ => "an empty second operand yields the first unchanged, else an empty first yields the second unchanged",
                };
                c.dimensions = "planar XY overlay of operands with XY axes; no geography or Z/M interpolation contract";
                c.boundary = match operation {
                    Difference => "PostGIS/GEOS set-theoretic difference: the points of the first operand not in the second, regularized",
                    Union => "PostGIS/GEOS set-theoretic union of the two operands; operands with disjoint envelopes are collected unchanged",
                    _ => "PostGIS/GEOS symmetric difference: the points in exactly one operand, regularized; operands with disjoint envelopes are collected unchanged",
                };
                c.precision = "PostGIS 3.6.4 94d984b / GEOS 3.14.1 binary64 overlay with no grid-size argument; rings in GEOS's order; computed crossing vertices are binary64 values computed in double-double, or from exact sums where double-double cannot meet its bound, within 4 eps x S of GEOS's (S the largest operand coordinate magnitude); input vertices exact";
                c.errors = "mixed present SRIDs, topology failures on invalid input and unsupported interpretation retain the pinned profile";
                c.algebra = match operation {
                    Difference => vec!["not symmetric: operand order is the meaning"],
                    _ => vec!["topological set equality under swapped valid operands does not authorize reordering serialized geometry, coordinates, operand occurrences, errors, or row identity"],
                };
            }
            UnaryUnion => {
                c.signatures = vec!["planar Geometry -> Geometry"];
                c.result_inference = "Polygon or MultiPolygon for areal operands; otherwise any family; preserve CRS and strict nullability";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "an empty areal operand is returned as stored, including ringless members";
                c.dimensions = "requires XY axes; stored Z/M union is outside the admitted scope";
                c.boundary = "PostGIS scalar ST_UnaryUnion: dissolve components within each input row independently";
                c.precision = "PostGIS 3.6.4 / GEOS 3.14.1 scalar areal union; computed crossings within 4 eps x S of the reference (S the largest operand coordinate magnitude); copied input vertices exact";
                c.errors = "operation-body topology errors follow demanded rows; execution of non-areal families is a capability gap";
            }
            CollectionExtract => {
                c.signatures = vec!["Geometry × Int32 literal 3 or NULL -> Geometry"];
                c.result_inference = "Polygon for atomic inputs; MultiPolygon for multipart or collection inputs; preserve axes, CRS and strict nullability; may be empty";
                c.nulls = "strict: a NULL operand yields NULL";
                c.empties = "atomic non-polygon inputs yield Polygon EMPTY; multipart and collection inputs without polygon components yield MultiPolygon EMPTY";
                c.dimensions = "preserve stored axes and every copied ordinate";
                c.precision = "exact copied polygon components in record order at every nesting depth; no union or dissolution";
                c.errors = "the one-argument form and selectors other than literal 3 or NULL are unsupported meaning, including invalid selectors outside 1..3 whose PostGIS row errors are not implemented";
            }
            MakeValid => {
                c.signatures = vec![
                    "planar Geometry -> nullable Geometry",
                    "planar Geometry × Text literal invalid -> nullable Geometry",
                ];
                c.result_inference = "planar Geometry of any family, GeometryCollection included, that may be empty; always nullable; the operand's CRS, units and edge interpretation";
                c.nulls = "strict: a NULL operand yields NULL; a row whose repair GEOS cannot compute yields NULL";
                c.empties = "an empty Polygon or MultiPolygon keeps its family";
                c.dimensions = "requires XY axes; a stored Z/M repair has no interpolation contract";
                c.boundary = "PostGIS 3.6.4 ST_MakeValid(geometry): GEOS 3.14.1 MakeValid, the default linework method; a valid row is returned as stored; an invalid row's area, leftover edges and collapsed points form a Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint or GeometryCollection";
                c.precision = "exact coordinates, constructed crossings included; closed-ring starts and sibling component and hole order may differ from GEOS's";
                c.errors = "the Text overload binds a parameter string PostGIS rejects; it raises XX000 on each evaluated non-NULL row; a parameter string PostGIS accepts is outside the admitted overloads";
                c.algebra = vec!["one output row per input occurrence; repair imposes no validity precondition on other operations"];
            }
            Greatest | Least => {
                c.signatures = vec!["T × T × ... -> T: two or more operands of one type T, Int32, Int64, Float64, Decimal(p,s), Numeric, Date, Timestamp(unit) or Duration(unit)"];
                c.result_inference = "the operands' type; nullable only if every operand is nullable";
                c.nulls = "NULL operands are ignored; NULL only when every operand is NULL";
                c.precision = if operation == Greatest {
                    "the largest present operand under the type's PostgreSQL btree order (float8 NaN above every other value, signed zeros equal; exact numeric by value; dates and timestamps in time order, intervals by length); the earliest of equal operands is selected and its value preserved exactly (Float64 bits including signed zero, Decimal scale, Numeric display scale)"
                } else {
                    "the smallest present operand under the type's PostgreSQL btree order (float8 NaN above every other value, signed zeros equal; exact numeric by value; dates and timestamps in time order, intervals by length); the earliest of equal operands is selected and its value preserved exactly (Float64 bits including signed zero, Decimal scale, Numeric display scale)"
                };
                c.operand_evaluation = "evaluate every operand on every row the call is evaluated on";
                c.algebra = vec!["PostgreSQL GREATEST and LEAST (MinMaxExpr); a frontend writes a one-operand call as the operand"];
            }
            TextConcat => {
                c.signatures = vec!["Text × Text -> Text(UTF-8, binary)"];
                c.result_inference = "Text(UTF-8, binary); nullable if any operand nullable";
                c.precision = "PostgreSQL textcat (text || text): the left operand's bytes followed by the right operand's";
            }
            Replace => {
                c.signatures = vec!["Text × Text × Text -> Text(UTF-8, binary)"];
                c.result_inference = "Text(UTF-8, binary); nullable if any operand nullable";
                c.precision = "PostgreSQL replace_text: every non-overlapping occurrence of the second operand in the first, found left to right, is replaced by the third; an empty second operand returns the first unchanged";
            }
            ToText => {
                c.signatures = vec!["Int32 -> Text(UTF-8, binary)", "Int64 -> Text(UTF-8, binary)"];
                c.result_inference = "Text(UTF-8, binary); preserve operand nullability";
                c.precision = "PostgreSQL int4out / int8out: the shortest decimal digits of the value, a leading '-' for a negative value and no sign, padding or leading zeros otherwise (0 is \"0\")";
            }
            Floor => {
                c.signatures = vec!["Float64 -> Float64"];
                c.result_inference = "Float64; preserve operand nullability";
                c.precision = "PostgreSQL dfloor: C floor, exact; NaN and infinities are preserved, -0 stays -0";
            }
            Extract | DatePart => {
                c.signatures = vec![if operation == Extract {
                    "non-null canonical Text field literal × Timestamp(millisecond|microsecond) -> Numeric"
                } else {
                    "non-null canonical Text field literal × Timestamp(millisecond|microsecond) -> Float64"
                }];
                c.result_inference = if operation == Extract {
                    "Numeric (PostgreSQL 14+ EXTRACT); preserve timestamp operand nullability"
                } else {
                    "Float64 (PostgreSQL date_part); preserve timestamp operand nullability"
                };
                c.nulls = "strict: NULL timestamp yields NULL; the field operand is a non-null canonical field literal";
                c.precision = "PostgreSQL timestamp-without-time-zone field extraction in the proleptic Gregorian calendar with astronomical years: microsecond, millisecond, second (with fraction), minute, hour, day, dow (Sunday 0), isodow (Monday 1), doy, week (ISO), month, quarter, year, isoyear, decade, century, millennium, epoch and julian; EXTRACT keeps the exact decimal value at PostgreSQL's display scale (6 for second and epoch, 3 for millisecond, 0 otherwise; julian's is numeric division's: 20, 24 or 28 by the magnitude of the time of day), date_part rounds it to the nearest binary64 (julian: the day number plus the time of day over 86400 in binary64, as PostgreSQL computes it)";
                c.errors = "nonliteral, NULL or unknown fields fail binding; a timestamp past PostgreSQL's timestamp range raises DATETIME_VALUE_OUT_OF_RANGE, PostgreSQL's timestamp out of range (22008)";
            }
            And | Or => { c.signatures = vec!["Boolean × Boolean -> Boolean"];
                c.nulls = "SQL three-valued truth table"; c.errors = "row errors are observable only if neither operand determines the demanded Boolean decision"; c.operand_evaluation = "either operand can absorb the other's row error: FALSE for AND, TRUE for OR; filtering NULL can reject AND, while Boolean-value NULL alone is not decisive"; }
            Not => { c.signatures = vec!["Boolean -> Boolean"]; }
            Equal => { c.signatures = vec!["Boolean × Boolean -> Boolean", "Int32 × Int32 -> Boolean", "Int64 × Int64 -> Boolean", "Float64 × Float64 -> Boolean", "Text(UTF-8, binary) × Text(UTF-8, binary) -> Boolean", "Decimal(p1,s1) × Decimal(p2,s2) -> Boolean", "Numeric or Decimal(p,s) × Numeric or Decimal(p,s), at least one Numeric -> Boolean", "Date × Date -> Boolean", "Timestamp(unit1) × Timestamp(unit2) -> Boolean", "Duration(unit1) × Duration(unit2) -> Boolean"]; c.precision = "PostgreSQL equality: NaN equals NaN; signed zeros compare equal; exact numeric (Decimal and Numeric), timestamp and interval values across scales and units; dates as calendar days"; c.algebra = vec!["symmetric; Normalize writes a constant operand second"]; }
            NotDistinct => {
                c.signatures = vec!["T × T -> non-null Boolean for every core:equal signature T × T"];
                c.result_inference = "non-null Boolean";
                c.nulls = "NULL-safe: TRUE when both operands are NULL, FALSE when exactly one is, else core:equal of the present values";
                c.precision = "PostgreSQL equality of the common operand type, as core:equal";
                c.operand_evaluation = "evaluate both operands; no short-circuit guarantee";
                c.algebra = vec!["a IS NOT DISTINCT FROM b; a IS DISTINCT FROM b is NOT not_distinct(a, b)", "x IS TRUE is not_distinct(x, TRUE) and x IS FALSE is not_distinct(x, FALSE)", "symmetric"];
            }
            LessThan | LessEqual => {

                c.signatures = vec!["Int64 × Int64 -> Boolean", "Float64 × Float64 -> Boolean", "Decimal(p1,s1) × Decimal(p2,s2) -> Boolean", "Numeric or Decimal(p,s) × Numeric or Decimal(p,s), at least one Numeric -> Boolean", "Date × Date -> Boolean", "Timestamp(unit1) × Timestamp(unit2) -> Boolean", "Duration(unit1) × Duration(unit2) -> Boolean"];
                c.precision = "PostgreSQL total orders: exact signed int8; float8 with NaN equal to NaN and above every other value and signed zeros equal; exact numeric value across Decimal scales and Numeric; calendar days; exact timestamp and day-time interval instants across units";
                if operation == LessEqual {
                    c.algebra = vec!["a >= b is less_equal(b, a); the left operand is one occurrence"];
                }
            }
            InList => {
                c.signatures = vec!["T × T × ... -> Boolean for every equality type T"];
                c.nulls = "SQL x IN (a, b, ...): TRUE if x equals any item, else NULL if x or any item is NULL, else FALSE";
                c.precision = "PostgreSQL equality of the common operand type, as core:equal";
                c.operand_evaluation = "evaluate the left operand once and every item; no short-circuit guarantee";
                c.algebra = vec!["x NOT IN (...) is NOT in_list(x, ...)"];
            }
            MakePoint => {
                c.signatures = vec!["Float64 × Float64 -> Point Geometry"];
                c.result_inference = "planar XY Point with absent CRS (SRID 0); nullable if either operand nullable";
                c.nulls = "strict: a NULL operand yields NULL";
                c.precision = "preserve both binary64 ordinates exactly";
                c.algebra = vec!["Normalize folds all-literal operands to the equal GeometryWkt literal"];
            }
            MakeEnvelope => {
                c.signatures = vec!["Float64 × Float64 × Float64 × Float64 -> Polygon Geometry"];
                c.result_inference = "planar XY Polygon with absent CRS (SRID 0); nullable if any operand nullable";
                c.nulls = "strict: a NULL operand yields NULL";
                c.precision = "PostGIS lwpoly_construct_envelope ring (x1 y1, x1 y2, x2 y2, x2 y1, x1 y1) from the binary64 operands without reordering";
                c.algebra = vec!["Normalize folds all-literal operands to the equal GeometryWkt literal"];
            }
            SetSrid => {

                c.signatures = vec!["Geometry × Int32 literal or NULL -> Geometry"];
                c.result_inference = "preserve family, axes, emptiness, units and coordinates; replace CRS with the normalized PostGIS SRID, absent for zero; nullable if either operand nullable";
                c.nulls = "strict: a NULL operand yields NULL";
                c.precision = "PostGIS clamp_srid: nonpositive int4 becomes 0, 1..999999 stays unchanged, larger int4 becomes 999000 + (srid % 999); no registry lookup or coordinate transformation";
                c.errors = "a nonliteral SRID or a non-Int32 SRID fails binding";
                c.algebra = vec!["Normalize folds literal normalized-zero labeling to the CRS-free geometry literal; nonzero labeling stays a typed call; both-literal strict NULL yields typed NULL"];
            }
            Transform => {
                c.signatures = vec!["Geometry × Int32 literal or NULL -> Geometry"];
                c.result_inference = "preserve family, stored axes, row/vertex count and order, structure and emptiness; replace CRS with the exact target stored SRID; nullable if either operand nullable";
                c.nulls = "strict: either NULL operand yields NULL before operation-body checks";
                c.empties = "EMPTY retains structure and target SRID and undergoes the same non-NULL SRID checks";
                c.dimensions = "only XY changes, longitude first; preserve every Z and M ordinate exactly";
                c.precision = "XY within 1 micrometre of pinned PostGIS, interpreted in output units and operation context (angular output requires its corresponding spatial interpretation, never a metre threshold on degrees); exact NULL, EMPTY, structure, ordering, stored SRID, Z/M and errors";
                c.errors = "guarded operation-body XX000, in order: target SRID 0; source SRID 0; equal nonzero stored SRIDs return verbatim before lookup; otherwise resolve source before target: catalog below 999000; reserved projections at/above 999000, with invalid reserved SRID and reserved LAEA band errors. Negative/reserved/unknown targets are never clamped or rejected at bind time. Point transformation failure raises for the first demanded failing point";
                c.operand_evaluation = "both operands guard the body in the actual occurrence's evaluation domain; filters, unselected CASE arms and unread targets preserve demand";
                c.algebra = vec!["equal nonzero stored SRIDs are a verbatim no-op without catalog or backend lookup", "no implicit reprojection, geography or per-value CRS expansion"];
            }
            GeomFromText => {
                c.signatures = vec!["Text literal -> Geometry"];
                c.result_inference = "the exact type of the validated nonempty XY POINT or POLYGON literal; a NULL literal yields a NULL Geometry";
                c.nulls = "strict: a NULL operand yields NULL";
                c.errors = "nonliteral text or WKT outside the admitted literal subset fails binding";
                c.algebra = vec!["Normalize folds the call to the GeometryWkt literal it denotes"];
            }
            ToInt64 => { c.signatures = vec!["Int32 -> Int64"]; c.result_inference = "Int64; preserve operand nullability"; c.precision = "lossless signed integer widening; Int64 identity is canonicalized to the operand and is not an operation"; }
            ToFloat64 => { c.signatures = vec!["Int32 -> Float64", "Int64 -> Float64", "Decimal(p,s) -> Float64", "Numeric -> Float64", "Float64 -> Float64"]; c.result_inference = "Float64; preserve operand nullability"; c.precision = "PostgreSQL binary64 numeric conversion; Decimal and Numeric convert through PostgreSQL numeric_float8 (the nearest binary64 value, ties to even), integer conversion rounds to the nearest representable value, and float64 identity preserves bits"; c.errors = "a Numeric whose magnitude is outside binary64 raises"; }
            ToNumeric => { c.signatures = vec!["Int32 -> Numeric", "Int64 -> Numeric", "Decimal(p,s) -> Numeric"]; c.result_inference = "Numeric; preserve operand nullability"; c.precision = "exact: PostgreSQL's implicit int4/int8 to numeric cast, display scale zero; a Decimal(p,s) value keeps its value and display scale s"; }
            ToDecimal => { c.signatures = vec!["Int32 -> Decimal(10,0)", "Int64 -> Decimal(19,0)"]; c.result_inference = "Decimal of scale zero wide enough for every value of the operand type; preserve operand nullability"; c.precision = "exact: PostgreSQL's implicit int4/int8 to numeric cast, display scale zero"; }
            Modulo => { c.signatures = vec!["Int32 × Int32 -> Int32", "Int64 × Int64 -> Int64", "Decimal(p1,s1) × Decimal(p2,s2) -> Decimal(min(p1-s1,p2-s2)+max(s1,s2), max(s1,s2))", "Numeric or Decimal × Numeric or Decimal, at least one Numeric -> Numeric"]; c.result_inference = "the operands' type; for Decimal the larger scale and the integer digits of the smaller integer part; Numeric: per value, the larger operand display scale; nullable if either operand nullable"; c.nulls = "strict: NULL operand yields NULL"; c.precision = "PostgreSQL int4mod/int8mod/numeric_mod: exact remainder of division truncated toward zero, so the result takes the dividend's sign; MIN % -1 is 0"; c.errors = "a present zero divisor raises division by zero"; }
            Add | Subtract => { c.signatures = vec!["Float64 × Float64 -> Float64", "Int32 × Int32 -> Int32", "Int64 × Int64 -> Int64", "Decimal(p1,s1) × Decimal(p2,s2) with p = max(p1-s1,p2-s2)+max(s1,s2)+1 <= 38 -> Decimal(p, max(s1,s2))", "Decimal(p1,s1) × Decimal(p2,s2) with max(p1-s1,p2-s2)+max(s1,s2)+1 > 38 -> Numeric", "Numeric or Decimal × Numeric or Decimal, at least one Numeric -> Numeric"]; c.result_inference = "Float64, the integer operands' type, or the exact numeric type of the larger display scale; nullable if either operand nullable"; c.precision = if operation == Add { "PostgreSQL float8 addition with fixed AST association; preserve NaN, infinity, and signed-zero behavior without reassociation; exact int4pl/int8pl/numeric_add" } else { "PostgreSQL float8 subtraction with fixed AST association; preserve NaN, infinity, and signed-zero behavior without reassociation; exact int4mi/int8mi/numeric_sub" }; c.errors = "PostgreSQL float8 finite-input overflow remains observable; no saturating or reassociated arithmetic; int4/int8 results outside the type raise integer out of range / bigint out of range"; }
            Multiply => { c.signatures = vec!["Float64 × Float64 -> Float64", "Int32 × Int32 -> Int32", "Int64 × Int64 -> Int64", "Decimal(p1,s1) × Decimal(p2,s2) with p1+p2 <= 38 -> Decimal(p1+p2, s1+s2)", "Decimal(p1,s1) × Decimal(p2,s2) with p1+p2 > 38 -> Numeric", "Numeric or Decimal × Numeric or Decimal, at least one Numeric -> Numeric"]; c.result_inference = "Float64, the integer operands' type, or the exact numeric type whose display scale is the sum of the operand scales; nullable if either operand nullable"; c.nulls = "strict: NULL operand yields NULL"; c.precision = "PostgreSQL float8 multiplication with fixed AST association, round-to-nearest and no contraction; preserve NaN, infinity and signed zero; exact PostgreSQL int4mul/int8mul/numeric_mul"; c.errors = "float8 raises NUMERIC_VALUE_OUT_OF_RANGE (SQLSTATE 22003) on overflow (a finite-input product is infinite) or underflow (a product of nonzero operands rounds to zero); int4/int8 results outside the type raise integer out of range / bigint out of range"; }
            Divide => { c.signatures = vec!["Float64 × nonzero Float64 literal -> Float64", "Float64 × NULLIF(Float64, zero) -> Float64", "Float64 × Float64 -> Float64 (checked)", "Int32 × Int32 -> Int32", "Int64 × Int64 -> Int64", "Numeric or Decimal × Numeric or Decimal -> Numeric"]; c.result_inference = "the operands' type, or Numeric for exact numerics; nullable if either operand nullable"; c.nulls = "strict: NULL operand yields NULL"; c.precision = "PostgreSQL float8 division, preserving IEEE-754 sign and NaN/infinity behavior after PostgreSQL zero-divisor rejection; PostgreSQL int4div/int8div truncate toward zero; numeric_div rounds half away from zero at the per-value select_div_scale display scale"; c.errors = "at run time, a present divisor equal to positive or negative zero raises division by zero (a NaN dividend excepted, as PostgreSQL float8div), only for rows the division is evaluated over (CASE selects an arm; FALSE AND or TRUE OR absorbs either operand's row error); a statically nonzero literal or a NULLIF zero guard proves the divisor nonzero (overloads float64_nonzero_literal and float64_nullif_zero), any other divisor binds float64_checked; an integer zero divisor raises division by zero and MIN / -1 raises integer out of range; a numeric zero divisor raises division by zero; Normalize folds successful constant values and retains operation-body faults as executable calls; row demand decides whether a fault is observable, including through parameter-dependent guards"; }
            NullIf => { c.signatures = vec!["Float64 × Float64 -> Float64"]; c.result_inference = "always nullable Float64: NULL when PostgreSQL equality is TRUE, otherwise the first operand"; c.nulls = "if the first operand is NULL, return NULL; if only the second is NULL, return the present first operand"; c.precision = "PostgreSQL float8 equality: NaN equals NaN and positive and negative zero compare equal"; c.operand_evaluation = "evaluate both operands once; return NULL exactly when equality is TRUE"; }
            CaseWhen => { c.signatures = vec!["Boolean × Float64 × Float64 -> Float64", "Boolean × T × T -> T for T Boolean, Int32, Int64, Decimal(p,s), Numeric, Text(UTF-8, binary), Date, Timestamp(unit) or Duration(unit)", "Boolean × Geometry × Geometry -> Geometry"]; c.result_inference = "the arms' type; for Geometry arms the union of their families and axes, may-be-empty if either arm may be, and the interpretation properties both arms declare (a NULL literal arm selects no value and leaves the other arm's type; arms declaring different properties, geography or Binary arms, and Geometry beside either are an unsupported construct); nullable if either arm nullable, unless (Float64 only) a structural zero-guard proof establishes that the only nullable arm is a NULLIF-protected division selected only for a nonzero divisor"; c.nulls = "SQL searched CASE: TRUE selects the then arm; FALSE or NULL selects the else arm; a CASE without ELSE has a typed NULL else arm"; c.precision = "the selected arm's value is preserved exactly (Float64 bits including NaN and signed zero, Decimal scale, Numeric display scale, Text bytes)"; c.operand_evaluation = "evaluate the condition once and each arm only over the rows that select it; nested occurrences preserve WHEN priority"; c.errors = "at run time, errors in an unselected arm are not observable; Normalize folds successful constant values and retains operation-body faults as executable calls; row demand decides whether a fault is observable, including through parameter-dependent guards"; }
            Coalesce => {
                c.signatures = vec!["Float64 × Float64 × ... -> Float64 (coalesce_float64)", "T × T × ... -> T for T Boolean, Int32, Int64, Decimal(p,s), Numeric, Text(UTF-8, binary), Date, Timestamp(unit) or Duration(unit) (coalesce_value)", "Geometry × Geometry × ... -> Geometry (coalesce_geometry)"];
                c.result_inference = "the operands' one value type; for Geometry operands the union of their families and axes, may-be-empty if any operand may be, and the interpretation properties every operand declares (a NULL literal operand selects no value and contributes no type; operands declaring different properties, geography or Binary operands are an unsupported construct); nullable only if every operand is nullable";
                c.nulls = "SQL COALESCE: the first operand that is not NULL, else NULL";
                c.precision = "the selected operand's value is preserved exactly (Float64 bits including NaN and signed zero, Decimal scale, Numeric display scale, Text bytes)";
                c.operand_evaluation = "evaluate the operands in order, each only over the rows every earlier operand leaves NULL";
                c.errors = "at run time, errors in an operand a row does not reach are not observable; Normalize folds successful constant operands only while they remain demanded; operation-body faults remain executable calls whose errors follow result demand";
                c.algebra = vec!["COALESCE(a, b, ...) is CASE WHEN a IS NOT NULL THEN a ELSE COALESCE(b, ...) END", "the SQL frontend drops NULL literal operands and lowers a single remaining operand to itself"];
            }
            GeomFromWkb => { c.signatures = vec!["Binary -> Geometry", "Binary, non-NULL Int32 literal -> Geometry", "Geometry -> Geometry"]; c.result_inference = "Binary: canonical planar Geometry whose CRS its records decide (each record's EWKB SRID, 0 without one, clamped as PostGIS clamps a label); a literal SRID overrides encoded labels using normalized PostGIS labeling, including explicit zero; Geometry: identity, preserving all type facts and row domain"; c.nulls = "strict: preserve NULL"; c.errors = "malformed or unsupported WKB (or source-native geometry: a Shapefile record or a FlatGeobuf feature) raises a decode error in the source adapter for homogeneous predecode, before spatial evaluation and only for rows the source adapter decodes, or on demanded frame rows for in-program decode: a row the source's bbox pruning excluded is never read or decoded and raises nothing. Pruning applies only under a predicate implying envelope intersection that every excluded row provably fails, given the pruning metadata: Parquet row-group statistics, or a FlatGeobuf packed Hilbert R-tree whose node boxes are trusted as the features' envelopes (an index box that understates its feature can exclude a matching row). For a Binary signature over a column the source adapter decodes and every read of which in the query is this call, the adapter keeps a malformed record as a NULL row and the call raises only on a row it is evaluated on: a WKB record raises CUGEO_GEOMETRY_CUDF_INVALID_WKB (XX000) where PostGIS's WKB parser rejects it too and CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE where PostGIS decodes it (a non-finite ordinate, bytes after the record), another source's record its decode error. In a CASE arm the row does not select, a COALESCE operand after one not NULL on the row, a conjunct whose result is decided by another, an expression over a row a Filter below drops, or a join operand whose other input has no row, it raises nothing; under a LIMIT above 0 that decides the row errors of the input it reads it is a row error of that LIMIT; a fused stage that reads the decoded geometry without evaluating this call raises it at once; an unsupported record still fails the decode"; c.precision = "preserve WKB binary64 coordinates exactly"; }
            SubtractTimestamp => { c.signatures = vec!["Timestamp(unit1) × Timestamp(unit2) -> Duration(microsecond)"]; c.result_inference = "exact signed PostgreSQL microsecond Duration; nullable if either operand nullable"; c.nulls = "strict: NULL operand yields NULL"; c.precision = "checked subtraction of millisecond/microsecond timestamps (each scaled exactly to PostgreSQL microseconds when the units differ); no binary-float conversion"; c.errors = "an exact microsecond difference outside signed int64 raises DATETIME_VALUE_OUT_OF_RANGE, PostgreSQL's interval out of range (22008), before wraparound"; }
            DateTrunc => { c.signatures = vec!["non-null canonical Text unit literal × Timestamp(millisecond|microsecond) -> Timestamp(microsecond)"]; c.result_inference = "Timestamp(microsecond); preserve timestamp operand nullability"; c.nulls = "strict: NULL timestamp yields NULL; the admitted unit operand is a non-null canonical unit literal"; c.precision = "PostgreSQL timestamp-without-time-zone truncation (equal to timestamptz truncation in a UTC session) in the proleptic Gregorian calendar with astronomical years, for the canonical units microseconds, milliseconds, second, minute, hour, day, week (ISO, Monday), month, quarter, year, decade, century and millennium, using PostgreSQL's decade/century/millennium year rules; no time-zone conversion"; c.errors = "nonliteral, NULL, or noncanonical unit and non-Timestamp operands fail binding; a truncated instant outside PostgreSQL's timestamp range, 4714-11-24 00:00:00 BC (Julian day 0, Unix day -2440588) to before 294277-01-01, raises DATETIME_VALUE_OUT_OF_RANGE, PostgreSQL's timestamp out of range (22008)"; }
            ToTimestamp => {
                c.signatures = vec!["Date -> Timestamp(microsecond)"];
                c.result_inference = "Timestamp(microsecond); preserve operand nullability";
                c.precision = "exact: PostgreSQL's implicit date to timestamp cast, midnight of the calendar day";
                c.errors = "a date before 4714-11-24 BC or from 294277-01-01 raises DATETIME_VALUE_OUT_OF_RANGE, PostgreSQL's date out of range for timestamp (22008)";
                c.algebra = vec!["a Date literal folds to the Timestamp literal of its midnight"];
            }
            AddDays | SubtractDays => {
                c.signatures = vec!["Date × Int32 -> Date"];
                c.result_inference = "Date; nullable if either operand nullable";
                c.precision = if operation == AddDays {
                    "exact: PostgreSQL date + integer (date_pli); integer + date is the same call with its operands exchanged"
                } else {
                    "exact: PostgreSQL date - integer (date_mii)"
                };
                c.errors = "a result outside PostgreSQL's date range (4714-11-24 BC to 5874897-12-31, Unix days -2440588 to 2145042905) raises DATETIME_VALUE_OUT_OF_RANGE, PostgreSQL's date out of range (22008)";
            }
            SubtractDate => {
                c.signatures = vec!["Date × Date -> Int32"];
                c.result_inference = "Int32 days; nullable if either operand nullable";
                c.precision = "exact: PostgreSQL date - date (date_mi), the signed count of days";
                c.errors = "a difference outside int4 raises NUMERIC_VALUE_OUT_OF_RANGE (only possible for dates outside PostgreSQL's date range)";
            }
            IsNull => { c.signatures = vec!["Any typed value -> non-null Boolean"];
                c.result_inference = "non-null Boolean"; c.nulls = "true for NULL; false for present values including typed empty"; }
        }
        c
    }).collect()
}

pub fn support_matrix() -> serde_json::Value {
    serde_json::json!({
        "profiles": Profile::ALL.map(Profile::definition),
        "properties": crate::properties::definitions(),
        "operations": operations().into_iter().map(|contract| {
            let mut value = serde_json::to_value(&contract).expect("operation declaration");
            value["digest"] = serde_json::json!(contract.digest());
            value
        }).collect::<Vec<_>>(),
        "relations": {"unit": "exactly one empty row", "read": "typed declaration; no data access", "project": "preserve row occurrences",
            "filter": "retain only TRUE", "join": ["inner: retain only TRUE pairs", "left: NULL extend unmatched right once", "right: NULL extend unmatched left once; Normalize rewrites it to left with swapped inputs", "semi: retain each left row once where some right row makes the condition TRUE; outputs only the left fields", "anti: retain each left row once where no right row makes the condition TRUE; outputs only the left fields"],
            "knn_join": "row-producing per-left explicit fixed-k or all-minimum nearest selection; all-minimum emits every exact native binary64 minimum below FLT_MAX, applies an optional positive finite inclusive cutoff, skips NULL/EMPTY and raises missing capability for demanded unresolved distance; all-minimum partners form a bag within original query order; fixed-k: query and target orientation is retained; duplicate target rows remain distinct; pinned planar ST_Distance semantics rank candidates; a distance is NULL when either operand is NULL or empty or when it is not below the binary32 maximum (PostGIS ST_Distance); absent Skip: NULL/empty operands emit no pair and NULL-distance pairs are not selected; absent RankLast (PostgreSQL ORDER BY query <-> target LIMIT k): a NULL distance ranks after every present distance, so each left row pairs with min(k, right rows) right rows; equal-distance boundary choice, NULL distances included, is SQL-unspecified; output retains original left/right row identity",
            "aggregate": "nullable int32/int64, Decimal, Numeric, Timestamp, or explicit UTF-8 binary-text keys; NULL keys group together; equal Decimal/Numeric values group together at any display scale and a Numeric key prints the largest display scale in its group; grouping precedes contributions",
            "window": "preserve row occurrences and append one value per window function; PostgreSQL 17 semantics over PARTITION BY (NULL keys partition together) and ORDER BY peers: ranking, NTILE, LAG/LEAD and FIRST_VALUE/LAST_VALUE, and count/sum/avg/min/max with the aggregate result types over ROWS or GROUPS frames (offsets count rows or peer groups) or RANGE frames bounded by UNBOUNDED or CURRENT ROW; no output order; the order among peers is SQL-unspecified"},
        "aggregates": {"count_rows": "every original row occurrence contributes", "count_valid": "every non-NULL value contributes",
            "average": "ignore NULL inputs; Float64 returns nullable PostgreSQL float8, int4, int8, Decimal and Numeric return PostgreSQL Numeric, and Duration returns PostgreSQL microsecond interval",
            "float64_average": "PostgreSQL float8 AVG transition/final semantics, including NULL for an empty or all-NULL group, finite overflow errors, and PostgreSQL NaN/infinity behavior; no reassociation permission",
            "collect_geometry": "ignore NULL Geometry inputs and collect every present grouped value without deduplication or flattening Multi*/GeometryCollection arguments; no ordering guarantee is implied",
            "union_geometry": "PostGIS ST_Union(geometry) aggregate over planar XY Geometry: ignore NULL inputs; NULL when no input is present; all-EMPTY inputs give EMPTY of the highest PostGIS type among them; one nonempty polygon among the inputs is returned unchanged; otherwise the GEOS point-set union, Polygon or MultiPolygon over polygonal inputs",
            "decimal_average": "exact sum/count (a Numeric sum at its largest input display scale); PostgreSQL numeric_div/select_div_scale selects result scale and rounds decimal ties away from zero",
            "duration_average": "PostgreSQL interval_avg uses checked interval accumulation, then divides accumulated microseconds by count through binary64 and rint ties-to-even at microsecond resolution",
            "accumulator": "signed int64", "result": "non-null int64", "count_accumulator": "signed int64", "count_result": "non-null int64", "overflow": "error before wraparound",
            "empty_keyed": "zero rows", "empty_global": "one row; counts are zero while averages, geometry collection and geometry union are NULL",
            "reordering": "count reordering is exact; no permission for uncontracted floating sums",
            "sum": "ignore NULL inputs; NULL for an empty or all-NULL group; int4 -> int8, int8 -> Decimal(38,0), Decimal(p<=18,s) -> Decimal(38,s), Decimal(p>18,s) -> Numeric at display scale s, Numeric -> Numeric at the largest input display scale, float8 -> float8, Duration(unit) -> Duration(unit) of the same unit (exact in that unit, so equal to the PostgreSQL microsecond interval sum; consumers rescale by unit as for every Duration); exact integer, decimal and duration accumulation with an overflow error instead of wraparound or rounding, a Duration sum also raising when it leaves the PostgreSQL microsecond interval range; float8 SUM carries a documented tolerance, not an ordered-transition guarantee",
            "min_max": "ignore NULL inputs; NULL for an empty or all-NULL group; result type equals the input type; among equal Numeric values the largest display scale; total orders of the comparison contracts (float8 NaN highest), UTF-8 binary (C collation) text order and bytea order (unsigned bytes, a proper prefix first)"},
        "literals": {"geometry_wkt": "validated nonempty XY POINT or POLYGON WKT retained exactly as a typed Geometry literal; geometry construction is deferred to execution; semantic identity compares its canonical spelling",
            "decimal": "exact unscaled base-10 coefficient with the declared Decimal(p,s) scale, p <= 38",
            "timestamp": "signed count of the declared unit since 1970-01-01 00:00:00 without time zone",
            "date": "signed count of days since 1970-01-01 in the proleptic Gregorian calendar",
            "duration": "signed count of the declared unit; day-time only (no calendar months)"},
        "normalize": ["RIGHT join to LEFT with swapped inputs; a result that observes the join's columns keeps the written column order", "literal geometry constructors fold to GeometryWkt literals or typed NULL", "constant operand of equality written second", "constant or zero-or-one-row operand of a symmetric spatial operation written second", "COUNT(non-null literal) to COUNT(*)", "shared relations stay shared"],
        "pairing": ["scalar_scalar", "positional: equal-length requirement", "scalar_broadcast", "singleton_broadcast: length-one requirement", "external: supplied declaration only"],
        "unsupported": ["geography operations beyond Distance, DWithin and Geometry-to-Geography construction", "arithmetic beyond Float64 add/subtract/multiply, guarded Float64 division, exact int4/int8/numeric add/subtract/multiply/divide/modulo, timestamp subtraction, date ± integer and date - date", "DATE_TRUNC with a nonliteral unit or a time zone", "CASE result domains other than searched Float64", "implicit casts outside the catalog", "opaque equality/grouping", "aggregate modifiers", "full joins", "declarative alignment", "executable host calls"],
        "qualification": "Binding support only. No executor or GPU admission is implied."
    })
}

impl OperationContract {
    pub fn digest(&self) -> crate::ContentDigest {
        crate::ContentDigest::of(self)
    }
}

/// A registered semantic profile: the reference whose answers a plan
/// follows. A plan names one profile by id and digest; validation admits
/// only a registered pair, and the binder refuses an operation the profile
/// does not admit with `DiagnosticCode::OperationOutsideProfile`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// Planar XY geometry semantics, `postgis:3.6.4:geometry:xy`. Admits
    /// every catalog operation.
    #[default]
    Postgis,
    /// Presto through Velox's native worker, planar geometry,
    /// `presto:velox-7a876d3:geometry:xy`. Admits `spatial:area`,
    /// `spatial:npoints` and `spatial:centroid`, each over one Geometry
    /// operand, and `spatial:distance` over two, each declared Point,
    /// Polygon or both, `spatial:within(point, polygon)` and
    /// `spatial:contains(polygon, point)` over a Geometry operand declared
    /// Point and one declared Polygon, and `spatial:intersects` over such a
    /// Point and Polygon in either order. It also admits `core:case_when` over
    /// any operands, each spatial call inside it being checked on its own.
    /// It admits no KNN join.
    Presto,
}

impl Profile {
    pub const ALL: [Self; 2] = [Self::Postgis, Self::Presto];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Postgis => "postgis:3.6.4:geometry:xy",
            Self::Presto => "presto:velox-7a876d3:geometry:xy",
        }
    }

    pub const fn admits(self, operation: Operation) -> bool {
        match self {
            Self::Postgis => true,
            Self::Presto => matches!(
                operation,
                Operation::Area
                    | Operation::NPoints
                    | Operation::Centroid
                    | Operation::Distance
                    | Operation::CaseWhen
                    | Operation::Within
                    | Operation::Contains
                    | Operation::Intersects
            ),
        }
    }

    /// Whether the profile admits a KNN join, which ranks by planar distance.
    pub const fn admits_knn_join(self) -> bool {
        matches!(self, Self::Postgis)
    }

    /// Whether the profile admits `operation`, which it admits, over
    /// arguments of these types. Presto admits `core:case_when` over any.
    pub fn admits_operands(self, operation: Operation, arguments: &[&crate::DataType]) -> bool {
        use crate::{DataType::Geometry, Family};
        let only = |argument: &crate::DataType, family: Family| matches!(argument, Geometry(geometry) if geometry.families == [family].into());
        match self {
            Self::Postgis => true,
            Self::Presto => match (operation, arguments) {
                (Operation::CaseWhen, _) => true,
                (Operation::Within, [point, polygon]) | (Operation::Contains, [polygon, point]) => {
                    only(point, Family::Point) && only(polygon, Family::Polygon)
                }
                (Operation::Intersects, [first, second]) => {
                    (only(first, Family::Point) && only(second, Family::Polygon))
                        || (only(first, Family::Polygon) && only(second, Family::Point))
                }
                (Operation::Within | Operation::Contains | Operation::Intersects, _) => false,
                _ => {
                    let arity = if operation == Operation::Distance {
                        2
                    } else {
                        1
                    };
                    self.admits(operation)
                        && arguments.len() == arity
                        && arguments.iter().all(|argument| {
                            matches!(argument, Geometry(geometry)
                            if !geometry.families.is_empty()
                                && geometry.families.iter().all(|family| {
                                    matches!(family, Family::Point | Family::Polygon)
                                }))
                        })
                }
            },
        }
    }

    /// The variant of a call of `operation` under this profile.
    pub fn variant(self, operation: Operation) -> crate::CallVariant {
        let mut variant = crate::CallVariant::default();
        match (self, operation) {
            (Self::Presto, Operation::NPoints) => {
                variant.ring_closure = crate::RingClosure::Omitted
            }
            (Self::Presto, Operation::Centroid) => variant.empty_result = crate::EmptyResult::Null,
            _ => {}
        }
        variant
    }

    /// The registered definition: the reference pins and the contracts of
    /// the admitted operations. Operation and property meaning have one owner.
    pub fn definition(self) -> serde_json::Value {
        let operations: Vec<_> = operations()
            .into_iter()
            .filter(|contract| self.admits(contract.operation))
            .collect();
        match self {
            Self::Postgis => serde_json::json!({"id": self.id(), "postgis": "3.6.4 94d984b",
                "geos": "3.14.1-CAPI-1.20.5", "postgresql": "18.6",
                "operations": operations, "properties": crate::properties::definitions()}),
            Self::Presto => serde_json::json!({"id": self.id(),
            "velox": "7a876d3dbe74b1a71ea1bb273eb421f39d79dee1", "geos": "3.10.7",
            "operations": operations,
            "operands": {
                "spatial:area": "one Geometry operand declared Point, Polygon or both; an operand that may hold a LineString, MultiPoint, MultiLineString, MultiPolygon or GeometryCollection is outside the profile",
                "spatial:npoints": "one Geometry operand declared Point, Polygon or both; an operand that may hold a LineString, MultiPoint, MultiLineString, MultiPolygon or GeometryCollection is outside the profile",
                "spatial:centroid": "one Geometry operand declared Point, Polygon or both; an operand that may hold a LineString, MultiPoint, MultiLineString, MultiPolygon or GeometryCollection is outside the profile",
                "core:case_when": "any operands; each spatial call inside it is admitted on its own operands",
                "spatial:distance": "two Geometry operands, each declared Point, Polygon or both; an operand that may hold a LineString, MultiPoint, MultiLineString, MultiPolygon or GeometryCollection is outside the profile",
                "spatial:within": "ST_Within(point, polygon): a Geometry operand declared Point only, then one declared Polygon only; another family or the other orientation is outside the profile",
                "spatial:contains": "ST_Contains(polygon, point): a Geometry operand declared Polygon only, then one declared Point only; another family or the other orientation is outside the profile",
                "spatial:intersects": "ST_Intersects(point, polygon) or ST_Intersects(polygon, point): one Geometry operand declared Point only and one declared Polygon only; another family is outside the profile"},
            "overlay": {
                "core:case_when": {"nulls": "keeps the SQL searched CASE meaning of its catalog contract: TRUE selects the then arm, FALSE or NULL the else arm"},
                "spatial:area": {"precision": "Velox ST_Area: GEOS binary64 planar area of the decoded Point or Polygon"},
                "spatial:npoints": {"precision": "Velox ST_NumPoints: exact count of stored vertices; each ring's closing point is not counted", "variant": self.variant(Operation::NPoints)},
                "spatial:centroid": {"empties": "an empty Geometry yields NULL", "result_inference": "planar XY Point Geometry with the operand's interpretation; nullable",
                    "precision": "Velox ST_Centroid: GEOS 3.10.7 Centroid of the decoded Point or Polygon; a Point is returned exactly; a Polygon within |got - want| <= 2^-45 S + 2^-510 per coordinate, S the row's largest finite coordinate magnitude", "variant": self.variant(Operation::Centroid)},
                "spatial:distance": {"empties": "NULL when either operand is EMPTY, a Point with a NaN ordinate decoding as EMPTY; the distance cuGeo measures to such a Point is NULL as well, so it is no divergence here",
                    "precision": "Velox ST_Distance: GEOS 3.10.7 planar distance of the decoded Point or Polygon operands; within |got - want| <= 2^-45 S + 2^-510, S the pair's largest finite coordinate magnitude; a pair of decoded operands carries SRID 0 each, so no SRID error arises"},
                "spatial:within": {"empties": "false when either operand is EMPTY, a Point with a NaN ordinate decoding as EMPTY",
                    "precision": "Velox ST_Within: false where the Polygon's envelope does not contain the Point's, else GEOS 3.10.7 within; a Point on a shell or hole boundary is not within; the answer is the exact one for the input coordinates"},
                "spatial:contains": {"empties": "false when either operand is EMPTY, a Point with a NaN ordinate decoding as EMPTY",
                    "precision": "Velox ST_Contains: false where the Polygon's envelope does not contain the Point's, else GEOS 3.10.7 contains; a Polygon does not contain a Point on its shell or hole boundary; the answer is the exact one for the input coordinates"},
                "spatial:intersects": {"empties": "false when either operand is EMPTY, a Point with a NaN ordinate decoding as EMPTY",
                    "precision": "Velox ST_Intersects: false where the envelopes do not intersect, else GEOS 3.10.7 intersects; a Point on a shell or hole boundary intersects the Polygon; the answer is the exact one for the input coordinates"}},
            "geometry_fields": "a WKB field decodes as Velox ST_GeomFromBinary decodes it: X and Y are kept, Z and M are dropped and an EWKB SRID is ignored; the decoded value is planar XY Geometry with SRID 0",
            "divergences": [
                "a Polygon with coordinates near 2^52 or larger: Velox and cuGeo each lose ring-area terms to binary64 rounding, so the two answers can differ from each other and from the exact area; cuGeo returns its own binary64 sum",
                "a Polygon with a NaN or infinite vertex: Velox answers NaN; cuGeo raises its invalid-geometry decode error",
                "a WKB record followed by extra bytes: Velox ignores the extra bytes and answers; cuGeo raises its invalid-geometry decode error",
                "a Point with a NaN X or Y: Velox decodes it as POINT EMPTY, so ST_NumPoints is 0 and ST_Centroid is NULL; cuGeo keeps the Point, whose NPoints is 1 and whose Centroid is the Point",
                "ST_Within, ST_Contains and ST_Intersects over a Polygon whose ring overlaps itself, as a ring traced twice: GEOS locates the Point by crossing parity, so a Point it encloses twice (not one on the ring) is not within or contained and does not intersect; cuGeo locates it by its nonzero winding number, so it is within, contained and intersects",
                "ST_Within, ST_Contains and ST_Intersects over a Polygon whose hole crosses its shell, with the Point inside the Polygon's envelope (on its boundary too): GEOS raises a TopologyException, a Presto user error; cuGeo answers by the Point's location"
            ]}),
        }
    }

    /// SHA-256 of the canonical definition, computed once per process.
    pub fn digest(self) -> crate::ContentDigest {
        static DIGESTS: [std::sync::OnceLock<crate::ContentDigest>; 2] =
            [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
        *DIGESTS[self as usize].get_or_init(|| crate::ContentDigest::of(&self.definition()))
    }

    /// The registered profile with this id and digest.
    pub fn registered(id: &str, digest: crate::ContentDigest) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|profile| profile.id() == id && profile.digest() == digest)
    }
}
/// SHA-256 of canonical support_matrix JSON, computed once per process.
pub fn catalog_digest() -> crate::ContentDigest {
    static DIGEST: std::sync::OnceLock<crate::ContentDigest> = std::sync::OnceLock::new();
    *DIGEST.get_or_init(|| crate::ContentDigest::of(&support_matrix()))
}
