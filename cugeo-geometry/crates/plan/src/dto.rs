// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapter-owned, untrusted declarations. IDs are bindings, never row positions.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

macro_rules! id {
    ($name:ident) => {
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub u32);
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}
id!(RelationId);
id!(FieldId);
id!(ExprId);
id!(OccurrenceId);
id!(RequirementId);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompilerLimits {
    pub wire_bytes: usize,
    pub nodes: usize,
    pub depth: usize,
    pub fields: usize,
    pub environment_entries: usize,
    pub payload_bytes: usize,
    pub diagnostics: usize,
}
// Size and count limits bound only host work proportional to the plan, so the
// defaults sit orders of magnitude above realistic plans. depth bounds
// recursion, and so the stack, and stays tight.
impl Default for CompilerLimits {
    fn default() -> Self {
        Self {
            wire_bytes: 1024 * 1024 * 1024,
            nodes: 10_000_000,
            depth: 128,
            fields: 10_000_000,
            environment_entries: 1_000_000,
            payload_bytes: 256 * 1024 * 1024,
            diagnostics: 100,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub adapter: String,
    pub location: Location,
}

/// Where in an adapter's input an item came from. Serializes as one string:
/// `byte:<offset>` for [`Location::Byte`], the text itself otherwise.
#[derive(Clone, PartialEq, Eq)]
pub enum Location {
    /// A byte offset into the adapter's source text; negative when unknown.
    Byte(i32),
    /// An adapter-defined location.
    Other(String),
}
impl Default for Location {
    fn default() -> Self {
        Self::Other(String::new())
    }
}
impl std::fmt::Display for Location {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Byte(offset) => write!(f, "byte:{offset}"),
            Self::Other(text) => f.write_str(text),
        }
    }
}
impl std::fmt::Debug for Location {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.to_string(), f)
    }
}
impl Serialize for Location {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}
impl<'de> Deserialize<'de> for Location {
    /// `byte:<offset>` in its canonical spelling is [`Location::Byte`]; every
    /// other string, including a non-canonical offset, is kept as written.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        let offset = text
            .strip_prefix("byte:")
            .and_then(|digits| digits.parse::<i32>().ok())
            .filter(|offset| format!("byte:{offset}") == text);
        Ok(offset.map_or(Self::Other(text), Self::Byte))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Presentation {
    pub source: Option<Source>,
    pub alias: Option<String>,
    pub annotations: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Family {
    Point,
    LineString,
    Polygon,
    MultiPoint,
    MultiLineString,
    MultiPolygon,
    GeometryCollection,
}
impl Family {
    pub fn all() -> BTreeSet<Self> {
        use Family::*;
        [
            Point,
            LineString,
            Polygon,
            MultiPoint,
            MultiLineString,
            MultiPolygon,
            GeometryCollection,
        ]
        .into()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Axes {
    XY,
    XYZ,
    XYM,
    XYZM,
}
impl Axes {
    pub fn all() -> BTreeSet<Self> {
        [Self::XY, Self::XYZ, Self::XYM, Self::XYZM].into()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Crs {
    Authority {
        authority: String,
        code: String,
        definition_version: String,
    },
    Definition {
        format: String,
        version: String,
        text: String,
    },
    Opaque {
        producer: String,
        identity: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", deny_unknown_fields)]
pub enum PropertyValue {
    Crs(Crs),
    Text(String),
    Integer(i64),
    Boolean(bool),
    /// IEEE binary64 bits preserve precision metadata without JSON NaN ambiguity.
    Float64(u64),
    Opaque {
        type_id: String,
        payload: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", content = "value", deny_unknown_fields)]
pub enum PropertyState {
    Uniform(Option<PropertyValue>),
    PerValue(FieldId),
    Unknown,
    Absent,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticProperty {
    pub id: String,
    pub definition_digest: crate::ContentDigest,
    pub value: PropertyState,
    pub affects_meaning: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryType {
    pub families: BTreeSet<Family>,
    pub axes: BTreeSet<Axes>,
    pub may_be_empty: bool,
    pub properties: Vec<SemanticProperty>,
}
impl GeometryType {
    /// Explicit planar XY interpretation, with absent CRS (no default authority).
    pub fn planar(families: impl IntoIterator<Item = Family>) -> Self {
        Self {
            families: families.into_iter().collect(),
            axes: [Axes::XY].into(),
            may_be_empty: true,
            properties: crate::properties::Property::planar_defaults(),
        }
    }
    /// This type with its `spatial:crs` property set to `crs`.
    pub fn with_crs(mut self, crs: PropertyState) -> Self {
        for property in &mut self.properties {
            if property.id == "spatial:crs" {
                property.value = crs.clone();
            }
        }
        self
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "detail", deny_unknown_fields)]
pub enum DataType {
    Boolean,
    Int32,
    Int64,
    Float64,
    /// PostgreSQL `bytea` / Arrow variable-width binary bytes. The bytes have
    /// no character encoding; MIN/MAX order them as PostgreSQL's `byteacmp`
    /// does, by unsigned bytes with a proper prefix first. Spatial sources use this
    /// type for physical WKB until an explicit `spatial:geom_from_wkb`
    /// occurrence produces canonical Geometry.
    Binary,
    /// PostgreSQL text represented as valid UTF-8 and compared/ordered by its
    /// encoded bytes. This is the explicit C/binary-collation contract used by
    /// native dataframe execution; locale-sensitive collations are different
    /// semantic types and are not silently admitted here.
    Text {
        encoding: TextEncoding,
        comparison: TextComparison,
    },
    /// Exact fixed-scale decimal source value.
    Decimal {
        precision: u8,
        scale: u8,
    },
    /// PostgreSQL arbitrary-precision numeric result (for example AVG over a
    /// fixed-scale decimal input).
    Numeric,
    /// PostgreSQL timestamp without time zone at its declared source unit.
    Timestamp {
        unit: TimeUnit,
    },
    /// PostgreSQL `date`: a calendar day without time zone, stored as signed
    /// 32-bit days since 1970-01-01 (Arrow date32, cudf TIMESTAMP_DAYS).
    Date,
    /// Exact signed day-time duration. Q10 cannot produce calendar months.
    Duration {
        unit: TimeUnit,
    },
    Geometry(GeometryType),
    Geography(GeometryType),
    Opaque {
        namespace: String,
        name: String,
        version: u32,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextEncoding {
    Utf8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextComparison {
    Binary,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeUnit {
    Millisecond,
    Microsecond,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueType {
    pub data: DataType,
    pub nullable: bool,
}
impl ValueType {
    pub fn float64(nullable: bool) -> Self {
        Self {
            data: DataType::Float64,
            nullable,
        }
    }
    pub fn int32(nullable: bool) -> Self {
        Self {
            data: DataType::Int32,
            nullable,
        }
    }
    pub fn text(nullable: bool) -> Self {
        Self {
            data: DataType::Text {
                encoding: TextEncoding::Utf8,
                comparison: TextComparison::Binary,
            },
            nullable,
        }
    }
    pub fn binary(nullable: bool) -> Self {
        Self {
            data: DataType::Binary,
            nullable,
        }
    }
    pub fn boolean(nullable: bool) -> Self {
        Self {
            data: DataType::Boolean,
            nullable,
        }
    }
    pub fn int64(nullable: bool) -> Self {
        Self {
            data: DataType::Int64,
            nullable,
        }
    }
    pub fn decimal(precision: u8, scale: u8, nullable: bool) -> Self {
        Self {
            data: DataType::Decimal { precision, scale },
            nullable,
        }
    }
    pub fn numeric(nullable: bool) -> Self {
        Self {
            data: DataType::Numeric,
            nullable,
        }
    }
    pub fn timestamp(unit: TimeUnit, nullable: bool) -> Self {
        Self {
            data: DataType::Timestamp { unit },
            nullable,
        }
    }
    pub fn date(nullable: bool) -> Self {
        Self {
            data: DataType::Date,
            nullable,
        }
    }
    pub fn duration(unit: TimeUnit, nullable: bool) -> Self {
        Self {
            data: DataType::Duration { unit },
            nullable,
        }
    }
    pub fn geometry(families: impl IntoIterator<Item = Family>, nullable: bool) -> Self {
        Self {
            data: DataType::Geometry(GeometryType::planar(families)),
            nullable,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub id: FieldId,
    pub name: String,
    pub value_type: ValueType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shape {
    Scalar,
    Vector,
    Relation,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Effects {
    Pure,
    Volatile,
    Effectful,
    Opaque,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cardinality {
    Preserved,
    Expanded,
    Filtered,
    Unknown,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostBoundary {
    pub token: String,
    pub operation: String,
    pub dependencies: Vec<String>,
    pub effects: Effects,
    pub evaluation_scope: String,
    pub cardinality: Cardinality,
    pub parent_row_domains: Vec<String>,
    /// Only registered preservation rules can retain facts. V1 admits no implicit rule.
    pub preservation: Option<String>,
    pub fresh_version_domain: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSchema {
    pub name: String,
    pub fields: Vec<Field>,
    pub shape: Shape,
    pub row_domain: String,
    pub active_geometry: Option<FieldId>,
    pub host: Option<HostBoundary>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaSnapshot {
    pub version: String,
    pub inputs: Vec<InputSchema>,
    pub parameters: BTreeMap<String, ValueType>,
    pub pairing_relations: Vec<PairingRelation>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairingRelation {
    pub name: String,
    pub contract: String,
    pub contract_version: u32,
    pub left_row_domain: String,
    pub right_row_domain: String,
    pub missing_rows: bool,
    pub duplicates: String,
    pub order: String,
    pub restoration: String,
    pub attributes: Vec<Field>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticEnvironment {
    pub catalog_digest: crate::ContentDigest,
    pub profile: String,
    pub profile_digest: crate::ContentDigest,
    pub symbols: BTreeMap<String, String>,
    pub required_properties: BTreeMap<String, crate::ContentDigest>,
    pub crs_equivalences: Vec<(Crs, Crs)>,
}
impl SemanticEnvironment {
    /// The current catalog under `profile`, with no symbols, required
    /// properties or CRS equivalences.
    pub fn under(profile: crate::catalog::Profile) -> Self {
        Self {
            catalog_digest: crate::catalog::catalog_digest(),
            profile: profile.id().into(),
            profile_digest: profile.digest(),
            symbols: BTreeMap::new(),
            required_properties: BTreeMap::new(),
            crs_equivalences: vec![],
        }
    }
}
impl Default for SemanticEnvironment {
    /// [`SemanticEnvironment::under`] the planar XY profile.
    fn default() -> Self {
        Self::under(crate::catalog::Profile::Postgis)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum FieldRef {
    Id {
        field: FieldId,
    },
    Name {
        relation: Option<RelationId>,
        name: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", deny_unknown_fields)]
pub enum Literal {
    Null,
    Boolean(bool),
    /// IEEE binary64 bits preserve signed zero, infinities and NaNs in JSON.
    Float64(u64),
    Int32(i32),
    Int64(i64),
    Text(String),
    /// Exact fixed-scale decimal: the canonical base-10 unscaled coefficient
    /// (no sign for zero, no leading zeros); the declared `Decimal` type
    /// supplies the scale. Text keeps all 38 digits exact on every JSON path.
    Decimal(String),
    /// Timestamp without time zone: signed count of the declared unit since
    /// 1970-01-01 00:00:00.
    Timestamp(i64),
    /// Date: signed count of days since 1970-01-01 (proleptic Gregorian).
    Date(i32),
    /// Exact day-time duration: signed count of the declared unit.
    Duration(i64),
    /// A validated, nonempty XY `POINT` or `POLYGON` WKT literal. The text is retained
    /// exactly for later geometry materialization; canonical planning does not
    /// construct host geometry objects or round coordinates.
    GeometryWkt {
        text: String,
    },
}

/// Infer the exact canonical type of the bounded WKT-literal subset.
///
/// Only nonempty XY Point and Polygon literals are admitted. Rings require
/// finite XY ordinates, minimum cardinality and closure; this does not
/// establish topological validity or construct geometry.
pub fn geometry_wkt_literal_type(text: &str) -> Option<ValueType> {
    geometry_wkt_literal_check(text).ok()
}

/// [`geometry_wkt_literal_type`] with the reason a text is outside the bounded
/// WKT-literal subset.
///
/// # Errors
/// Returns a reason for malformed WKT or values outside the nonempty XY
/// Point/Polygon literal subset, including invalid coordinates or rings.
pub fn geometry_wkt_literal_check(text: &str) -> Result<ValueType, &'static str> {
    let (family, _) = WktCursor::new(text).geometry()?;
    let mut ty = ValueType::geometry([family], false);
    let DataType::Geometry(geometry) = &mut ty.data else {
        unreachable!()
    };
    geometry.may_be_empty = false;
    Ok(ty)
}

/// The canonical spelling of an admitted WKT literal: the same family and
/// binary64 coordinates in order, written `POINT (x y)` or
/// `POLYGON ((x y, ...), ...)` with Rust's shortest round-trip decimals.
///
/// Two admitted spellings denote the same geometry exactly when their
/// canonical spellings are equal, so semantic plan identity compares this form
/// while the plan itself retains the original text.
pub fn canonical_geometry_wkt(text: &str) -> Option<String> {
    let (family, rings) = WktCursor::new(text).geometry().ok()?;
    let ring = |ring: &Vec<(f64, f64)>| {
        ring.iter()
            .map(|(x, y)| format!("{x} {y}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    Some(match family {
        Family::Point => format!("POINT ({})", ring(&rings[0])),
        _ => format!(
            "POLYGON ({})",
            rings
                .iter()
                .map(|r| format!("({})", ring(r)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    })
}

/// The XY bounding box `[xmin, ymin, xmax, ymax]` of an admitted WKT literal,
/// over exactly the binary64 coordinates [`canonical_geometry_wkt`] denotes.
/// A polygon's holes lie inside its exterior ring, so every ring is included
/// only for simplicity; the box is the same.
pub fn geometry_wkt_envelope(text: &str) -> Option<[f64; 4]> {
    let (_, rings) = WktCursor::new(text).geometry().ok()?;
    let mut coordinates = rings.iter().flatten();
    let &(x, y) = coordinates.next()?;
    Some(coordinates.fold([x, y, x, y], |[x0, y0, x1, y1], &(x, y)| {
        [x0.min(x), y0.min(y), x1.max(x), y1.max(y)]
    }))
}

const WKT_SYNTAX: &str = "malformed WKT: expected parenthesized XY coordinates";
const WKT_TRAILING: &str = "malformed WKT: unexpected text after the geometry";

type WktRing = Vec<(f64, f64)>;

struct WktCursor<'a> {
    text: &'a str,
    offset: usize,
}

impl<'a> WktCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, offset: 0 }
    }

    /// The family and coordinates; a Point is one one-coordinate ring.
    fn geometry(mut self) -> Result<(Family, Vec<WktRing>), &'static str> {
        self.whitespace();
        let family = if self.keyword("POINT").is_some() {
            Family::Point
        } else if self.keyword("POLYGON").is_some() {
            Family::Polygon
        } else {
            return Err("only nonempty XY POINT and POLYGON WKT is admitted");
        };
        self.whitespace();
        self.byte(b'(').ok_or(WKT_SYNTAX)?;
        if family == Family::Point {
            self.whitespace();
            let point = self.coordinate()?;
            self.whitespace();
            self.byte(b')').ok_or(WKT_SYNTAX)?;
            self.whitespace();
            return (self.offset == self.text.len())
                .then(|| (family, vec![vec![point]]))
                .ok_or(WKT_TRAILING);
        }
        let mut rings = vec![];
        loop {
            self.whitespace();
            rings.push(self.ring()?);
            self.whitespace();
            if self.consume(b',') {
                continue;
            }
            self.byte(b')').ok_or(WKT_SYNTAX)?;
            self.whitespace();
            return (self.offset == self.text.len())
                .then_some((family, rings))
                .ok_or(WKT_TRAILING);
        }
    }

    fn ring(&mut self) -> Result<WktRing, &'static str> {
        self.byte(b'(').ok_or(WKT_SYNTAX)?;
        self.whitespace();
        let mut ring = vec![self.coordinate()?];
        loop {
            self.whitespace();
            if !self.consume(b',') {
                break;
            }
            self.whitespace();
            ring.push(self.coordinate()?);
        }
        self.whitespace();
        self.byte(b')').ok_or(WKT_SYNTAX)?;
        if ring.len() < 4 {
            return Err("a POLYGON ring needs at least four points");
        }
        (ring.first() == ring.last())
            .then_some(ring)
            .ok_or("a POLYGON ring must be closed")
    }

    fn coordinate(&mut self) -> Result<(f64, f64), &'static str> {
        let x = self.number()?;
        let start = self.offset;
        self.whitespace();
        (self.offset > start).then_some(()).ok_or(WKT_SYNTAX)?;
        let y = self.number()?;
        Ok((x, y))
    }

    fn number(&mut self) -> Result<f64, &'static str> {
        self.number_text()
            .ok_or(WKT_SYNTAX)?
            .ok_or("WKT ordinates must be finite and must not underflow to zero")
    }

    /// `None` is malformed spelling; `Some(None)` is a well-formed number
    /// outside finite, non-underflowing float8.
    fn number_text(&mut self) -> Option<Option<f64>> {
        let bytes = self.text.as_bytes();
        let start = self.offset;
        if bytes.get(self.offset) == Some(&b'-') {
            self.offset += 1;
        }
        let integer = self.digits();
        let has_decimal = self.consume(b'.');
        let fraction = if has_decimal { self.digits() } else { 0 };
        if integer + fraction == 0 {
            self.offset = start;
            return None;
        }
        if bytes
            .get(self.offset)
            .is_some_and(|b| matches!(b, b'e' | b'E'))
        {
            if has_decimal && fraction == 0 {
                self.offset = start;
                return None;
            }
            self.offset += 1;
            if bytes
                .get(self.offset)
                .is_some_and(|b| matches!(b, b'+' | b'-'))
            {
                self.offset += 1;
            }
            if self.digits() == 0 {
                self.offset = start;
                return None;
            }
        }
        let spelling = &self.text.as_bytes()[start..self.offset];
        let Ok(value) = self.text[start..self.offset].parse::<f64>() else {
            return Some(None);
        };
        let significand = spelling
            .split(|byte| matches!(byte, b'e' | b'E'))
            .next()
            .expect("number spelling always has a significand");
        let underflowed_nonzero =
            value == 0.0 && significand.iter().any(|byte| matches!(byte, b'1'..=b'9'));
        Some((value.is_finite() && !underflowed_nonzero).then_some(value))
    }

    fn digits(&mut self) -> usize {
        let start = self.offset;
        while self
            .text
            .as_bytes()
            .get(self.offset)
            .is_some_and(u8::is_ascii_digit)
        {
            self.offset += 1;
        }
        self.offset - start
    }

    fn whitespace(&mut self) {
        while self
            .text
            .as_bytes()
            .get(self.offset)
            .is_some_and(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.offset += 1;
        }
    }

    fn keyword(&mut self, keyword: &str) -> Option<()> {
        let end = self.offset.checked_add(keyword.len())?;
        let candidate = self.text.get(self.offset..end)?;
        candidate.eq_ignore_ascii_case(keyword).then(|| {
            self.offset = end;
        })
    }

    fn byte(&mut self, expected: u8) -> Option<()> {
        self.consume(expected).then_some(())
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.text.as_bytes().get(self.offset) == Some(&expected) {
            self.offset += 1;
            true
        } else {
            false
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum ExprKind {
    Field {
        reference: FieldRef,
    },
    Literal {
        value: Literal,
        value_type: ValueType,
    },
    Parameter {
        name: String,
    },
    Call {
        operation: String,
        arguments: Vec<ExprId>,
    },
    Unsupported {
        construct: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expression {
    pub id: ExprId,
    pub kind: ExprKind,
    #[serde(default)]
    pub presentation: Presentation,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadField {
    pub source: FieldId,
    pub output: FieldId,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedExpr {
    pub output: FieldId,
    pub name: String,
    pub expression: ExprId,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum AggregateKind {
    CountRows,
    CountValid {
        expression: ExprId,
    },
    Average {
        expression: ExprId,
    },
    /// ST_Collect over one grouped geometry expression.
    ///
    /// SQL frontends may normalize equivalent surface spellings such as
    /// `ST_Collect(ARRAY_AGG(geometry))` into this aggregate meaning. Arrays
    /// are therefore not leaked into the canonical scalar type system.
    CollectGeometry {
        expression: ExprId,
    },
    /// `ST_Union(geometry)`: the point-set union of a group's
    /// geometries. NULL inputs are ignored and a group with none present is
    /// NULL; all-EMPTY inputs give EMPTY of the highest geometry type among
    /// them; one nonempty polygon is returned unchanged.
    UnionGeometry {
        expression: ExprId,
    },
    /// PostgreSQL SUM: NULL inputs are ignored and an empty or all-NULL group
    /// sums to NULL.
    Sum {
        expression: ExprId,
    },
    /// PostgreSQL MIN/MAX under the profile's total orders (C collation for
    /// text, NaN above every other float8).
    Min {
        expression: ExprId,
    },
    Max {
        expression: ExprId,
    },
    Unsupported {
        operation: String,
    },
}
impl AggregateKind {
    /// The argument expression, if the aggregate has one.
    pub fn argument(&self) -> Option<ExprId> {
        match self {
            Self::CountValid { expression }
            | Self::Average { expression }
            | Self::CollectGeometry { expression }
            | Self::UnionGeometry { expression }
            | Self::Sum { expression }
            | Self::Min { expression }
            | Self::Max { expression } => Some(*expression),
            Self::CountRows | Self::Unsupported { .. } => None,
        }
    }
    pub(crate) fn argument_mut(&mut self) -> Option<&mut ExprId> {
        match self {
            Self::CountValid { expression }
            | Self::Average { expression }
            | Self::CollectGeometry { expression }
            | Self::UnionGeometry { expression }
            | Self::Sum { expression }
            | Self::Min { expression }
            | Self::Max { expression } => Some(expression),
            Self::CountRows | Self::Unsupported { .. } => None,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AggregateExpr {
    pub output: FieldId,
    pub name: String,
    pub aggregate: AggregateKind,
    #[serde(default)]
    pub distinct: bool,
    pub filter: Option<ExprId>,
    #[serde(default)]
    pub order: Vec<ExprId>,
}
/// A window function over each row's partition (and, for frame-reading
/// functions, its frame), PostgreSQL semantics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum WindowFunction {
    /// 1, 2, ... in partition order (ties in an unspecified order).
    RowNumber,
    /// 1 + the number of rows before the row's peer group.
    Rank,
    /// The number of peer groups up to and including the row's.
    DenseRank,
    /// (rank - 1) / (partition rows - 1), 0 for a one-row partition.
    PercentRank,
    /// Rows up to and including the row's peer group / partition rows.
    CumeDist,
    /// The 1-based bucket of `buckets` near-equal buckets in partition order.
    Ntile {
        buckets: ExprId,
    },
    /// The value `offset` rows before (Lag) or after (Lead) the row in
    /// partition order, or `default` (NULL when absent) past the partition.
    Lag {
        expression: ExprId,
        offset: u64,
        default: Option<ExprId>,
    },
    Lead {
        expression: ExprId,
        offset: u64,
        default: Option<ExprId>,
    },
    /// The value at the frame's first / last row; NULL over an empty frame.
    FirstValue {
        expression: ExprId,
    },
    LastValue {
        expression: ExprId,
    },
    /// An aggregate over the row's frame (no DISTINCT or FILTER).
    Aggregate {
        aggregate: AggregateKind,
    },
}
impl WindowFunction {
    /// Argument expressions, in order.
    pub fn arguments(&self) -> Vec<ExprId> {
        match self {
            Self::RowNumber | Self::Rank | Self::DenseRank | Self::PercentRank | Self::CumeDist => {
                vec![]
            }
            Self::Ntile { buckets } => vec![*buckets],
            Self::Lag {
                expression,
                default,
                ..
            }
            | Self::Lead {
                expression,
                default,
                ..
            } => std::iter::once(*expression).chain(*default).collect(),
            Self::FirstValue { expression } | Self::LastValue { expression } => vec![*expression],
            Self::Aggregate { aggregate } => aggregate.argument().into_iter().collect(),
        }
    }
    fn arguments_mut(&mut self) -> Vec<&mut ExprId> {
        match self {
            Self::RowNumber | Self::Rank | Self::DenseRank | Self::PercentRank | Self::CumeDist => {
                vec![]
            }
            Self::Ntile { buckets } => vec![buckets],
            Self::Lag {
                expression,
                default,
                ..
            }
            | Self::Lead {
                expression,
                default,
                ..
            } => std::iter::once(expression).chain(default).collect(),
            Self::FirstValue { expression } | Self::LastValue { expression } => vec![expression],
            Self::Aggregate { aggregate } => aggregate.argument_mut().into_iter().collect(),
        }
    }
}
/// Window frame unit: physical rows, the row's ORDER BY peers (RANGE), or
/// whole peer groups counted by their offsets (GROUPS).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameUnit {
    Rows,
    Range,
    /// Offsets count peer groups: `n PRECEDING` starts at the first row of
    /// the peer group `n` groups before the row's; CURRENT ROW is the row's
    /// peer group. Requires ORDER BY.
    Groups,
}
/// A frame bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "offset", deny_unknown_fields)]
pub enum FrameBound {
    UnboundedPreceding,
    Preceding(FrameOffset),
    CurrentRow,
    Following(FrameOffset),
    UnboundedFollowing,
}
/// The offset of a PRECEDING or FOLLOWING bound. ROWS and GROUPS offsets
/// are nonnegative bigints counting rows or peer groups. A RANGE offset is
/// a value of the type PostgreSQL's `in_range` support function for the
/// single ORDER BY key takes, subtracted from or added to the row's key
/// (without overflow: a bound past the key type's range includes every
/// row in that direction, except that a date or timestamp bound past the
/// timestamp range raises 22008 as PostgreSQL's datetime arithmetic does).
/// A RANGE offset may be negative or NaN: PostgreSQL's `in_range` raises
/// 22013 when it first compares two rows, so that error is the execution's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", deny_unknown_fields)]
pub enum FrameOffset {
    /// ROWS: rows; GROUPS: peer groups.
    Count(u64),
    /// RANGE over an int4 or int8 key.
    Integer(i64),
    /// RANGE over a Decimal key: `coefficient` × 10^`exponent`, the
    /// coefficient at most 38 digits.
    Numeric {
        #[serde(with = "coefficient_text")]
        coefficient: i128,
        exponent: i32,
    },
    /// RANGE over a float8 key: the float8's bits.
    Float64(u64),
    /// RANGE over a date, timestamp or interval key: a PostgreSQL interval.
    /// A date or timestamp key adds or subtracts it as PostgreSQL's
    /// timestamp +/- interval does; an interval key compares by its
    /// 30-day-month, 24-hour-day span.
    Interval(CalendarInterval),
}
/// A PostgreSQL `interval` value: whole months, days and microseconds, kept
/// apart because a month and a day have no fixed length on a calendar.
/// Timestamp arithmetic applies the months (clamping the day of month to
/// the target month's last day), then the days, then the microseconds.
/// Comparison and sign weigh a month as 30 days and a day as 24 hours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalendarInterval {
    pub months: i32,
    pub days: i32,
    pub micros: i64,
}
impl CalendarInterval {
    pub const MICROS_PER_DAY: i64 = 86_400_000_000;

    /// A day-time interval of `micros` microseconds.
    pub const fn from_micros(micros: i64) -> Self {
        Self {
            months: 0,
            days: 0,
            micros,
        }
    }

    /// PostgreSQL's `interval_cmp_value`: the span in microseconds with a
    /// month of 30 days and a day of 24 hours, which orders intervals and
    /// signs a RANGE offset.
    pub fn span(self) -> i128 {
        (i128::from(self.months) * 30 + i128::from(self.days)) * i128::from(Self::MICROS_PER_DAY)
            + i128::from(self.micros)
    }
}
/// A Decimal frame offset's coefficient as canonical base-10 text of at
/// most 38 digits, as `Literal::Decimal` carries one: JSON numbers do not
/// hold 128-bit integers.
mod coefficient_text {
    use serde::{de::Error, Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &i128, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(value)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i128, D::Error> {
        let text = String::deserialize(deserializer)?;
        match text.parse::<i128>() {
            Ok(value) if value.to_string() == text && value.unsigned_abs() < 10u128.pow(38) => {
                Ok(value)
            }
            _ => Err(D::Error::custom(
                "a Decimal frame offset coefficient is canonical base-10 text of at most 38 digits",
            )),
        }
    }
}
impl FrameOffset {
    /// Whether this is a RANGE offset PostgreSQL's `in_range` support for an
    /// ORDER BY key of type `key` takes.
    pub fn ranges_over(self, key: &DataType) -> bool {
        matches!(
            (key, self),
            (DataType::Int32 | DataType::Int64, Self::Integer(_))
                | (
                    DataType::Decimal { .. } | DataType::Numeric,
                    Self::Numeric { .. }
                )
                | (DataType::Float64, Self::Float64(_))
                | (
                    DataType::Date | DataType::Timestamp { .. } | DataType::Duration { .. },
                    Self::Interval(_)
                )
        )
    }
}
impl FrameBound {
    /// The bound's offset, for PRECEDING and FOLLOWING.
    pub fn offset(self) -> Option<FrameOffset> {
        match self {
            Self::Preceding(offset) | Self::Following(offset) => Some(offset),
            _ => None,
        }
    }
}
/// `unit BETWEEN start AND end`. PostgreSQL's default is RANGE BETWEEN
/// UNBOUNDED PRECEDING AND CURRENT ROW: with ORDER BY the frame ends at the
/// row's last peer, without it the frame is the whole partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowFrame {
    pub unit: FrameUnit,
    pub start: FrameBound,
    pub end: FrameBound,
}
impl Default for WindowFrame {
    fn default() -> Self {
        Self {
            unit: FrameUnit::Range,
            start: FrameBound::UnboundedPreceding,
            end: FrameBound::CurrentRow,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowExpr {
    pub output: FieldId,
    pub name: String,
    pub function: WindowFunction,
    pub frame: WindowFrame,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinKind {
    Inner,
    Left,
    Right,
    Full,
    Semi,
    Anti,
}
/// Distance interpretation requested by the relational KNN operation.
///
/// The current profile admits exact planar geometry distance only. `Spheroid`
/// keeps the relation vocabulary extensible without claiming geodesic support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KnnDistanceMode {
    Planar,
    Spheroid,
}
/// Per-query nearest selection over original target occurrences.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KnnSelection {
    FixedK(i64),
    /// Exact native binary64 minima below FLT_MAX; optional inclusive cutoff bits.
    /// NULL/EMPTY never matches; demanded unresolved distance is a capability gap.
    AllMinimum {
        max_distance: Option<u64>,
    },
}
impl KnnSelection {
    pub fn is_valid(self) -> bool {
        match self {
            Self::FixedK(k) => (1..=i64::from(i32::MAX)).contains(&k),
            Self::AllMinimum { max_distance } => max_distance.is_none_or(|bits| {
                let value = f64::from_bits(bits);
                value.is_finite() && value > 0.0
            }),
        }
    }
}
/// What a KNN join does with a pair whose planar distance is NULL: either
/// operand is NULL or EMPTY, or the distance is not below the binary32
/// maximum (`ST_Distance` and `<->` return NULL from `FLT_MAX` up).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KnnAbsent {
    /// A NULL-distance pair is never selected: a NULL or EMPTY query row
    /// emits nothing and each query row pairs with its k nearest
    /// present-distance targets (Apache Sedona's `ST_KNN`).
    Skip,
    /// PostgreSQL's `ORDER BY query <-> target LIMIT k`: a NULL distance sorts
    /// after every present one, so each query row pairs with min(k, right
    /// rows) target rows: its nearest present-distance targets, then
    /// NULL-distance targets while fewer than k are selected. Which of
    /// several NULL distances fills a place is unspecified.
    RankLast,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SortDirection {
    Ascending,
    Descending,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NullPlacement {
    First,
    Last,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SortExpr {
    pub expression: ExprId,
    pub direction: SortDirection,
    pub nulls: NullPlacement,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum RelationKind {
    /// Exactly one empty row, independent of external data.
    Unit,
    Read {
        input: String,
        fields: Vec<ReadField>,
    },
    Project {
        input: RelationId,
        expressions: Vec<NamedExpr>,
    },
    Filter {
        input: RelationId,
        condition: ExprId,
    },
    Join {
        left: RelationId,
        right: RelationId,
        join: JoinKind,
        condition: ExprId,
    },
    /// Per-left exact nearest-target pair selection. This is a row-producing
    /// relational operation, not a scalar Boolean predicate over a Cartesian
    /// join domain.
    KnnJoin {
        left: RelationId,
        right: RelationId,
        query: ExprId,
        target: ExprId,
        selection: KnnSelection,
        distance: KnnDistanceMode,
        absent: KnnAbsent,
    },
    Aggregate {
        input: RelationId,
        keys: Vec<NamedExpr>,
        aggregates: Vec<AggregateExpr>,
    },
    Sort {
        input: RelationId,
        keys: Vec<SortExpr>,
    },
    /// Every input row, its fields followed by one field per window
    /// function, evaluated over the row's partition (rows with equal
    /// `partition` values, NULLs together) in `order`. Output row order is
    /// unspecified; rows are neither added nor removed.
    Window {
        input: RelationId,
        partition: Vec<ExprId>,
        order: Vec<SortExpr>,
        functions: Vec<WindowExpr>,
    },
    Limit {
        input: RelationId,
        count: u64,
    },
    /// SQL scalar-subquery cardinality: zero rows become one NULL row, one row
    /// preserves its value, and multiple rows raise a cardinality error.
    Scalarize {
        input: RelationId,
    },
    Unsupported {
        construct: String,
    },
}
impl RelationKind {
    /// The relations this one reads, in operand order.
    pub fn inputs(&self) -> Vec<RelationId> {
        match self {
            Self::Unit | Self::Read { .. } | Self::Unsupported { .. } => vec![],
            Self::Project { input, .. }
            | Self::Filter { input, .. }
            | Self::Aggregate { input, .. }
            | Self::Sort { input, .. }
            | Self::Window { input, .. }
            | Self::Limit { input, .. }
            | Self::Scalarize { input } => vec![*input],
            Self::Join { left, right, .. } | Self::KnnJoin { left, right, .. } => {
                vec![*left, *right]
            }
        }
    }
    /// The input relation slots, for rewrites that redirect them.
    pub fn inputs_mut(&mut self) -> Vec<&mut RelationId> {
        match self {
            Self::Unit | Self::Read { .. } | Self::Unsupported { .. } => vec![],
            Self::Project { input, .. }
            | Self::Filter { input, .. }
            | Self::Aggregate { input, .. }
            | Self::Sort { input, .. }
            | Self::Window { input, .. }
            | Self::Limit { input, .. }
            | Self::Scalarize { input } => vec![input],
            Self::Join { left, right, .. } | Self::KnnJoin { left, right, .. } => {
                vec![left, right]
            }
        }
    }
    /// Every expression this relation evaluates directly (not their
    /// arguments), in declaration order.
    pub fn expressions(&self) -> Vec<ExprId> {
        match self {
            Self::Unit
            | Self::Read { .. }
            | Self::Limit { .. }
            | Self::Scalarize { .. }
            | Self::Unsupported { .. } => vec![],
            Self::Project { expressions, .. } => expressions.iter().map(|e| e.expression).collect(),
            Self::Filter { condition, .. } | Self::Join { condition, .. } => vec![*condition],
            Self::KnnJoin { query, target, .. } => vec![*query, *target],
            Self::Aggregate {
                keys, aggregates, ..
            } => keys
                .iter()
                .map(|key| key.expression)
                .chain(aggregates.iter().flat_map(|a| {
                    a.order
                        .iter()
                        .copied()
                        .chain(a.filter)
                        .chain(a.aggregate.argument())
                }))
                .collect(),
            Self::Sort { keys, .. } => keys.iter().map(|key| key.expression).collect(),
            Self::Window {
                partition,
                order,
                functions,
                ..
            } => partition
                .iter()
                .copied()
                .chain(order.iter().map(|key| key.expression))
                .chain(functions.iter().flat_map(|f| f.function.arguments()))
                .collect(),
        }
    }
    /// The expression slots this relation evaluates directly, in declaration order.
    pub(crate) fn expressions_mut(&mut self) -> Vec<&mut ExprId> {
        match self {
            Self::Unit
            | Self::Read { .. }
            | Self::Limit { .. }
            | Self::Scalarize { .. }
            | Self::Unsupported { .. } => vec![],
            Self::Project { expressions, .. } => {
                expressions.iter_mut().map(|e| &mut e.expression).collect()
            }
            Self::Filter { condition, .. } | Self::Join { condition, .. } => vec![condition],
            Self::KnnJoin { query, target, .. } => vec![query, target],
            Self::Aggregate {
                keys, aggregates, ..
            } => keys
                .iter_mut()
                .map(|key| &mut key.expression)
                .chain(aggregates.iter_mut().flat_map(|a| {
                    a.order
                        .iter_mut()
                        .chain(&mut a.filter)
                        .chain(a.aggregate.argument_mut())
                }))
                .collect(),
            Self::Sort { keys, .. } => keys.iter_mut().map(|key| &mut key.expression).collect(),
            Self::Window {
                partition,
                order,
                functions,
                ..
            } => partition
                .iter_mut()
                .chain(order.iter_mut().map(|key| &mut key.expression))
                .chain(
                    functions
                        .iter_mut()
                        .flat_map(|f| f.function.arguments_mut()),
                )
                .collect(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relation {
    pub id: RelationId,
    pub kind: RelationKind,
    /// Exported fields cannot supply planning-literal evidence across this
    /// boundary. Valid only on Project, Aggregate, Sort and Limit. This does
    /// not require materialization or change runtime values or cardinality.
    pub literal_boundary: bool,
    #[serde(default)]
    pub presentation: Presentation,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Left,
    Right,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum PairPolicy {
    ScalarScalar,
    Positional,
    ScalarBroadcast { scalar: Side },
    SingletonBroadcast { singleton: Side },
    External { pairing: String },
    Declarative { policy: String, version: u32 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NullConversion {
    Preserve,
    False,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Root {
    Relation {
        relation: RelationId,
    },
    Evaluate {
        left: Option<RelationId>,
        right: Option<RelationId>,
        expression: ExprId,
        policy: PairPolicy,
        nulls: NullConversion,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormalizedPlan {
    pub schema_digest: crate::ContentDigest,
    pub relations: Vec<Relation>,
    pub expressions: Vec<Expression>,
    pub root: Root,
}
impl NormalizedPlan {
    pub fn schema_digest() -> crate::ContentDigest {
        crate::plan_schema_digest()
    }
}
