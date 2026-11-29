// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Result, SqlCode, SqlDiagnostic};
use cugeo_geometry_plan::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlTable {
    pub schema: String,
    pub name: String,
    pub declaration: InputSchema,
    /// Exact qualified base SQL identity for every admitted source FieldId.
    /// Opaque fields have no entry. Geometry and numeric modifiers stay separate.
    pub source_types: BTreeMap<FieldId, SqlTypeKey>,
    /// SQL inheritance/RLS/view expansion must be resolved upstream. A base
    /// relation declaration promises these do not change the supplied rows.
    /// The adapter establishes base SQL types (no domains), declaring every
    /// geometry modifier explicitly in geometry_typmods.
    pub plain_relation: bool,
    /// Missing field means SQL typmod -1. Must match the canonical field declaration.
    #[serde(default)]
    pub geometry_typmods: BTreeMap<FieldId, GeometryTypmod>,
}

/// One semantic column discovered by an external relation source.
///
/// Physical encodings such as GeoParquet WKB remain the source adapter's
/// concern. Geometry columns are declared here with their decoded canonical
/// [`ValueType`], while an optional PostgreSQL typmod preserves the SQL-facing
/// family, axes, and SRID contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlColumnSchema {
    pub name: String,
    pub value_type: ValueType,
    #[serde(default)]
    pub geometry_typmod: Option<GeometryTypmod>,
}

impl SqlColumnSchema {
    pub fn new(name: impl Into<String>, value_type: ValueType) -> Self {
        Self {
            name: name.into(),
            value_type,
            geometry_typmod: None,
        }
    }

    pub fn with_geometry_typmod(mut self, typmod: GeometryTypmod) -> Self {
        self.geometry_typmod = Some(typmod);
        self
    }
}

/// A logical SQL relation backed by one embedding-owned source.
///
/// `input` is the stable key shared with the local-file catalog and execution
/// binding. `schema` and `name` are only its SQL namespace. Field identifiers
/// are assigned from source column ordinals when the relation is registered,
/// so a scanner can use the compiled projection without inventing a second
/// identity mapping.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlRelationSchema {
    pub schema: String,
    pub name: String,
    pub input: String,
    pub row_domain: String,
    pub columns: Vec<SqlColumnSchema>,
    /// Required identities keyed by exact source column name, independent of search_path.
    pub source_types: BTreeMap<String, SqlTypeKey>,
    #[serde(default)]
    pub active_geometry: Option<String>,
}

impl SqlRelationSchema {
    /// Construct an unvalidated source declaration with mandatory qualified base identities.
    /// Registration checks exact admitted-column name coverage before assigning FieldIds.
    pub fn new(
        schema: impl Into<String>,
        name: impl Into<String>,
        input: impl Into<String>,
        row_domain: impl Into<String>,
        columns: impl IntoIterator<Item = SqlColumnSchema>,
        source_types: BTreeMap<String, SqlTypeKey>,
    ) -> Self {
        Self {
            schema: schema.into(),
            name: name.into(),
            input: input.into(),
            row_domain: row_domain.into(),
            columns: columns.into_iter().collect(),
            source_types,
            active_geometry: None,
        }
    }

    pub fn with_active_geometry(mut self, column: impl Into<String>) -> Self {
        self.active_geometry = Some(column.into());
        self
    }

    fn into_table(self) -> Result<SqlTable> {
        let fail =
            |subject: &str, detail| SqlDiagnostic::new(SqlCode::Namespace, -1, subject, detail);
        if self.input.is_empty() || self.input.contains('\0') {
            return Err(fail(
                &self.name,
                "source input identity must be nonempty and contain no NUL",
            ));
        }
        if self.row_domain.is_empty() || self.row_domain.contains('\0') {
            return Err(fail(
                &self.name,
                "source row domain must be nonempty and contain no NUL",
            ));
        }
        if self.columns.len() > u32::MAX as usize {
            return Err(SqlDiagnostic::new(
                SqlCode::LimitExceeded,
                -1,
                &self.name,
                "source has more addressable columns than FieldId",
            ));
        }

        let by_name: BTreeMap<_, _> = self
            .columns
            .iter()
            .map(|c| (&c.name, &c.value_type))
            .collect();
        if self
            .source_types
            .keys()
            .any(|name| !by_name.contains_key(name))
            || by_name.iter().any(|(name, ty)| {
                admitted_source_type(&ty.data) != self.source_types.contains_key(*name)
            })
        {
            return Err(fail(
                &self.name,
                "source type identities must cover exactly the admitted column names",
            ));
        }
        let mut source_types = BTreeMap::new();
        let mut fields = Vec::with_capacity(self.columns.len());
        let mut geometry_typmods = BTreeMap::new();
        let mut active_geometry = None;
        for (ordinal, column) in self.columns.into_iter().enumerate() {
            let field = FieldId(ordinal as u32);
            if let Some(key) = self.source_types.get(&column.name) {
                source_types.insert(field, key.clone());
            }
            if self.active_geometry.as_deref() == Some(column.name.as_str())
                && active_geometry.replace(field).is_some()
            {
                return Err(fail(&self.name, "active geometry column name is ambiguous"));
            }
            if let Some(typmod) = column.geometry_typmod {
                geometry_typmods.insert(field, typmod);
            }
            fields.push(Field {
                id: field,
                name: column.name,
                value_type: column.value_type,
            });
        }
        if self.active_geometry.is_some() && active_geometry.is_none() {
            return Err(fail(
                &self.name,
                "active geometry column does not exist in the source schema",
            ));
        }

        Ok(SqlTable {
            schema: self.schema,
            name: self.name,
            declaration: InputSchema {
                name: self.input,
                fields,
                shape: Shape::Relation,
                row_domain: self.row_domain,
                active_geometry,
                host: None,
            },
            plain_relation: true,
            source_types,
            geometry_typmods,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlMeaning {
    Intersects,
    Contains,
    Within,
    Covers,
    CoveredBy,
    DWithin,
    /// Row-producing per-left nearest-target selection. This meaning is
    /// recognized only in an explicit JOIN ON clause and is never lowered as
    /// a scalar Boolean expression.
    Knn,
    Distance,
    DistanceSphere,
    X,
    Y,
    MakeLine,
    Length,
    Intersection,
    Area,
    ConvexHull,
    IsEmpty,
    Centroid,
    Envelope,
    Boundary,
    Buffer,
    NPoints,
    GeometryType,
    StGeometryType,
    AsText,
    AsEwkt,
    XMin,
    YMin,
    XMax,
    YMax,
    Srid,
    AsBinary,
    AsEwkb,
    Touches,
    Equals,
    Difference,
    Union,
    SymDifference,
    MakeValid,
    Floor,
    /// `pg_catalog.replace(text, text, text)`.
    Replace,
    Extract,
    DatePart,
    Collect,
    GeomFromWkb,
    GeomFromText,
    /// `ST_MakeEnvelope`, `ST_MakePoint`/`ST_Point` and `ST_SetSRID` lower to
    /// catalog constructors; Normalize folds representable all-literal coordinate
    /// constructors and normalized-zero labeling of WKT to WKT. Strict
    /// all-literal NULL calls fold to typed NULL; other labeling calls remain.
    MakeEnvelope,
    MakePoint,
    SetSrid,
    Transform,
    CollectionExtract,
    UnaryUnion,
    Count,
    Average,
    Sum,
    Min,
    Max,
    /// `bool_and` and its standard spelling `every`; `bool_or`. They lower to
    /// MIN and MAX over Boolean, whose order puts FALSE before TRUE.
    BoolAnd,
    BoolOr,
    ArrayAgg,
    /// Window-only functions (PostgreSQL 17 pg_catalog); they require OVER.
    RowNumber,
    Rank,
    DenseRank,
    PercentRank,
    CumeDist,
    Ntile,
    Lag,
    Lead,
    FirstValue,
    LastValue,
    DateTrunc,
    Equality,
    LessThan,
    Addition,
    Subtraction,
    Division,
    Modulo,
    Multiplication,
    /// `pg_catalog.||` over two text operands (textcat).
    TextConcat,
    Unsupported,
}
impl SqlMeaning {
    pub fn operation(self) -> Option<cugeo_geometry_plan::catalog::Operation> {
        use cugeo_geometry_plan::catalog::Operation as Op;
        Some(match self {
            Self::Transform => Op::Transform,
            Self::CollectionExtract => Op::CollectionExtract,
            Self::UnaryUnion => Op::UnaryUnion,
            Self::Intersects => Op::Intersects,
            Self::Contains => Op::Contains,
            Self::Within => Op::Within,
            Self::Covers => Op::Covers,
            Self::CoveredBy => Op::CoveredBy,
            Self::DWithin => Op::DWithin,
            Self::Distance => Op::Distance,
            Self::DistanceSphere => Op::DistanceSphere,
            Self::X => Op::X,
            Self::Y => Op::Y,
            Self::MakeLine => Op::MakeLine,
            Self::Length => Op::Length,
            Self::Intersection => Op::Intersection,
            Self::Area => Op::Area,
            Self::ConvexHull => Op::ConvexHull,
            Self::IsEmpty => Op::IsEmpty,
            Self::Centroid => Op::Centroid,
            Self::Envelope => Op::Envelope,
            Self::Boundary => Op::Boundary,
            Self::Buffer => Op::Buffer,
            Self::NPoints => Op::NPoints,
            Self::GeometryType => Op::GeometryType,
            Self::StGeometryType => Op::StGeometryType,
            Self::AsText => Op::AsText,
            Self::AsEwkt => Op::AsEwkt,
            Self::XMin => Op::XMin,
            Self::YMin => Op::YMin,
            Self::XMax => Op::XMax,
            Self::YMax => Op::YMax,
            Self::Srid => Op::Srid,
            Self::AsBinary => Op::AsBinary,
            Self::AsEwkb => Op::AsEwkb,
            Self::Touches => Op::Touches,
            Self::Equals => Op::Equals,
            Self::Difference => Op::Difference,
            Self::Union => Op::Union,
            Self::SymDifference => Op::SymDifference,
            Self::MakeValid => Op::MakeValid,
            Self::Floor => Op::Floor,
            Self::Replace => Op::Replace,
            Self::TextConcat => Op::TextConcat,
            Self::Extract => Op::Extract,
            Self::DatePart => Op::DatePart,
            _ => return None,
        })
    }
    pub fn sql_name(self) -> Option<&'static str> {
        Some(match self {
            Self::Intersects => "st_intersects",
            Self::Contains => "st_contains",
            Self::Within => "st_within",
            Self::Covers => "st_covers",
            Self::CoveredBy => "st_coveredby",
            Self::DWithin => "st_dwithin",
            Self::Knn => "st_knn",
            Self::Distance => "st_distance",
            Self::DistanceSphere => "st_distancesphere",
            Self::X => "st_x",
            Self::Y => "st_y",
            Self::MakeLine => "st_makeline",
            Self::Length => "st_length",
            Self::Intersection => "st_intersection",
            Self::Area => "st_area",
            Self::ConvexHull => "st_convexhull",
            Self::IsEmpty => "st_isempty",
            Self::Centroid => "st_centroid",
            Self::Envelope => "st_envelope",
            Self::Boundary => "st_boundary",
            Self::Buffer => "st_buffer",
            Self::NPoints => "st_npoints",
            Self::GeometryType => "geometrytype",
            Self::StGeometryType => "st_geometrytype",
            Self::AsText => "st_astext",
            Self::AsEwkt => "st_asewkt",
            Self::XMin => "st_xmin",
            Self::YMin => "st_ymin",
            Self::XMax => "st_xmax",
            Self::YMax => "st_ymax",
            Self::Srid => "st_srid",
            Self::AsBinary => "st_asbinary",
            Self::AsEwkb => "st_asewkb",
            Self::Touches => "st_touches",
            Self::Equals => "st_equals",
            Self::Difference => "st_difference",
            Self::Union => "st_union",
            Self::SymDifference => "st_symdifference",
            Self::MakeValid => "st_makevalid",
            Self::Floor => "floor",
            Self::Replace => "replace",
            Self::Extract => "extract",
            Self::DatePart => "date_part",
            Self::Collect => "st_collect",
            Self::GeomFromWkb => "st_geomfromwkb",
            Self::GeomFromText => "st_geomfromtext",
            Self::MakeEnvelope => "st_makeenvelope",
            Self::MakePoint => "st_makepoint",
            Self::SetSrid => "st_setsrid",
            Self::Transform => "st_transform",
            Self::CollectionExtract => "st_collectionextract",
            Self::UnaryUnion => "st_unaryunion",
            _ => return None,
        })
    }
}
/// A normalized `geometry` or `geography` type modifier supplied by the host catalog.
/// SRID identifies that database's stored-SRID registry, never an inferred EPSG CRS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryTypmod {
    /// None denotes Geometry (all supported families).
    pub family: Option<Family>,
    pub axes: Axes,
    /// Zero leaves stored SRID unconstrained; positive values constrain it.
    pub srid: u32,
}
impl GeometryTypmod {
    pub fn postgres_typmod(&self) -> i32 {
        let family = match self.family {
            None => 0,
            Some(Family::Point) => 1,
            Some(Family::LineString) => 2,
            Some(Family::Polygon) => 3,
            Some(Family::MultiPoint) => 4,
            Some(Family::MultiLineString) => 5,
            Some(Family::MultiPolygon) => 6,
            Some(Family::GeometryCollection) => 7,
        };
        let dimensions = match self.axes {
            Axes::XY => 0,
            Axes::XYZ => 2,
            Axes::XYM => 1,
            Axes::XYZM => 3,
        };
        ((self.srid << 8) | (family << 2) | dimensions) as i32
    }
    pub fn value_type(&self, nullable: bool) -> ValueType {
        let mut geometry =
            GeometryType::planar(self.family.map(|f| [f].into()).unwrap_or_else(Family::all));
        geometry.axes = [self.axes].into();
        geometry.properties[0].value = if self.srid == 0 {
            PropertyState::Unknown
        } else {
            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                producer: "postgis:srid".into(),
                identity: self.srid.to_string(),
            })))
        };
        ValueType {
            data: DataType::Geometry(geometry),
            nullable,
        }
    }
    /// Whether this normalized modifier's SRID, family, axes and CRS match
    /// `ty`. A zero SRID requires unknown CRS; reserved SRIDs are not typmods.
    pub fn agrees_with(&self, ty: &ValueType) -> bool {
        if self.srid > 998_999 {
            return false;
        }
        let g = match &ty.data {
            DataType::Geometry(g) | DataType::Geography(g) => g,
            _ => return false,
        };
        let DataType::Geometry(expected) = self.value_type(ty.nullable).data else {
            unreachable!()
        };
        g.families == expected.families
            && g.axes == expected.axes
            && g.properties
                .iter()
                .find(|p| p.id == "spatial:crs")
                .map(|p| &p.value)
                == expected
                    .properties
                    .iter()
                    .find(|p| p.id == "spatial:crs")
                    .map(|p| &p.value)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlSymbol {
    pub schema: String,
    pub name: String,
    pub operator: bool,
    pub meaning: SqlMeaning,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlTypeMeaning {
    Int32,
    Int64,
    Float64,
    Boolean,
    Text,
    /// Source and declared-parameter bytea identity; casts remain unadmitted.
    Binary,
    Geometry,
    Geography,
    /// Unconstrained `numeric`: exact decimal constants and an identity over
    /// declared Decimal values.
    Numeric,
    /// `timestamp` without time zone.
    Timestamp,
    /// `date`: a calendar day.
    Date,
    /// Day-time `interval` constants.
    Interval,
    Unsupported,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlTypeSymbol {
    pub schema: String,
    pub name: String,
    pub meaning: SqlTypeMeaning,
}

/// A qualified base-type symbol in SqlCatalog::types, without modifiers or OIDs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlTypeKey {
    pub schema: String,
    pub name: String,
}
impl SqlTypeKey {
    pub fn new(schema: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            schema: schema.into(),
            name: name.into(),
        }
    }
}

/// Explicit source-adapter mapping for canonical columns. Compilation never invokes it.
/// Text chooses text or varchar; geometry names the adapter's qualified geometry symbol.
pub struct SqlSourceProfile {
    pub text: SqlTypeKey,
    pub geometry: SqlTypeKey,
}
impl SqlSourceProfile {
    pub fn columns(&self, columns: &[SqlColumnSchema]) -> BTreeMap<String, SqlTypeKey> {
        columns
            .iter()
            .filter_map(|column| {
                self.identity(&column.value_type)
                    .map(|key| (column.name.clone(), key))
            })
            .collect()
    }
    pub fn fields(&self, fields: &[Field]) -> BTreeMap<FieldId, SqlTypeKey> {
        fields
            .iter()
            .filter_map(|field| self.identity(&field.value_type).map(|key| (field.id, key)))
            .collect()
    }
    /// Geography needs an explicit qualified source key; this planar profile
    /// supplies none. Opaque values have no admitted source identity.
    pub fn identity(&self, value_type: &ValueType) -> Option<SqlTypeKey> {
        let name = match &value_type.data {
            DataType::Boolean => "bool",
            DataType::Int32 => "int4",
            DataType::Int64 => "int8",
            DataType::Float64 => "float8",
            DataType::Binary => "bytea",
            DataType::Text { .. } => return Some(self.text.clone()),
            DataType::Decimal { .. } | DataType::Numeric => "numeric",
            DataType::Timestamp { .. } => "timestamp",
            DataType::Date => "date",
            DataType::Duration { .. } => "interval",
            DataType::Geometry(_) => return Some(self.geometry.clone()),
            DataType::Opaque { .. } | DataType::Geography(_) => return None,
        };
        Some(SqlTypeKey::new("pg_catalog", name))
    }
}

fn admitted_source_type(data: &DataType) -> bool {
    !matches!(data, DataType::Opaque { .. })
}

fn source_meaning_agrees(meaning: SqlTypeMeaning, data: &DataType) -> bool {
    matches!(
        (meaning, data),
        (SqlTypeMeaning::Boolean, DataType::Boolean)
            | (SqlTypeMeaning::Int32, DataType::Int32)
            | (SqlTypeMeaning::Int64, DataType::Int64)
            | (SqlTypeMeaning::Float64, DataType::Float64)
            | (SqlTypeMeaning::Binary, DataType::Binary)
            | (SqlTypeMeaning::Text, DataType::Text { .. })
            | (
                SqlTypeMeaning::Numeric,
                DataType::Decimal { .. } | DataType::Numeric
            )
            | (SqlTypeMeaning::Timestamp, DataType::Timestamp { .. })
            | (SqlTypeMeaning::Date, DataType::Date)
            | (SqlTypeMeaning::Interval, DataType::Duration { .. })
            | (SqlTypeMeaning::Geometry, DataType::Geometry(_))
            | (SqlTypeMeaning::Geography, DataType::Geography(_))
    )
}
/// Immutable namespace snapshot. It must contain every relevant same-name
/// overload in the effective search path. Unknown overload families fail closed.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlCatalog {
    pub version: String,
    pub search_path: Vec<String>,
    pub tables: Vec<SqlTable>,
    pub symbols: Vec<SqlSymbol>,
    pub types: Vec<SqlTypeSymbol>,
    pub parameters: BTreeMap<u32, ValueType>,
    /// Required qualified identities for exactly the declared parameter numbers.
    /// Inferred first-use types belong only to compilation's canonical snapshot.
    pub parameter_types: BTreeMap<u32, SqlTypeKey>,
    pub semantics: SemanticEnvironment,
}
impl Default for SqlCatalog {
    fn default() -> Self {
        Self {
            version: "postgresql17-postgis3.6.4:10".into(),
            search_path: vec!["pg_catalog".into(), "public".into()],
            tables: vec![],
            symbols: [
                SqlMeaning::Contains,
                SqlMeaning::Within,
                SqlMeaning::Covers,
                SqlMeaning::CoveredBy,
                SqlMeaning::DWithin,
                SqlMeaning::Knn,
                SqlMeaning::Distance,
                SqlMeaning::DistanceSphere,
                SqlMeaning::X,
                SqlMeaning::Y,
                SqlMeaning::MakeLine,
                SqlMeaning::Length,
                SqlMeaning::Intersection,
                SqlMeaning::Area,
                SqlMeaning::ConvexHull,
                SqlMeaning::IsEmpty,
                SqlMeaning::Centroid,
                SqlMeaning::Envelope,
                SqlMeaning::Boundary,
                SqlMeaning::Buffer,
                SqlMeaning::NPoints,
                SqlMeaning::GeometryType,
                SqlMeaning::StGeometryType,
                SqlMeaning::AsText,
                SqlMeaning::AsEwkt,
                SqlMeaning::XMin,
                SqlMeaning::YMin,
                SqlMeaning::XMax,
                SqlMeaning::YMax,
                SqlMeaning::Srid,
                SqlMeaning::AsBinary,
                SqlMeaning::AsEwkb,
                SqlMeaning::Touches,
                SqlMeaning::Equals,
                SqlMeaning::Difference,
                SqlMeaning::Union,
                SqlMeaning::SymDifference,
                SqlMeaning::MakeValid,
                SqlMeaning::Collect,
                SqlMeaning::GeomFromWkb,
                SqlMeaning::GeomFromText,
                SqlMeaning::MakeEnvelope,
                SqlMeaning::MakePoint,
                SqlMeaning::SetSrid,
                SqlMeaning::Transform,
                SqlMeaning::CollectionExtract,
                SqlMeaning::UnaryUnion,
            ]
            .into_iter()
            .map(|meaning| SqlSymbol {
                schema: "public".into(),
                name: meaning.sql_name().unwrap().into(),
                operator: false,
                meaning,
            })
            .chain(vec![
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "count".into(),
                    operator: false,
                    meaning: SqlMeaning::Count,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "avg".into(),
                    operator: false,
                    meaning: SqlMeaning::Average,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "array_agg".into(),
                    operator: false,
                    meaning: SqlMeaning::ArrayAgg,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "sum".into(),
                    operator: false,
                    meaning: SqlMeaning::Sum,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "min".into(),
                    operator: false,
                    meaning: SqlMeaning::Min,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "max".into(),
                    operator: false,
                    meaning: SqlMeaning::Max,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "bool_and".into(),
                    operator: false,
                    meaning: SqlMeaning::BoolAnd,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "every".into(),
                    operator: false,
                    meaning: SqlMeaning::BoolAnd,
                },
            ])
            .chain(
                [
                    ("row_number", SqlMeaning::RowNumber),
                    ("rank", SqlMeaning::Rank),
                    ("dense_rank", SqlMeaning::DenseRank),
                    ("percent_rank", SqlMeaning::PercentRank),
                    ("cume_dist", SqlMeaning::CumeDist),
                    ("ntile", SqlMeaning::Ntile),
                    ("lag", SqlMeaning::Lag),
                    ("lead", SqlMeaning::Lead),
                    ("first_value", SqlMeaning::FirstValue),
                    ("last_value", SqlMeaning::LastValue),
                ]
                .map(|(name, meaning)| SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: name.into(),
                    operator: false,
                    meaning,
                }),
            )
            .chain(vec![
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "bool_or".into(),
                    operator: false,
                    meaning: SqlMeaning::BoolOr,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "floor".into(),
                    operator: false,
                    meaning: SqlMeaning::Floor,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "replace".into(),
                    operator: false,
                    meaning: SqlMeaning::Replace,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "extract".into(),
                    operator: false,
                    meaning: SqlMeaning::Extract,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "date_part".into(),
                    operator: false,
                    meaning: SqlMeaning::DatePart,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "date_trunc".into(),
                    operator: false,
                    meaning: SqlMeaning::DateTrunc,
                },
                SqlSymbol {
                    schema: "public".into(),
                    name: "st_intersects".into(),
                    operator: false,
                    meaning: SqlMeaning::Intersects,
                },
                SqlSymbol {
                    schema: "public".into(),
                    name: "st_point".into(),
                    operator: false,
                    meaning: SqlMeaning::MakePoint,
                },
                SqlSymbol {
                    schema: "public".into(),
                    name: "<->".into(),
                    operator: true,
                    meaning: SqlMeaning::Distance,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "=".into(),
                    operator: true,
                    meaning: SqlMeaning::Equality,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "<>".into(),
                    operator: true,
                    meaning: SqlMeaning::Equality,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "<".into(),
                    operator: true,
                    meaning: SqlMeaning::LessThan,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: ">".into(),
                    operator: true,
                    meaning: SqlMeaning::LessThan,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "<=".into(),
                    operator: true,
                    meaning: SqlMeaning::LessThan,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: ">=".into(),
                    operator: true,
                    meaning: SqlMeaning::LessThan,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "+".into(),
                    operator: true,
                    meaning: SqlMeaning::Addition,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "-".into(),
                    operator: true,
                    meaning: SqlMeaning::Subtraction,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "/".into(),
                    operator: true,
                    meaning: SqlMeaning::Division,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "%".into(),
                    operator: true,
                    meaning: SqlMeaning::Modulo,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "*".into(),
                    operator: true,
                    meaning: SqlMeaning::Multiplication,
                },
                SqlSymbol {
                    schema: "pg_catalog".into(),
                    name: "||".into(),
                    operator: true,
                    meaning: SqlMeaning::TextConcat,
                },
            ])
            .collect(),
            types: vec![
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "float8".into(),
                    meaning: SqlTypeMeaning::Float64,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "int4".into(),
                    meaning: SqlTypeMeaning::Int32,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "int8".into(),
                    meaning: SqlTypeMeaning::Int64,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "bool".into(),
                    meaning: SqlTypeMeaning::Boolean,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "text".into(),
                    meaning: SqlTypeMeaning::Text,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "bytea".into(),
                    meaning: SqlTypeMeaning::Binary,
                },
                SqlTypeSymbol {
                    schema: "public".into(),
                    name: "geometry".into(),
                    meaning: SqlTypeMeaning::Geometry,
                },
                SqlTypeSymbol {
                    schema: "public".into(),
                    name: "geography".into(),
                    meaning: SqlTypeMeaning::Geography,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "numeric".into(),
                    meaning: SqlTypeMeaning::Numeric,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "timestamp".into(),
                    meaning: SqlTypeMeaning::Timestamp,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "interval".into(),
                    meaning: SqlTypeMeaning::Interval,
                },
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "date".into(),
                    meaning: SqlTypeMeaning::Date,
                },
                // `varchar` / `character varying` compares and orders as
                // text; a length modifier is a cast-time check (frontend).
                SqlTypeSymbol {
                    schema: "pg_catalog".into(),
                    name: "varchar".into(),
                    meaning: SqlTypeMeaning::Text,
                },
            ],
            parameters: BTreeMap::new(),
            parameter_types: BTreeMap::new(),
            semantics: SemanticEnvironment::default(),
        }
    }
}
impl SqlCatalog {
    /// Add embedding-discovered relation schemas atomically.
    ///
    /// SQL names and canonical input identities must remain unique across the
    /// resulting catalog. Qualified source types must resolve to compatible symbols.
    ///
    /// # Errors
    /// Returns a `Namespace` diagnostic for malformed or conflicting relation,
    /// column, type or symbol declarations; leaves the catalog unchanged.
    pub fn register_relations(
        &mut self,
        relations: impl IntoIterator<Item = SqlRelationSchema>,
    ) -> std::result::Result<(), SqlDiagnostic> {
        let mut candidate = self.clone();
        for relation in relations {
            candidate.tables.push(relation.into_table()?);
        }
        candidate.validate()?;
        *self = candidate;
        Ok(())
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let fail = |detail| SqlDiagnostic::new(SqlCode::Namespace, -1, "catalog", detail);
        if self.search_path.is_empty()
            || self
                .search_path
                .iter()
                .any(|s| s.is_empty() || s.contains('\0'))
        {
            return Err(fail("explicit effective search path required"));
        }
        let valid_name = |n: &str| !n.is_empty() && n.len() <= 63 && !n.contains('\0');
        let mut symbols = BTreeSet::new();
        for symbol in &self.symbols {
            if !valid_name(&symbol.schema)
                || !valid_name(&symbol.name)
                || !symbols.insert((
                    &symbol.schema,
                    &symbol.name,
                    symbol.operator,
                    format!("{:?}", symbol.meaning),
                ))
            {
                return Err(fail("invalid/duplicate SQL symbol declaration"));
            }
            let valid = match symbol.meaning {
                SqlMeaning::Count | SqlMeaning::Average | SqlMeaning::ArrayAgg => {
                    symbol.schema == "pg_catalog"
                        && symbol.name
                            == if symbol.meaning == SqlMeaning::Count {
                                "count"
                            } else if symbol.meaning == SqlMeaning::ArrayAgg {
                                "array_agg"
                            } else {
                                "avg"
                            }
                        && !symbol.operator
                }
                SqlMeaning::DateTrunc => {
                    symbol.schema == "pg_catalog" && symbol.name == "date_trunc" && !symbol.operator
                }
                SqlMeaning::BoolAnd | SqlMeaning::BoolOr => {
                    symbol.schema == "pg_catalog"
                        && if symbol.meaning == SqlMeaning::BoolAnd {
                            ["bool_and", "every"].contains(&symbol.name.as_str())
                        } else {
                            symbol.name == "bool_or"
                        }
                        && !symbol.operator
                }
                SqlMeaning::Sum | SqlMeaning::Min | SqlMeaning::Max => {
                    symbol.schema == "pg_catalog"
                        && symbol.name
                            == match symbol.meaning {
                                SqlMeaning::Sum => "sum",
                                SqlMeaning::Min => "min",
                                _ => "max",
                            }
                        && !symbol.operator
                }
                SqlMeaning::Equality => {
                    symbol.schema == "pg_catalog"
                        && ["=", "<>"].contains(&symbol.name.as_str())
                        && symbol.operator
                }
                SqlMeaning::LessThan => {
                    symbol.schema == "pg_catalog"
                        && ["<", ">", "<=", ">="].contains(&symbol.name.as_str())
                        && symbol.operator
                }
                SqlMeaning::Addition => {
                    symbol.schema == "pg_catalog" && symbol.name == "+" && symbol.operator
                }
                SqlMeaning::Subtraction => {
                    symbol.schema == "pg_catalog" && symbol.name == "-" && symbol.operator
                }
                SqlMeaning::Division => {
                    symbol.schema == "pg_catalog" && symbol.name == "/" && symbol.operator
                }
                SqlMeaning::Modulo => {
                    symbol.schema == "pg_catalog" && symbol.name == "%" && symbol.operator
                }
                SqlMeaning::Multiplication => {
                    symbol.schema == "pg_catalog" && symbol.name == "*" && symbol.operator
                }
                SqlMeaning::TextConcat => {
                    symbol.schema == "pg_catalog" && symbol.name == "||" && symbol.operator
                }
                SqlMeaning::Replace => {
                    symbol.schema == "pg_catalog" && symbol.name == "replace" && !symbol.operator
                }
                SqlMeaning::RowNumber
                | SqlMeaning::Rank
                | SqlMeaning::DenseRank
                | SqlMeaning::PercentRank
                | SqlMeaning::CumeDist
                | SqlMeaning::Ntile
                | SqlMeaning::Lag
                | SqlMeaning::Lead
                | SqlMeaning::FirstValue
                | SqlMeaning::LastValue => {
                    symbol.schema == "pg_catalog"
                        && !symbol.operator
                        && symbol.name
                            == match symbol.meaning {
                                SqlMeaning::RowNumber => "row_number",
                                SqlMeaning::Rank => "rank",
                                SqlMeaning::DenseRank => "dense_rank",
                                SqlMeaning::PercentRank => "percent_rank",
                                SqlMeaning::CumeDist => "cume_dist",
                                SqlMeaning::Ntile => "ntile",
                                SqlMeaning::Lag => "lag",
                                SqlMeaning::Lead => "lead",
                                SqlMeaning::FirstValue => "first_value",
                                _ => "last_value",
                            }
                }
                SqlMeaning::GeomFromWkb => symbol.name == "st_geomfromwkb" && !symbol.operator,
                SqlMeaning::GeomFromText => symbol.name == "st_geomfromtext" && !symbol.operator,
                SqlMeaning::Collect => symbol.name == "st_collect" && !symbol.operator,
                SqlMeaning::MakeEnvelope | SqlMeaning::SetSrid => {
                    Some(symbol.name.as_str()) == symbol.meaning.sql_name() && !symbol.operator
                }
                SqlMeaning::MakePoint => {
                    ["st_makepoint", "st_point"].contains(&symbol.name.as_str()) && !symbol.operator
                }
                SqlMeaning::Knn => symbol.name == "st_knn" && !symbol.operator,
                SqlMeaning::Distance if symbol.operator => symbol.name == "<->",
                meaning if meaning.operation().is_some() => {
                    Some(symbol.name.as_str()) == meaning.sql_name() && !symbol.operator
                }
                SqlMeaning::Unsupported => true,
                _ => false,
            };
            if !valid {
                return Err(fail(
                    "unsupported SQL spelling/namespace for declared contract",
                ));
            }
        }
        let mut types = BTreeMap::new();
        for t in &self.types {
            if !valid_name(&t.schema)
                || !valid_name(&t.name)
                || types
                    .insert((t.name.as_str(), t.schema.as_str()), t.meaning)
                    .is_some()
            {
                return Err(fail("invalid/duplicate type declaration"));
            }
            let valid = match t.meaning {
                SqlTypeMeaning::Int32 => t.schema == "pg_catalog" && t.name == "int4",
                SqlTypeMeaning::Int64 => t.schema == "pg_catalog" && t.name == "int8",
                SqlTypeMeaning::Float64 => t.schema == "pg_catalog" && t.name == "float8",
                SqlTypeMeaning::Boolean => t.schema == "pg_catalog" && t.name == "bool",
                SqlTypeMeaning::Binary => t.schema == "pg_catalog" && t.name == "bytea",
                SqlTypeMeaning::Text => {
                    t.schema == "pg_catalog" && (t.name == "text" || t.name == "varchar")
                }
                SqlTypeMeaning::Geometry => t.name == "geometry",
                SqlTypeMeaning::Geography => t.name == "geography",
                SqlTypeMeaning::Numeric => t.schema == "pg_catalog" && t.name == "numeric",
                SqlTypeMeaning::Timestamp => t.schema == "pg_catalog" && t.name == "timestamp",
                SqlTypeMeaning::Interval => t.schema == "pg_catalog" && t.name == "interval",
                SqlTypeMeaning::Date => t.schema == "pg_catalog" && t.name == "date",
                SqlTypeMeaning::Unsupported => true,
            };
            if !valid {
                return Err(fail("unsupported SQL spelling/namespace for type contract"));
            }
        }
        let mut tables = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        for t in &self.tables {
            if !valid_name(&t.schema)
                || !valid_name(&t.name)
                || t.declaration.fields.iter().any(|f| !valid_name(&f.name))
            {
                return Err(fail("invalid SQL source identifier"));
            }
            if !tables.insert((&t.schema, &t.name)) || !inputs.insert(&t.declaration.name) {
                return Err(fail("duplicate table or canonical input identity"));
            }
            if !t.plain_relation {
                return Err(fail(
                    "resolve inheritance, views and row policies before declaring a relation",
                ));
            }
            if t.declaration.shape != Shape::Relation {
                return Err(fail("SQL table declarations require relational shape"));
            }
            let by_id: BTreeMap<_, _> = t
                .declaration
                .fields
                .iter()
                .map(|f| (f.id, &f.value_type))
                .collect();
            for (field, typmod) in &t.geometry_typmods {
                if !by_id.get(field).is_some_and(|ty| typmod.agrees_with(ty)) {
                    return Err(fail("geometry typmod conflicts with field family, dimensions, CRS, or normalized SRID range"));
                }
            }
            let has_orphan = if t.source_types.len() == by_id.len() {
                !t.source_types.keys().eq(by_id.keys())
            } else {
                t.source_types
                    .keys()
                    .any(|field| !by_id.contains_key(field))
            };
            if has_orphan {
                return Err(fail("source type identity names a nonexistent FieldId"));
            }
            for field in &t.declaration.fields {
                match t.source_types.get(&field.id) {
                    Some(key) if types.get(&(key.name.as_str(), key.schema.as_str()))
                        .is_some_and(|meaning| source_meaning_agrees(*meaning, &field.value_type.data)) => {}
                    None if !admitted_source_type(&field.value_type.data) => {}
                    _ => return Err(fail("source type identity is missing or conflicts with its qualified symbol or canonical type")),
                }
            }
            let mut names: Vec<_> = t
                .declaration
                .fields
                .iter()
                .map(|f| f.name.as_str())
                .collect();
            names.sort_unstable();
            if names.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(fail("duplicate table column names"));
            }
        }
        if self.parameters.keys().any(|n| *n == 0 || *n > 65535) {
            return Err(fail("parameter numbers must be 1..65535"));
        }
        if self.parameters.len() != self.parameter_types.len()
            || self
                .parameter_types
                .keys()
                .any(|number| !self.parameters.contains_key(number))
        {
            return Err(fail(
                "parameter identities must cover exactly the declared parameter numbers",
            ));
        }
        for (number, value_type) in &self.parameters {
            let key = &self.parameter_types[number];
            if !types
                .get(&(key.name.as_str(), key.schema.as_str()))
                .is_some_and(|meaning| source_meaning_agrees(*meaning, &value_type.data))
            {
                return Err(fail(
                    "parameter type identity conflicts with its qualified symbol or canonical type",
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn table(&self, schema: &str, name: &str, offset: i32) -> Result<&SqlTable> {
        let found = if schema.is_empty() {
            self.search_path.iter().find_map(|s| {
                self.tables
                    .iter()
                    .find(|t| t.schema == *s && t.name == name)
            })
        } else {
            self.tables
                .iter()
                .find(|t| t.schema == schema && t.name == name)
        };
        found.ok_or_else(|| {
            SqlDiagnostic::new(
                SqlCode::MissingDeclaration,
                offset,
                name,
                "table declaration not found in effective namespace",
            )
        })
    }
    pub(crate) fn symbol(
        &self,
        names: &[String],
        operator: bool,
        offset: i32,
    ) -> Result<SqlMeaning> {
        let (schema, name) = match names {
            [name] => (None, name),
            [schema, name] => (Some(schema), name),
            _ => {
                return Err(SqlDiagnostic::new(
                    SqlCode::Unsupported,
                    offset,
                    "symbol",
                    "only one- or two-part function/operator names",
                ))
            }
        };
        let candidates: Vec<_> = self
            .symbols
            .iter()
            .filter(|s| {
                s.operator == operator
                    && s.name == *name
                    && schema
                        .map(|sc| s.schema == *sc)
                        .unwrap_or_else(|| self.search_path.contains(&s.schema))
            })
            .collect();
        // A partially understood overload set cannot justify a built-in binding.
        if candidates
            .iter()
            .any(|s| s.meaning == SqlMeaning::Unsupported)
        {
            return Err(SqlDiagnostic::symbol(
                SqlCode::Namespace,
                offset,
                names,
                "uncontracted visible overload/shadow; supply an unambiguous qualified contract",
            ));
        }
        let selected = if schema.is_some() {
            candidates.first().copied()
        } else {
            self.search_path
                .iter()
                .find_map(|sc| candidates.iter().find(|s| s.schema == *sc).copied())
        };
        selected.map(|s| s.meaning).ok_or_else(|| {
            // The reference's inventory decides what a name the namespace
            // does not admit is, unless the name is qualified by a schema that
            // maps to no reference schema (`reference_path`); callers that
            // type the arguments refine the decision.
            let defined = crate::reference_catalog::reference_catalog().map(|reference| {
                let path = self.reference_path(reference, schema.map(String::as_str))?;
                Some(if operator {
                    reference.defines_operator(&path, name)
                } else {
                    reference.defines_function(&path, name)
                })
            });
            match defined {
                Ok(None) => SqlDiagnostic::symbol(
                    SqlCode::Unsupported,
                    offset,
                    names,
                    "no admitted function/operator contract in a schema the reference does not hold",
                ),
                Ok(Some(true)) => SqlDiagnostic::symbol(
                    SqlCode::UnadmittedFunction,
                    offset,
                    names,
                    "the reference defines it; no admitted function/operator contract",
                ),
                Ok(Some(false)) => SqlDiagnostic::symbol(
                    SqlCode::UndefinedFunction,
                    offset,
                    names,
                    "the reference defines no function or operator of this name",
                ),
                Err(_) => SqlDiagnostic::symbol(
                    SqlCode::Unsupported,
                    offset,
                    names,
                    "the embedded reference inventory failed to load",
                ),
            }
        })
    }
    /// The reference schemas a routine name resolves over: the schema
    /// `schema` maps to for a qualified name, the effective search path's
    /// for an unqualified one, with `pg_catalog` first unless the path
    /// places it. `pg_catalog` maps to itself and the schema declaring the
    /// `geometry` or `geography` type to the reference extension's schema; another schema
    /// holds no reference routine, and a qualified name in one has no path (`None`).
    pub(crate) fn reference_path<'r>(
        &self,
        reference: &'r crate::reference_catalog::ReferenceCatalog,
        schema: Option<&str>,
    ) -> Option<Vec<&'r str>> {
        let system = reference.system_schema();
        let mapped = |schema: &str| {
            if schema == system {
                Some(system)
            } else if self.types.iter().any(|t| {
                t.schema == schema
                    && matches!(
                        t.meaning,
                        SqlTypeMeaning::Geometry | SqlTypeMeaning::Geography
                    )
            }) {
                Some(reference.postgis_schema())
            } else {
                None
            }
        };
        if let Some(schema) = schema {
            return mapped(schema).map(|schema| vec![schema]);
        }
        let mut path = vec![];
        if !self.search_path.iter().any(|schema| schema == system) {
            path.push(system);
        }
        for schema in self.search_path.iter().filter_map(|schema| mapped(schema)) {
            if !path.contains(&schema) {
                path.push(schema);
            }
        }
        Some(path)
    }
    pub(crate) fn type_symbol(&self, names: &[String], offset: i32) -> Result<usize> {
        let found = match names {
            [name] => self.search_path.iter().find_map(|schema| {
                self.types
                    .iter()
                    .find(|t| t.schema == *schema && t.name == *name)
            }),
            [schema, name] => self
                .types
                .iter()
                .find(|t| t.schema == *schema && t.name == *name),
            _ => None,
        };
        match found {
            Some(t)
                if !matches!(
                    t.meaning,
                    SqlTypeMeaning::Unsupported | SqlTypeMeaning::Binary
                ) =>
            {
                Ok(self
                    .types
                    .iter()
                    .position(|symbol| std::ptr::eq(symbol, t))
                    .expect("catalog symbol"))
            }
            // A PostgreSQL built-in type is a valid name whose values this
            // profile cannot represent yet: a missing capability, not a
            // namespace error.
            _ if postgres_builtin_type(names) => Err(SqlDiagnostic::type_name(
                SqlCode::UnadmittedType,
                offset,
                names,
                "PostgreSQL type without an admitted value contract",
            )),
            _ => Err(SqlDiagnostic::type_name(
                SqlCode::Namespace,
                offset,
                names,
                "missing or unsupported type contract",
            )),
        }
    }
    pub(crate) fn snapshot(&self) -> SchemaSnapshot {
        SchemaSnapshot {
            version: self.version.clone(),
            inputs: self.tables.iter().map(|t| t.declaration.clone()).collect(),
            parameters: self
                .parameters
                .iter()
                .map(|(n, t)| (n.to_string(), t.clone()))
                .collect(),
            pairing_relations: vec![],
        }
    }
}

/// A PostgreSQL built-in (pg_catalog) type name, as the parser spells it.
fn postgres_builtin_type(names: &[String]) -> bool {
    const BUILTIN: [&str; 26] = [
        "bool",
        "bytea",
        "char",
        "bpchar",
        "name",
        "int2",
        "int4",
        "int8",
        "float4",
        "float8",
        "numeric",
        "text",
        "varchar",
        "date",
        "time",
        "timetz",
        "timestamp",
        "timestamptz",
        "interval",
        "uuid",
        "json",
        "jsonb",
        "money",
        "bit",
        "varbit",
        "xml",
    ];
    match names {
        [name] | [_, name] if names.len() == 1 || names[0] == "pg_catalog" => {
            BUILTIN.contains(&name.as_str())
        }
        _ => false,
    }
}
