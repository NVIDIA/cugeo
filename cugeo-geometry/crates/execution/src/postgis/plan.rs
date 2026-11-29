// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`ColumnFacts`] from a prepared `SELECT` determine each column's COPY
//! wire type and geometry SRID. Planning performs no server or device I/O.

use super::copy_binary::PgWireType;
use std::{
    collections::{btree_map, BTreeMap, BTreeSet},
    fmt,
};

// Built-in PostgreSQL type OIDs (`pg_type.dat`); stable across releases.
const BOOL: u32 = 16;
const BYTEA: u32 = 17;
const INT8: u32 = 20;
const INT2: u32 = 21;
const INT4: u32 = 23;
const TEXT: u32 = 25;
const FLOAT4: u32 = 700;
const FLOAT8: u32 = 701;
const VARCHAR: u32 = 1043;
const DATE: u32 = 1082;
const TIMESTAMP: u32 = 1114;
const TIMESTAMPTZ: u32 = 1184;
const NUMERIC: u32 = 1700;

/// PostgreSQL's identifier limit (`NAMEDATALEN - 1`). Longer names would be
/// silently truncated by the server, so they are rejected instead.
const MAX_IDENTIFIER_BYTES: usize = 63;
/// Largest decimal precision an `i128` holds exactly.
const MAX_DECIMAL_PRECISION: i32 = 38;

/// A source the planner refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    InvalidIdentifier {
        identifier: String,
        reason: &'static str,
    },
    InvalidQuery(&'static str),
    DuplicateRelation(PostgisRelation),
    /// Two output columns share a name, so a projection or SRID declaration
    /// could not name one of them unambiguously.
    DuplicateColumn(String),
    UnsupportedType {
        column: String,
        type_name: String,
    },
    /// `geography` is not ingested yet.
    Geography {
        column: String,
    },
    /// `numeric` without `(precision, scale)` has no fixed decimal form.
    UnconstrainedNumeric {
        column: String,
    },
    NumericOutOfRange {
        column: String,
        precision: i32,
        scale: i32,
    },
    /// An unconstrained `geometry` column or computed geometry output needs a
    /// declared SRID; it is never inferred from the data.
    UndeclaredSrid {
        column: String,
    },
    SridConflict {
        column: String,
        typmod_srid: i32,
        declared_srid: i32,
    },
    UnsupportedGeometryFamily {
        column: String,
        family: &'static str,
    },
    /// An SRID declaration names no geometry output column.
    UnknownSridDeclaration(String),
    /// The source's row description changed between planning and scanning.
    SchemaChanged,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIdentifier { identifier, reason } => {
                write!(f, "invalid PostgreSQL identifier {identifier:?}: {reason}")
            }
            Self::InvalidQuery(reason) => write!(f, "invalid PostGIS source query: {reason}"),
            Self::DuplicateRelation(relation) => {
                write!(f, "duplicate PostGIS source for {relation}")
            }
            Self::DuplicateColumn(column) => {
                write!(
                    f,
                    "PostGIS source has more than one column named {column:?}"
                )
            }
            Self::UnsupportedType { column, type_name } => {
                write!(f, "column {column:?} has unsupported type {type_name}")
            }
            Self::Geography { column } => write!(
                f,
                "column {column:?} is geography; only planar geometry is ingested"
            ),
            Self::UnconstrainedNumeric { column } => write!(
                f,
                "column {column:?} is numeric without precision and scale"
            ),
            Self::NumericOutOfRange {
                column,
                precision,
                scale,
            } => write!(
                f,
                "column {column:?} numeric({precision},{scale}) has no exact 128-bit decimal form"
            ),
            Self::UndeclaredSrid { column } => write!(
                f,
                "geometry column {column:?} has no SRID typmod; declare its SRID"
            ),
            Self::SridConflict {
                column,
                typmod_srid,
                declared_srid,
            } => write!(
                f,
                "geometry column {column:?} is SRID {typmod_srid}, declared as {declared_srid}"
            ),
            Self::UnsupportedGeometryFamily { column, family } => write!(
                f,
                "geometry column {column:?} is typed {family}, which is not ingested"
            ),
            Self::UnknownSridDeclaration(column) => {
                write!(
                    f,
                    "SRID declared for {column:?}, which is not a geometry output"
                )
            }
            Self::SchemaChanged => {
                f.write_str("PostGIS source row description changed since planning")
            }
        }
    }
}

impl std::error::Error for PlanError {}

fn validate_identifier(identifier: &str) -> Result<(), PlanError> {
    let reason = if identifier.is_empty() {
        Some("must not be empty")
    } else if identifier.len() > MAX_IDENTIFIER_BYTES {
        Some("must be at most 63 UTF-8 bytes")
    } else if identifier.contains('\0') {
        Some("must not contain NUL")
    } else {
        None
    };
    match reason {
        Some(reason) => Err(PlanError::InvalidIdentifier {
            identifier: identifier.into(),
            reason,
        }),
        None => Ok(()),
    }
}

/// Quote one identifier for PostgreSQL: always double-quoted, embedded
/// quotes doubled, so it is taken exactly (no case folding, no keywords).
///
/// # Errors
/// Returns `PlanError` for an empty, NUL-containing or oversized SQL identifier.
pub fn quote_identifier(identifier: &str) -> Result<String, PlanError> {
    validate_identifier(identifier)?;
    let mut quoted = String::with_capacity(identifier.len() + 2);
    quoted.push('"');
    for character in identifier.chars() {
        if character == '"' {
            quoted.push('"');
        }
        quoted.push(character);
    }
    quoted.push('"');
    Ok(quoted)
}

/// A schema-qualified PostgreSQL relation, taken exactly as spelled.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PostgisRelation {
    schema: String,
    name: String,
}

impl PostgisRelation {
    /// # Errors
    /// Returns `PlanError` for an empty, NUL-containing or oversized SQL identifier.
    pub fn new(schema: impl Into<String>, name: impl Into<String>) -> Result<Self, PlanError> {
        let (schema, name) = (schema.into(), name.into());
        validate_identifier(&schema)?;
        validate_identifier(&name)?;
        Ok(Self { schema, name })
    }

    pub fn schema(&self) -> &str {
        &self.schema
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The quoted, qualified SQL name.
    pub fn quoted(&self) -> String {
        format!(
            "{}.{}",
            quote_identifier(&self.schema).expect("validated"),
            quote_identifier(&self.name).expect("validated")
        )
    }
}

impl fmt::Display for PostgisRelation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.quoted())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SourceKind {
    Table {
        relation: PostgisRelation,
        columns: Option<Vec<String>>,
    },
    Query {
        sql: String,
    },
}

/// A PostgreSQL geometry table (with an optional column projection) or a read-only
/// caller query, plus SRID declarations for geometry outputs that carry no
/// SRID typmod.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostgisSource {
    kind: SourceKind,
    srids: BTreeMap<String, i32>,
}

impl PostgisSource {
    /// Every column of `relation`, in table order.
    pub fn table(relation: PostgisRelation) -> Self {
        Self {
            kind: SourceKind::Table {
                relation,
                columns: None,
            },
            srids: BTreeMap::new(),
        }
    }

    /// Only `columns` of `relation`, in the given order. Names are exact.
    ///
    /// # Errors
    /// Returns `InvalidQuery` for no columns, identifier validation errors, or
    /// `DuplicateColumn` for repeated names.
    pub fn table_columns<I, S>(relation: PostgisRelation, columns: I) -> Result<Self, PlanError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let columns: Vec<String> = columns.into_iter().map(Into::into).collect();
        if columns.is_empty() {
            return Err(PlanError::InvalidQuery(
                "a column projection must not be empty",
            ));
        }
        let mut seen = BTreeSet::new();
        for column in &columns {
            validate_identifier(column)?;
            if !seen.insert(column.as_str()) {
                return Err(PlanError::DuplicateColumn(column.clone()));
            }
        }
        Ok(Self {
            kind: SourceKind::Table {
                relation,
                columns: Some(columns),
            },
            srids: BTreeMap::new(),
        })
    }

    /// A caller query. It must be one `SELECT`-like statement that the server
    /// prepares on its own; it runs inside a `READ ONLY` transaction and is
    /// wrapped as `COPY (\n<sql>\n) TO STDOUT`. Trailing whitespace and
    /// semicolons are dropped.
    ///
    /// # Errors
    /// Returns `InvalidQuery` for NUL-containing or empty SQL after trimming.
    pub fn query(sql: impl Into<String>) -> Result<Self, PlanError> {
        let sql = sql.into();
        if sql.contains('\0') {
            return Err(PlanError::InvalidQuery("query must not contain NUL"));
        }
        let trimmed = sql.trim_end_matches(|c: char| c.is_whitespace() || c == ';');
        if trimmed.trim().is_empty() {
            return Err(PlanError::InvalidQuery("query is empty"));
        }
        Ok(Self {
            kind: SourceKind::Query {
                sql: trimmed.to_string(),
            },
            srids: BTreeMap::new(),
        })
    }

    /// Declare the SRID of geometry output `column`. Required for a column
    /// without an SRID typmod; must agree with the typmod otherwise.
    pub fn with_srid(mut self, column: impl Into<String>, srid: i32) -> Self {
        self.srids.insert(column.into(), srid);
        self
    }

    pub fn declared_srids(&self) -> &BTreeMap<String, i32> {
        &self.srids
    }

    /// The statement planning prepares to learn the row description.
    pub fn describe_sql(&self) -> String {
        match &self.kind {
            SourceKind::Table { relation, columns } => match columns {
                None => format!("SELECT * FROM {relation}"),
                Some(columns) => select_columns(relation, columns),
            },
            SourceKind::Query { sql } => sql.clone(),
        }
    }

    /// The statement COPY wraps, given the planned output names.
    fn copy_select(&self, columns: &[PostgisColumn]) -> String {
        match &self.kind {
            SourceKind::Table { relation, .. } => {
                let names: Vec<String> = columns.iter().map(|c| c.name.clone()).collect();
                select_columns(relation, &names)
            }
            SourceKind::Query { sql } => sql.clone(),
        }
    }
}

fn select_columns(relation: &PostgisRelation, columns: &[String]) -> String {
    let list: Vec<String> = columns
        .iter()
        .map(|column| quote_identifier(column).expect("validated"))
        .collect();
    format!("SELECT {} FROM {relation}", list.join(", "))
}

/// One output column of a prepared source statement, as the server's row
/// description reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnFacts {
    pub name: String,
    pub type_oid: u32,
    pub type_name: String,
    pub type_schema: String,
    /// `atttypmod` for a direct column reference, usually -1 otherwise.
    pub typmod: i32,
}

/// A decoded `geometry` typmod (`geometry(<family>[Z][M], <srid>)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryTypmod {
    pub srid: i32,
    /// WKB family code: 0 any, 1 Point ... 6 MultiPolygon, 7 collection.
    pub family: u8,
    pub z: bool,
    pub m: bool,
}

impl GeometryTypmod {
    /// Decode the packed `geometry` typmod: bit 0 is M, bit 1 is Z, bits 2..=7
    /// the family code, and bits 8..=28 a two's-complement 21-bit SRID, so
    /// SRIDs run from -1048576 to 1048575. `None` for an unconstrained
    /// column (negative typmod).
    pub fn decode(typmod: i32) -> Option<Self> {
        if typmod < 0 {
            return None;
        }
        // Move the field's sign bit (bit 28) to bit 31, then shift back arithmetically.
        let srid = (typmod << 3) >> 11;
        Some(Self {
            srid,
            family: ((typmod & 0xFC) >> 2) as u8,
            z: typmod & 0x2 != 0,
            m: typmod & 0x1 != 0,
        })
    }

    pub fn family_name(&self) -> &'static str {
        match self.family {
            0 => "Geometry",
            1 => "Point",
            2 => "LineString",
            3 => "Polygon",
            4 => "MultiPoint",
            5 => "MultiLineString",
            6 => "MultiPolygon",
            7 => "GeometryCollection",
            _ => "an unknown geometry family",
        }
    }
}

/// Where a geometry column's SRID came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SridSource {
    Typmod,
    Declared,
}

/// The device decode layout a geometry column requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryLayout {
    Point,
    Region,
    /// Family-agnostic; the decoder picks from the data.
    Any,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryColumn {
    pub srid: i32,
    pub srid_source: SridSource,
    pub typmod: Option<GeometryTypmod>,
}

impl GeometryColumn {
    pub fn layout(&self) -> GeometryLayout {
        match self.typmod.map(|typmod| typmod.family) {
            Some(1) => GeometryLayout::Point,
            Some(2..=6) => GeometryLayout::Region,
            _ => GeometryLayout::Any,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostgisColumn {
    pub name: String,
    pub wire: PgWireType,
    pub type_name: String,
    pub geometry: Option<GeometryColumn>,
}

/// The resolved scan: one `SELECT`, its exact output columns, and the COPY
/// that streams it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostgisScanPlan {
    source: PostgisSource,
    select: String,
    columns: Vec<PostgisColumn>,
}

impl PostgisScanPlan {
    /// Type every output column of `source` from its row description.
    /// `postgis_schema` is the namespace of the installed `postgis`
    /// extension, if any; only its `geometry`/`geography` types are spatial.
    ///
    /// # Errors
    /// Returns `PlanError` for empty/duplicate output names, unsupported column
    /// types/geometry declarations or SRID declarations naming absent columns.
    pub fn resolve(
        source: &PostgisSource,
        facts: &[ColumnFacts],
        postgis_schema: Option<&str>,
    ) -> Result<Self, PlanError> {
        // COPY of zero columns streams bare field counts: rows without data.
        if facts.is_empty() {
            return Err(PlanError::InvalidQuery(
                "a source must produce at least one column",
            ));
        }
        let mut names = BTreeSet::new();
        for column in facts {
            if !names.insert(column.name.as_str()) {
                return Err(PlanError::DuplicateColumn(column.name.clone()));
            }
        }
        let mut used = BTreeSet::new();
        let mut columns = Vec::with_capacity(facts.len());
        for fact in facts {
            let declared = source.srids.get(&fact.name).copied();
            let column = plan_column(fact, postgis_schema, declared)?;
            if column.geometry.is_some() && declared.is_some() {
                used.insert(fact.name.as_str());
            }
            columns.push(column);
        }
        if let Some(column) = source
            .srids
            .keys()
            .find(|name| !used.contains(name.as_str()))
        {
            return Err(PlanError::UnknownSridDeclaration(column.clone()));
        }
        Ok(Self {
            select: source.copy_select(&columns),
            source: source.clone(),
            columns,
        })
    }

    pub fn source(&self) -> &PostgisSource {
        &self.source
    }

    pub fn columns(&self) -> &[PostgisColumn] {
        &self.columns
    }

    /// Index of the output column named exactly `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|column| column.name == name)
    }

    pub fn wire_types(&self) -> Vec<PgWireType> {
        self.columns.iter().map(|column| column.wire).collect()
    }

    /// The `SELECT` that COPY wraps (and that scanning re-describes).
    pub fn select_sql(&self) -> &str {
        &self.select
    }

    pub fn copy_sql(&self) -> String {
        format!("COPY (\n{}\n) TO STDOUT (FORMAT binary)", self.select)
    }
}

fn plan_column(
    fact: &ColumnFacts,
    postgis_schema: Option<&str>,
    declared: Option<i32>,
) -> Result<PostgisColumn, PlanError> {
    let unsupported = || PlanError::UnsupportedType {
        column: fact.name.clone(),
        type_name: format!("{}.{}", fact.type_schema, fact.type_name),
    };
    let spatial = postgis_schema.is_some_and(|schema| schema == fact.type_schema);
    let wire = match fact.type_oid {
        BOOL => PgWireType::Bool,
        INT2 => PgWireType::Int2,
        INT4 => PgWireType::Int4,
        INT8 => PgWireType::Int8,
        FLOAT4 => PgWireType::Float4,
        FLOAT8 => PgWireType::Float8,
        TEXT | VARCHAR => PgWireType::Text,
        BYTEA => PgWireType::Bytea,
        DATE => PgWireType::Date,
        TIMESTAMP => PgWireType::Timestamp,
        TIMESTAMPTZ => PgWireType::Timestamptz,
        NUMERIC => numeric(fact)?,
        _ if spatial && fact.type_name == "geography" => {
            return Err(PlanError::Geography {
                column: fact.name.clone(),
            })
        }
        _ if spatial && fact.type_name == "geometry" => PgWireType::Geometry,
        _ => return Err(unsupported()),
    };
    let geometry = if wire == PgWireType::Geometry {
        Some(geometry_column(fact, declared)?)
    } else {
        None
    };
    Ok(PostgisColumn {
        name: fact.name.clone(),
        wire,
        type_name: fact.type_name.clone(),
        geometry,
    })
}

fn numeric(fact: &ColumnFacts) -> Result<PgWireType, PlanError> {
    if fact.typmod < 0 {
        return Err(PlanError::UnconstrainedNumeric {
            column: fact.name.clone(),
        });
    }
    // numeric typmod: ((precision << 16) | (scale & 0x7ff)) + VARHDRSZ, the
    // scale an 11-bit signed field since PostgreSQL 15.
    let packed = fact.typmod - 4;
    let precision = (packed >> 16) & 0xffff;
    let scale = ((packed & 0x7ff) ^ 1024) - 1024;
    if !(1..=MAX_DECIMAL_PRECISION).contains(&precision)
        || !(0..=MAX_DECIMAL_PRECISION).contains(&scale)
    {
        return Err(PlanError::NumericOutOfRange {
            column: fact.name.clone(),
            precision,
            scale,
        });
    }
    Ok(PgWireType::Numeric {
        precision: precision as u8,
        scale: scale as u8,
    })
}

fn geometry_column(fact: &ColumnFacts, declared: Option<i32>) -> Result<GeometryColumn, PlanError> {
    let typmod = GeometryTypmod::decode(fact.typmod);
    if let Some(typmod) = typmod {
        if typmod.family >= 7 {
            return Err(PlanError::UnsupportedGeometryFamily {
                column: fact.name.clone(),
                family: typmod.family_name(),
            });
        }
    }
    let (srid, srid_source) = match (typmod, declared) {
        // A typmod without an SRID (`geometry(Point)`) constrains the family
        // only; its values may carry any SRID, so it needs a declaration
        // like an unconstrained column.
        (Some(typmod), Some(declared)) if typmod.srid != 0 && typmod.srid != declared => {
            return Err(PlanError::SridConflict {
                column: fact.name.clone(),
                typmod_srid: typmod.srid,
                declared_srid: declared,
            })
        }
        (Some(typmod), _) if typmod.srid != 0 => (typmod.srid, SridSource::Typmod),
        (_, Some(declared)) => (declared, SridSource::Declared),
        (_, None) => {
            return Err(PlanError::UndeclaredSrid {
                column: fact.name.clone(),
            })
        }
    };
    Ok(GeometryColumn {
        srid,
        srid_source,
        typmod,
    })
}

/// Caller mapping from query relation names to geometry sources, the extension
/// counterpart of [`crate::source::LocalFileCatalog`]. Iteration is ordered
/// by relation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PostgisCatalog {
    sources: BTreeMap<PostgisRelation, PostgisSource>,
}

impl PostgisCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    /// # Errors
    /// Returns `DuplicateRelation` if the relation is already registered.
    pub fn insert(
        &mut self,
        relation: PostgisRelation,
        source: PostgisSource,
    ) -> Result<(), PlanError> {
        match self.sources.entry(relation) {
            btree_map::Entry::Vacant(entry) => {
                entry.insert(source);
                Ok(())
            }
            btree_map::Entry::Occupied(entry) => {
                Err(PlanError::DuplicateRelation(entry.key().clone()))
            }
        }
    }

    pub fn get(&self, relation: &PostgisRelation) -> Option<&PostgisSource> {
        self.sources.get(relation)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&PostgisRelation, &PostgisSource)> {
        self.sources.iter()
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }
}
