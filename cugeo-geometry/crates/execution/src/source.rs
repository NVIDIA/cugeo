// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-facing local file source configuration.
//!
//! SQL names and file locations are deliberately separate. Queries continue to
//! use ordinary relations such as `trip`; the caller maps `public.trip` to a
//! local Parquet file or dataset before compilation. This module does not
//! inspect Parquet metadata or decode columns. Those operations belong to the
//! libcudf-backed IO layer.

use std::{
    collections::{btree_map, BTreeMap},
    fmt,
    path::{Path, PathBuf},
};

/// PostgreSQL's conventional schema for an unqualified application relation.
pub const DEFAULT_FILE_SCHEMA: &str = "public";

/// Persisted formats admitted by the local file catalog.
///
/// This is intentionally narrow. GeoArrow is an interchange boundary rather
/// than a persisted local-file format, and new variants should be added only
/// with an executable product path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LocalFileFormat {
    /// A Parquet file or a directory of Parquet files.
    Parquet,
    /// An ESRI Shapefile: the `.shp` path, with `.shx` and `.dbf` (and an
    /// optional `.cpg`) siblings. Its geometry column is exposed as Binary
    /// named `geometry` whose `ST_GeomFromWKB` decodes the `.shp` records on
    /// the device; it has no raw byte representation.
    Shapefile,
    /// A FlatGeobuf file (`.fgb`, v3). Its geometry column is exposed as
    /// Binary named `geometry` whose `ST_GeomFromWKB` decodes the features on
    /// the device; it has no raw byte representation. A planned bbox prune
    /// selects features through the file's packed Hilbert R-tree.
    FlatGeobuf,
    /// One read-only FileGDB directory and an explicit exact logical layer.
    /// Geometry is source-owned canonical Geometry, without raw source bytes.
    FileGdb,
    /// One delimited text file with a header row and a caller-declared
    /// geometry mapping ([`CsvSourceOptions`]); nothing is inferred from the
    /// data. SRID 0 exposes Binary `geometry` for `ST_GeomFromWKB`;
    /// a nonzero SRID exposes source-owned Geometry. Both build geometry
    /// on the device and have no raw byte representation.
    Csv,
    /// An RFC 7946 GeoJSON FeatureCollection document.
    GeoJson,
    /// Newline-delimited GeoJSON Features (GeoJSONSeq, RFC 8142, or one
    /// Feature per line).
    GeoJsonSeq,
    /// A clean local GeoPackage and one required exact feature layer.
    GeoPackage,
    /// Uncompressed local KML with an optional exact logical layer.
    Kml,
    /// OpenStreetMap PBF with one required exact logical layer.
    OsmPbf,
}

impl LocalFileFormat {
    /// The format a path names, by its extension compared
    /// ASCII-case-insensitively: `.shp` is a Shapefile, `.fgb` FlatGeobuf,
    /// `.gdb` a FileGDB directory, `.gpkg` a GeoPackage, `.kml` a KML document, `.osm.pbf` OSM PBF,
    /// `.geojson` and `.json` are GeoJSON FeatureCollections, `.geojsonl`,
    /// `.geojsons` and `.ndjson` are GeoJSON sequences, and every other path
    /// is Parquet. CSV is declared ([`LocalFileCatalog::insert_csv`]), never
    /// inferred. The mapping is by extension only: content is never sniffed,
    /// so a `.json` file that is not a GeoJSON FeatureCollection fails when it
    /// is opened, not here.
    pub fn of_path(path: &Path) -> Self {
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.to_ascii_lowercase().ends_with(".osm.pbf"))
        {
            return Self::OsmPbf;
        }
        let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
            return Self::Parquet;
        };
        let is = |name: &str| extension.eq_ignore_ascii_case(name);
        if is("shp") {
            Self::Shapefile
        } else if is("gpkg") {
            Self::GeoPackage
        } else if is("kml") {
            Self::Kml
        } else if is("gdb") {
            Self::FileGdb
        } else if is("fgb") {
            Self::FlatGeobuf
        } else if is("geojson") || is("json") {
            Self::GeoJson
        } else if is("geojsonl") || is("geojsons") || is("ndjson") {
            Self::GeoJsonSeq
        } else {
            Self::Parquet
        }
    }
}

impl fmt::Display for LocalFileFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Parquet => "Parquet",
            Self::Shapefile => "Shapefile",
            Self::FlatGeobuf => "FlatGeobuf",
            Self::FileGdb => "FileGDB",
            Self::Csv => "CSV",
            Self::GeoJson => "GeoJSON",
            Self::GeoJsonSeq => "GeoJSONSeq",
            Self::Kml => "KML",
            Self::GeoPackage => "GeoPackage",
            Self::OsmPbf => "OSM PBF",
        })
    }
}

/// How a CSV source's rows become geometry. Column names are the header's
/// exact names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsvGeometry {
    /// No geometry column.
    None,
    /// A Point per row from two decimal columns, NULL when either is NULL.
    PointXy { x: String, y: String },
    /// A WKT/EWKT text column.
    Wkt { column: String },
    /// A hexadecimal WKB/EWKB text column.
    HexWkb { column: String },
}

/// The declared mapping of a CSV source: its geometry, the SRID of that
/// geometry (an EWKT/EWKB row with another SRID is a CRS mismatch, never
/// relabelled) and the field delimiter. The quote character is `"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsvSourceOptions {
    pub geometry: CsvGeometry,
    pub srid: i32,
    pub delimiter: u8,
}

impl CsvSourceOptions {
    /// A comma-delimited source with `geometry` in `srid`.
    pub fn new(geometry: CsvGeometry, srid: i32) -> Self {
        Self {
            geometry,
            srid,
            delimiter: b',',
        }
    }

    fn from_source_options(
        options: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, FileCatalogError> {
        let invalid = FileCatalogError::InvalidCsvMapping;
        for key in options.keys() {
            if !matches!(key.as_str(), "geometry" | "srid" | "delimiter") {
                return Err(FileCatalogError::UnsupportedOption(key.clone()));
            }
        }
        let mapping = options
            .get("geometry")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| invalid("geometry must be a tagged object"))?;
        for key in mapping.keys() {
            if !matches!(key.as_str(), "type" | "x" | "y" | "column") {
                return Err(FileCatalogError::UnsupportedOption(format!(
                    "geometry.{key}"
                )));
            }
        }
        let text = |key| {
            mapping
                .get(key)
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| invalid("geometry type and column names must be strings"))
        };
        let (geometry, allowed): (_, &[&str]) = match text("type")? {
            "none" => (CsvGeometry::None, &["type"]),
            "point_xy" => (
                CsvGeometry::PointXy {
                    x: text("x")?.into(),
                    y: text("y")?.into(),
                },
                &["type", "x", "y"],
            ),
            "wkt" => (
                CsvGeometry::Wkt {
                    column: text("column")?.into(),
                },
                &["type", "column"],
            ),
            "hex_wkb" => (
                CsvGeometry::HexWkb {
                    column: text("column")?.into(),
                },
                &["type", "column"],
            ),
            _ => return Err(invalid("unrecognized CSV geometry type")),
        };
        if let Some(key) = mapping.keys().find(|key| !allowed.contains(&key.as_str())) {
            return Err(FileCatalogError::UnsupportedOption(format!(
                "geometry.{key}"
            )));
        }
        let srid = match options.get("srid") {
            None => 0,
            Some(value) => value
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| invalid("srid must be an integer in 0..=999999"))?,
        };
        let delimiter = match options.get("delimiter") {
            None => b',',
            Some(value) => {
                let bytes = value
                    .as_str()
                    .map(str::as_bytes)
                    .filter(|bytes| bytes.len() == 1)
                    .ok_or_else(|| invalid("delimiter must be one ASCII character"))?;
                bytes[0]
            }
        };
        let parsed = Self {
            geometry,
            srid,
            delimiter,
        };
        parsed.validate()?;
        Ok(parsed)
    }

    fn validate(&self) -> Result<(), FileCatalogError> {
        let columns: &[&String] = match &self.geometry {
            CsvGeometry::None if self.srid != 0 => {
                return Err(FileCatalogError::InvalidCsvMapping(
                    "a CSV source without geometry has no SRID",
                ))
            }
            CsvGeometry::None => &[],
            CsvGeometry::PointXy { x, y } if x == y => {
                return Err(FileCatalogError::InvalidCsvMapping(
                    "the x and y columns must differ",
                ))
            }
            CsvGeometry::PointXy { x, y } => &[x, y],
            CsvGeometry::Wkt { column } | CsvGeometry::HexWkb { column } => &[column],
        };
        if columns.iter().any(|column| column.is_empty()) {
            return Err(FileCatalogError::InvalidCsvMapping(
                "a declared CSV column name is empty",
            ));
        }
        if !(0..=999_999).contains(&self.srid) {
            return Err(FileCatalogError::InvalidCsvMapping(
                "the SRID must be in 0..=999999",
            ));
        }
        if !(self.delimiter.is_ascii_graphic() || self.delimiter == b'\t') || self.delimiter == b'"'
        {
            return Err(FileCatalogError::InvalidCsvMapping(
                "the delimiter must be a tab or a printable ASCII byte other than '\"'",
            ));
        }
        Ok(())
    }
}

/// Exact logical layer of a local source. No alias, path or
/// feature-dataset inference is performed; the catalog resolves the name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerSourceOptions {
    pub layer: String,
}

impl LayerSourceOptions {
    fn from_source_options(
        options: &serde_json::Map<String, serde_json::Value>,
        required: bool,
    ) -> Result<Option<Self>, FileCatalogError> {
        if let Some(key) = options.keys().find(|key| key.as_str() != "layer") {
            return Err(FileCatalogError::UnsupportedOption(key.clone()));
        }
        if !required && !options.contains_key("layer") {
            return Ok(None);
        }
        let layer = options
            .get("layer")
            .and_then(serde_json::Value::as_str)
            .ok_or(FileCatalogError::InvalidLayer(
                "layer must be an explicit string",
            ))?;
        let result = Self {
            layer: layer.into(),
        };
        result.validate()?;
        Ok(Some(result))
    }
    fn validate(&self) -> Result<(), FileCatalogError> {
        if self.layer.is_empty() || self.layer.contains('\0') {
            return Err(FileCatalogError::InvalidLayer(
                "layer must be nonempty and contain no NUL",
            ));
        }
        Ok(())
    }
}

impl LocalFileFormat {
    /// Resolve a reader in the shared IO layer. Explicit names override path
    /// hints; the reader still validates the actual file when it opens it.
    ///
    /// Format names compare ASCII-case-insensitively: `parquet`, `shapefile`
    /// (or `shp`), `flatgeobuf` (or `fgb`), `filegdb`, `geopackage`, `kml`, `osm_pbf`, `csv`, `geojson` and `geojsonseq`.
    /// Without one, the extensions [`Self::of_path`] names and `.csv` select
    /// their format; a `.gdb` directory selects FileGDB before the directory
    /// Parquet fallback. Other directories and extensionless paths select Parquet;
    /// any other extension is [`FileCatalogError::UnknownExtension`].
    ///
    /// # Errors
    /// Returns `UnsupportedFormat` for an unknown explicit format or
    /// `UnknownExtension` for an extension without a reader.
    pub fn resolve(path: &Path, format: Option<&str>) -> Result<Self, FileCatalogError> {
        if let Some(format) = format {
            return Self::named(format)
                .ok_or_else(|| FileCatalogError::UnsupportedFormat(format.into()));
        }
        // Extensionless paths are the conventional Parquet dataset rail.
        // A directory may itself have an extension (for example, data.v1).
        match path.extension().and_then(|extension| extension.to_str()) {
            None => Ok(Self::Parquet),
            Some(extension) if extension.eq_ignore_ascii_case("gdb") => Ok(Self::FileGdb),
            Some(extension) if extension.eq_ignore_ascii_case("parquet") => Ok(Self::Parquet),
            Some(_) if path.is_dir() => Ok(Self::Parquet),
            Some(extension) if extension.eq_ignore_ascii_case("csv") => Ok(Self::Csv),
            Some(extension) => match Self::of_path(path) {
                Self::Parquet => Err(FileCatalogError::UnknownExtension(extension.into())),
                format => Ok(format),
            },
        }
    }

    fn named(name: &str) -> Option<Self> {
        let is = |candidate: &str| name.eq_ignore_ascii_case(candidate);
        Some(if is("parquet") {
            Self::Parquet
        } else if is("shapefile") || is("shp") {
            Self::Shapefile
        } else if is("geopackage") {
            Self::GeoPackage
        } else if is("kml") {
            Self::Kml
        } else if is("osm_pbf") {
            Self::OsmPbf
        } else if is("filegdb") {
            Self::FileGdb
        } else if is("flatgeobuf") || is("fgb") {
            Self::FlatGeobuf
        } else if is("csv") {
            Self::Csv
        } else if is("geojson") {
            Self::GeoJson
        } else if is("geojsonseq") {
            Self::GeoJsonSeq
        } else {
            return None;
        })
    }
}

/// A format-neutral source description used by embedding frontends.
///
/// Frontends forward reader options without maintaining their own format
/// vocabulary. Reader selection and option validation happen here, before IO.
///
/// CSV options declare `geometry` as exactly one tagged object:
/// `{"type":"none"}`, `{"type":"point_xy","x":"X","y":"Y"}`,
/// `{"type":"wkt","column":"wkt"}` or
/// `{"type":"hex_wkb","column":"hex"}`. Optional `srid` defaults to 0
/// and `delimiter` to `","`. The SRID is an integer in 0..=999999; no
/// geometry requires 0. Column names are nonempty and XY names differ.
/// A delimiter is one ASCII graphic character other than `"`, or tab.
/// Unknown keys are `UnsupportedOption`; a missing or invalid recognized
/// mapping is `InvalidCsvMapping`, without a refusal class. Construction
/// retains a description; catalog binding owns its validation.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileSource {
    pub path: PathBuf,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub options: serde_json::Map<String, serde_json::Value>,
}

impl FileSource {
    /// The path of the Parquet file or dataset this description names, for
    /// a prepared geometry object: the path is checked and the reader
    /// selected as [`LocalFileCatalog::insert_file_source`] does. A reader
    /// option is [`FileCatalogError::UnsupportedOption`]; any other reader
    /// is [`FileCatalogError::UnsupportedFormat`], since only Parquet
    /// geometry is prepared.
    ///
    /// # Errors
    /// Returns file-format/options errors, including `UnsupportedFormat` for a
    /// reader other than Parquet.
    pub fn prepared_parquet_path(&self) -> Result<&Path, FileCatalogError> {
        self.reader(|format| {
            if format == LocalFileFormat::Parquet {
                Ok(())
            } else {
                Err(FileCatalogError::UnsupportedFormat(format!(
                    "{format} as a prepared geometry source: only Parquet geometry is prepared"
                )))
            }
        })?;
        Ok(&self.path)
    }

    /// The reader this description selects, once its path is checked
    /// ([`validate_path`]), the reader resolved from `format` or the path
    /// ([`LocalFileFormat::resolve`]), `admit` has accepted that reader, and
    /// options belong to that reader. CSV, FileGDB, GeoPackage, KML and OSM PBF accept options; other
    /// readers reject them with [`FileCatalogError::UnsupportedOption`].
    fn reader(
        &self,
        admit: impl FnOnce(LocalFileFormat) -> Result<(), FileCatalogError>,
    ) -> Result<LocalFileFormat, FileCatalogError> {
        validate_path(&self.path)?;
        let format = LocalFileFormat::resolve(&self.path, self.format.as_deref())?;
        admit(format)?;
        if !matches!(
            format,
            LocalFileFormat::Csv
                | LocalFileFormat::GeoPackage
                | LocalFileFormat::FileGdb
                | LocalFileFormat::Kml
                | LocalFileFormat::OsmPbf
        ) {
            if let Some(option) = self.options.keys().next() {
                return Err(FileCatalogError::UnsupportedOption(option.clone()));
            }
        }
        Ok(format)
    }
}

/// A validated, fully qualified SQL relation name.
///
/// Components are accepted exactly as supplied. In particular, this type does
/// not lowercase names: an embedding that models quoted SQL identifiers must
/// preserve their case when it installs the matching SQL declaration.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileRelation {
    schema: String,
    name: String,
}

impl FileRelation {
    /// Create a relation in [`DEFAULT_FILE_SCHEMA`].
    ///
    /// # Errors
    /// Returns `FileCatalogError` for an empty, NUL-containing or oversized identifier.
    pub fn new(name: impl Into<String>) -> Result<Self, FileCatalogError> {
        Self::qualified(DEFAULT_FILE_SCHEMA, name)
    }

    /// Create an explicitly qualified relation.
    ///
    /// # Errors
    /// Returns `FileCatalogError` for an empty, NUL-containing or oversized identifier.
    pub fn qualified(
        schema: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, FileCatalogError> {
        let schema = schema.into();
        let name = name.into();
        validate_identifier("schema", &schema)?;
        validate_identifier("relation", &name)?;
        Ok(Self { schema, name })
    }

    pub fn schema(&self) -> &str {
        &self.schema
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for FileRelation {
    /// Render an unambiguous PostgreSQL qualified identifier.
    ///
    /// Both components are always quoted because these values are canonical
    /// catalog identities, not unquoted user input to be case-folded.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_sql_identifier(f, &self.schema)?;
        f.write_str(".")?;
        write_sql_identifier(f, &self.name)
    }
}

/// Where a catalog source's rows come from.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SourceLocation {
    /// A local file or dataset; a CSV source carries its declared mapping.
    File {
        path: PathBuf,
        format: LocalFileFormat,
        csv: Option<CsvSourceOptions>,
        layer: Option<LayerSourceOptions>,
    },
    /// A table registered in a session's native context.
    #[cfg(feature = "cudf-request")]
    Registered(crate::native_grouped_request::RegisteredTable),
}

impl SourceLocation {
    fn path(&self) -> Option<&Path> {
        match self {
            Self::File { path, .. } => Some(path),
            #[cfg(feature = "cudf-request")]
            Self::Registered(_) => None,
        }
    }

    const fn format(&self) -> Option<LocalFileFormat> {
        match self {
            Self::File { format, .. } => Some(*format),
            #[cfg(feature = "cudf-request")]
            Self::Registered(_) => None,
        }
    }

    fn csv(&self) -> Option<&CsvSourceOptions> {
        match self {
            Self::File { csv, .. } => csv.as_ref(),
            #[cfg(feature = "cudf-request")]
            Self::Registered(_) => None,
        }
    }

    fn layer(&self) -> Option<&LayerSourceOptions> {
        match self {
            Self::File { layer, .. } => layer.as_ref(),
            #[cfg(feature = "cudf-request")]
            Self::Registered(_) => None,
        }
    }

    #[cfg(feature = "cudf-request")]
    fn registered(&self) -> Option<&crate::native_grouped_request::RegisteredTable> {
        match self {
            Self::File { .. } => None,
            Self::Registered(table) => Some(table),
        }
    }
}

/// One local Parquet file or dataset, Shapefile, FlatGeobuf, CSV or GeoJSON
/// document (see [`LocalFileFormat::of_path`]), or a table registered in a
/// session ([`LocalFileCatalog::insert_registered`]).
///
/// The path is intentionally not canonicalized and is not required to exist at
/// configuration time. This keeps request construction deterministic and lets
/// the IO backend report acquisition failures when it opens the dataset. The
/// scanner discovers whether Parquet metadata provides the GeoParquet profile;
/// binary WKB columns do not require that metadata to enter the catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParquetSource {
    relation: FileRelation,
    location: SourceLocation,
    prepared: Option<PreparedGeometryId>,
}

/// The identity of a prepared geometry object
/// (`native_grouped_request::PreparedGeometry`), unique in the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PreparedGeometryId(pub(crate) u64);

impl ParquetSource {
    pub fn relation(&self) -> &FileRelation {
        &self.relation
    }

    /// The file path; `None` for a registered table.
    pub fn path(&self) -> Option<&Path> {
        self.location.path()
    }

    /// The file format; `None` for a registered table.
    pub const fn format(&self) -> Option<LocalFileFormat> {
        self.location.format()
    }

    /// The declared mapping of a CSV source.
    pub fn csv(&self) -> Option<&CsvSourceOptions> {
        self.location.csv()
    }

    /// The validated exact logical layer, when explicitly selected.
    pub fn layer(&self) -> Option<&LayerSourceOptions> {
        self.location.layer()
    }

    /// The registered table; `None` for a file source.
    #[cfg(feature = "cudf-request")]
    pub fn registered(&self) -> Option<&crate::native_grouped_request::RegisteredTable> {
        self.location.registered()
    }

    /// The prepared geometry object this relation reads.
    pub const fn prepared(&self) -> Option<PreparedGeometryId> {
        self.prepared
    }
}

/// Deterministic caller-supplied catalog of relations to files and
/// registered tables.
///
/// Iteration is lexicographic by `(schema, relation)`, independent of insertion
/// order. One relation has exactly one source; aliases can still be represented
/// by installing distinct SQL relation names that point at the same path or
/// table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LocalFileCatalog {
    sources: BTreeMap<FileRelation, ParquetSource>,
}

impl LocalFileCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a frontend's generic description using the shared reader dispatch.
    /// CSV options are parsed once and validated by [`CsvSourceOptions`].
    ///
    /// # Errors
    /// Returns file-catalog errors for invalid identifiers, format/options or
    /// duplicate relation bindings; files are not opened by registration.
    pub fn insert_file_source(
        &mut self,
        schema: impl Into<String>,
        relation: impl Into<String>,
        source: FileSource,
    ) -> Result<(), FileCatalogError> {
        let format = source.reader(|_| Ok(()))?;
        let csv = (format == LocalFileFormat::Csv)
            .then(|| CsvSourceOptions::from_source_options(&source.options))
            .transpose()?;
        let layer = if matches!(
            format,
            LocalFileFormat::GeoPackage
                | LocalFileFormat::FileGdb
                | LocalFileFormat::Kml
                | LocalFileFormat::OsmPbf
        ) {
            LayerSourceOptions::from_source_options(
                &source.options,
                format != LocalFileFormat::Kml,
            )?
        } else {
            None
        };
        self.insert_source(
            FileRelation::qualified(schema, relation)?,
            source.path,
            format,
            csv,
            layer,
        )
    }

    /// Add a source in [`DEFAULT_FILE_SCHEMA`]; the path's extension selects
    /// the format ([`LocalFileFormat::of_path`]).
    ///
    /// # Errors
    /// Returns file-catalog errors for invalid identifiers, format/options or
    /// duplicate relation bindings; files are not opened by registration.
    pub fn insert_file(
        &mut self,
        relation: impl Into<String>,
        path: impl Into<PathBuf>,
    ) -> Result<(), FileCatalogError> {
        self.insert(FileRelation::new(relation)?, path)
    }

    /// Add a source with an explicit SQL schema; the path's extension selects
    /// the format ([`LocalFileFormat::of_path`]).
    ///
    /// # Errors
    /// Returns file-catalog errors for invalid identifiers, format/options or
    /// duplicate relation bindings; files are not opened by registration.
    pub fn insert_qualified_file(
        &mut self,
        schema: impl Into<String>,
        relation: impl Into<String>,
        path: impl Into<PathBuf>,
    ) -> Result<(), FileCatalogError> {
        self.insert(FileRelation::qualified(schema, relation)?, path)
    }

    /// Add a CSV source in [`DEFAULT_FILE_SCHEMA`] with its declared
    /// geometry mapping.
    ///
    /// # Errors
    /// Returns file-catalog errors for invalid identifiers, format/options or
    /// duplicate relation bindings; files are not opened by registration.
    pub fn insert_csv(
        &mut self,
        relation: impl Into<String>,
        path: impl Into<PathBuf>,
        options: CsvSourceOptions,
    ) -> Result<(), FileCatalogError> {
        options.validate()?;
        self.insert_source(
            FileRelation::new(relation)?,
            path.into(),
            LocalFileFormat::Csv,
            Some(options),
            None,
        )
    }

    /// Add a source using an already validated relation name.
    ///
    /// # Errors
    /// Returns file-catalog errors for invalid identifiers, format/options or
    /// duplicate relation bindings; files are not opened by registration.
    pub fn insert(
        &mut self,
        relation: FileRelation,
        path: impl Into<PathBuf>,
    ) -> Result<(), FileCatalogError> {
        let path = path.into();
        let format = LocalFileFormat::of_path(&path);
        self.insert_source(relation, path, format, None, None)
    }

    /// Add a table registered in a session's native context. Only queries of
    /// that session read it; any other refuses it as invalid use.
    #[cfg(feature = "cudf-request")]
    /// # Errors
    /// Returns `DuplicateRelation` if the relation already has a source binding.
    pub fn insert_registered(
        &mut self,
        relation: FileRelation,
        table: crate::native_grouped_request::RegisteredTable,
    ) -> Result<(), FileCatalogError> {
        self.insert_location(relation, SourceLocation::Registered(table))
    }

    fn insert_source(
        &mut self,
        relation: FileRelation,
        path: PathBuf,
        format: LocalFileFormat,
        csv: Option<CsvSourceOptions>,
        layer: Option<LayerSourceOptions>,
    ) -> Result<(), FileCatalogError> {
        validate_path(&path)?;
        debug_assert_eq!(format == LocalFileFormat::Csv, csv.is_some());
        if matches!(
            format,
            LocalFileFormat::GeoPackage | LocalFileFormat::FileGdb | LocalFileFormat::OsmPbf
        ) && layer.is_none()
        {
            return Err(FileCatalogError::InvalidLayer(
                "an explicit logical layer is required",
            ));
        }
        if let Some(options) = &layer {
            options.validate()?;
        }
        self.insert_location(
            relation,
            SourceLocation::File {
                path,
                format,
                csv,
                layer,
            },
        )
    }

    fn insert_location(
        &mut self,
        relation: FileRelation,
        location: SourceLocation,
    ) -> Result<(), FileCatalogError> {
        let source = ParquetSource {
            relation: relation.clone(),
            location,
            prepared: None,
        };
        match self.sources.entry(relation) {
            btree_map::Entry::Vacant(entry) => {
                entry.insert(source);
                Ok(())
            }
            btree_map::Entry::Occupied(entry) => {
                Err(FileCatalogError::DuplicateRelation(entry.key().clone()))
            }
        }
    }

    pub fn get(&self, relation: &FileRelation) -> Option<&ParquetSource> {
        self.sources.get(relation)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &ParquetSource> {
        self.sources.values()
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }
}

#[cfg(feature = "cudf-request")]
impl LocalFileCatalog {
    /// Add `relation`, which reads `prepared`'s Parquet source, binding its
    /// retained geometry and index
    /// ([`crate::native_grouped_request::PreparedGeometry`]). A query over
    /// the catalog runs only in the session whose context holds `prepared`.
    ///
    /// # Errors
    /// Returns file-catalog errors for invalid identifiers, format/options or
    /// duplicate relation bindings; files are not opened by registration.
    pub fn insert_prepared(
        &mut self,
        relation: FileRelation,
        prepared: &crate::native_grouped_request::PreparedGeometry,
    ) -> Result<(), FileCatalogError> {
        self.insert_source(
            relation.clone(),
            prepared.path().to_owned(),
            LocalFileFormat::Parquet,
            None,
            None,
        )?;
        if let Some(source) = self.sources.get_mut(&relation) {
            source.prepared = Some(prepared.id());
        }
        Ok(())
    }
}

/// A catalog source resolved to the canonical input identity in a plan.
#[cfg(feature = "cudf-request")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundParquetSource {
    relation: FileRelation,
    input: crate::data::InputId,
    location: SourceLocation,
    prepared: Option<PreparedGeometryId>,
    row_count: Option<u64>,
    bbox_prunable: std::collections::BTreeSet<String>,
    iso_wkb: std::collections::BTreeSet<String>,
}

#[cfg(feature = "cudf-request")]
impl BoundParquetSource {
    /// Assign a canonical input identity to this physical source without IO.
    /// Equal paths retain separate assignments; field labels play no part.
    pub fn new(source: &ParquetSource, input: crate::data::InputId) -> Self {
        Self {
            relation: source.relation.clone(),
            input,
            location: source.location.clone(),
            prepared: source.prepared,
            row_count: None,
            bbox_prunable: Default::default(),
            iso_wkb: Default::default(),
        }
    }

    pub(crate) fn record_row_count(&mut self, count: Option<u64>) {
        self.row_count = count;
    }

    pub(crate) fn record_bbox_prunable(&mut self, columns: std::collections::BTreeSet<String>) {
        self.bbox_prunable = columns;
    }

    pub(crate) fn record_iso_wkb(&mut self, columns: std::collections::BTreeSet<String>) {
        self.iso_wkb = columns;
    }

    /// SRID of one-argument Binary WKB decode assured by the source's declared
    /// ISO WKB encoding, independent of its declared coordinate system.
    /// A contradicting EWKB record fails demanded decode. Undeclared fields
    /// and sources bound without discovery return `None`.
    pub fn wkb_srid(&self, column: &str) -> Option<i32> {
        self.iso_wkb.contains(column).then_some(0)
    }

    /// Physical source rows reported by discovery, before scan filters;
    /// `None` when the source was bound without discovery or its count is unknown:
    /// Shapefile live rows require reading deletion flags; a FlatGeobuf header
    /// count of zero is unknown. A known empty source reports `Some(0)`.
    pub const fn row_count(&self) -> Option<u64> {
        self.row_count
    }

    /// Whether discovery reported row-group bounds for geometry column
    /// `column`; `false` when the source was bound without discovery.
    pub fn bbox_prunable(&self, column: &str) -> bool {
        self.bbox_prunable.contains(column)
    }

    /// The prepared geometry object this relation reads.
    pub const fn prepared(&self) -> Option<PreparedGeometryId> {
        self.prepared
    }

    pub fn relation(&self) -> &FileRelation {
        &self.relation
    }

    pub fn input(&self) -> &crate::data::InputId {
        &self.input
    }

    /// The file path; `None` for a registered table.
    pub fn path(&self) -> Option<&Path> {
        self.location.path()
    }

    /// The file format; `None` for a registered table.
    pub const fn format(&self) -> Option<LocalFileFormat> {
        self.location.format()
    }

    /// The declared mapping of a CSV source.
    pub fn csv(&self) -> Option<&CsvSourceOptions> {
        self.location.csv()
    }

    /// The validated exact logical layer, when explicitly selected.
    pub fn layer(&self) -> Option<&LayerSourceOptions> {
        self.location.layer()
    }

    /// The registered table; `None` for a file source.
    pub fn registered(&self) -> Option<&crate::native_grouped_request::RegisteredTable> {
        self.location.registered()
    }

    pub(crate) fn without_geometry_occurrences(&self) -> Self {
        let mut source = self.clone();
        if let SourceLocation::Registered(table) = &mut source.location {
            *table = table.without_geometry_occurrences();
            source.row_count = Some(table.row_count());
        }
        source
    }
}

/// Catalog sources keyed by the canonical input identity used by bound plans.
#[cfg(feature = "cudf-request")]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundFileCatalog {
    sources: BTreeMap<crate::data::InputId, BoundParquetSource>,
}

#[cfg(feature = "cudf-request")]
impl BoundFileCatalog {
    /// Index assigned sources by input.
    ///
    /// # Errors
    /// Returns `DuplicateInput` for repeated canonical input identities.
    pub fn new(
        sources: impl IntoIterator<Item = BoundParquetSource>,
    ) -> Result<Self, FileCatalogError> {
        let mut catalog = Self::default();
        for source in sources {
            let input = source.input.clone();
            if catalog.sources.insert(input.clone(), source).is_some() {
                return Err(FileCatalogError::DuplicateInput(input.as_str().into()));
            }
        }
        Ok(catalog)
    }

    pub fn get(&self, input: &crate::data::InputId) -> Option<&BoundParquetSource> {
        self.sources.get(input)
    }

    /// # Errors
    /// Returns `MissingInput` if the canonical input has no source binding.
    pub fn require(
        &self,
        input: &crate::data::InputId,
    ) -> Result<&BoundParquetSource, FileCatalogError> {
        self.get(input)
            .ok_or_else(|| FileCatalogError::MissingInput(input.as_str().into()))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &BoundParquetSource> {
        self.sources.values()
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileCatalogError {
    InvalidIdentifier {
        component: &'static str,
        reason: &'static str,
    },
    InvalidPath(&'static str),
    InvalidCsvMapping(&'static str),
    InvalidLayer(&'static str),
    /// A path extension that names no reader; an explicit format resolves it.
    UnknownExtension(String),
    /// A reader name or source shape no reader supports.
    UnsupportedFormat(String),
    UnsupportedOption(String),
    DuplicateRelation(FileRelation),
    #[cfg(feature = "cudf-request")]
    DuplicateInput(String),
    #[cfg(feature = "cudf-request")]
    MissingInput(String),
    #[cfg(feature = "cudf-request")]
    InvalidCanonicalInput(String),
}

impl fmt::Display for FileCatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIdentifier { component, reason } => {
                write!(f, "invalid {component} identifier: {reason}")
            }
            Self::InvalidPath(reason) => write!(f, "invalid local file path: {reason}"),
            Self::InvalidCsvMapping(reason) => write!(f, "invalid CSV source mapping: {reason}"),
            Self::InvalidLayer(reason) => write!(f, "invalid source layer: {reason}"),
            Self::UnknownExtension(extension) => write!(
                f,
                "unknown local file extension .{extension}; supply an explicit format for an unconventional path"
            ),
            Self::UnsupportedFormat(format) => {
                write!(f, "UnsupportedFormat: unsupported local file format: {format}")
            }
            Self::UnsupportedOption(option) => {
                write!(
                    f,
                    "UnsupportedOption: unsupported local file reader option: {option}"
                )
            }
            Self::DuplicateRelation(relation) => {
                write!(f, "duplicate local file mapping for {relation}")
            }
            #[cfg(feature = "cudf-request")]
            Self::DuplicateInput(input) => {
                write!(
                    f,
                    "multiple local file relations resolve to canonical input {input}"
                )
            }
            #[cfg(feature = "cudf-request")]
            Self::MissingInput(input) => {
                write!(
                    f,
                    "no local file source is bound for canonical input {input}"
                )
            }
            #[cfg(feature = "cudf-request")]
            Self::InvalidCanonicalInput(input) => {
                write!(f, "invalid canonical input identity {input:?}")
            }
        }
    }
}

impl FileCatalogError {
    /// The refusal class of a source cuGeo has no reader or option for:
    /// [`crate::failure::RefusalClass::SOURCE_FORMAT_REFUSAL`] and
    /// [`crate::failure::RefusalClass::SOURCE_OPTION_REFUSAL`]. Invalid
    /// descriptions and mappings have none.
    #[cfg(feature = "cudf-request")]
    pub const fn refusal_class(&self) -> Option<crate::failure::RefusalClass> {
        match self {
            Self::UnsupportedFormat(_) => Some(crate::failure::RefusalClass::SOURCE_FORMAT_REFUSAL),
            Self::UnsupportedOption(_) => Some(crate::failure::RefusalClass::SOURCE_OPTION_REFUSAL),
            _ => None,
        }
    }
}

impl std::error::Error for FileCatalogError {}

fn validate_identifier(component: &'static str, identifier: &str) -> Result<(), FileCatalogError> {
    let reason = if identifier.is_empty() {
        Some("must not be empty")
    } else if identifier.len() > 63 {
        Some("must be at most 63 UTF-8 bytes")
    } else if identifier.contains('\0') {
        Some("must not contain NUL")
    } else {
        None
    };
    match reason {
        Some(reason) => Err(FileCatalogError::InvalidIdentifier { component, reason }),
        None => Ok(()),
    }
}

fn validate_path(path: &Path) -> Result<(), FileCatalogError> {
    if path.as_os_str().is_empty() {
        return Err(FileCatalogError::InvalidPath("must not be empty"));
    }
    if path.as_os_str().to_string_lossy().contains('\0') {
        return Err(FileCatalogError::InvalidPath("must not contain NUL"));
    }
    Ok(())
}

fn write_sql_identifier(f: &mut fmt::Formatter<'_>, identifier: &str) -> fmt::Result {
    f.write_str("\"")?;
    for character in identifier.chars() {
        if character == '"' {
            f.write_str("\"\"")?;
        } else {
            write!(f, "{character}")?;
        }
    }
    f.write_str("\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_selects_the_local_file_format() {
        for (path, format) in [
            ("/d/a.shp", LocalFileFormat::Shapefile),
            ("/d/A.SHP", LocalFileFormat::Shapefile),
            ("/d/a.fgb", LocalFileFormat::FlatGeobuf),
            ("/d/A.FGB", LocalFileFormat::FlatGeobuf),
            ("/d/a.geojson", LocalFileFormat::GeoJson),
            ("/d/A.GeoJSON", LocalFileFormat::GeoJson),
            ("/d/a.json", LocalFileFormat::GeoJson),
            ("/d/a.geojsonl", LocalFileFormat::GeoJsonSeq),
            ("/d/a.geojsons", LocalFileFormat::GeoJsonSeq),
            ("/d/a.NDJSON", LocalFileFormat::GeoJsonSeq),
            ("/d/a.parquet", LocalFileFormat::Parquet),
            ("/d/shp", LocalFileFormat::Parquet),
            ("/d/fgb", LocalFileFormat::Parquet),
            ("/d/geojson", LocalFileFormat::Parquet),
            ("/d/a.geojson.parquet", LocalFileFormat::Parquet),
            ("/d/a.csv", LocalFileFormat::Parquet),
        ] {
            assert_eq!(LocalFileFormat::of_path(Path::new(path)), format, "{path}");
        }
        let mut catalog = LocalFileCatalog::new();
        catalog.insert_file("parcels", "/d/parcels.shp").unwrap();
        catalog.insert_file("zones", "/d/zones.fgb").unwrap();
        catalog.insert_file("roads", "/d/roads.geojson").unwrap();
        catalog.insert_file("stream", "/d/stream.geojsonl").unwrap();
        catalog.insert_file("trip", "/d/trip").unwrap();
        let formats = catalog
            .iter()
            .map(|source| {
                (
                    source.relation().name().to_owned(),
                    source.format().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            formats,
            [
                ("parcels".to_owned(), LocalFileFormat::Shapefile),
                ("roads".to_owned(), LocalFileFormat::GeoJson),
                ("stream".to_owned(), LocalFileFormat::GeoJsonSeq),
                ("trip".to_owned(), LocalFileFormat::Parquet),
                ("zones".to_owned(), LocalFileFormat::FlatGeobuf),
            ]
        );
        assert_eq!(LocalFileFormat::GeoJsonSeq.to_string(), "GeoJSONSeq");
    }

    #[test]
    fn filegdb_sources_require_an_exact_layer_before_opening_any_file() {
        for path in ["/absent/a.gdb", "/absent/A.GDB"] {
            assert_eq!(
                LocalFileFormat::resolve(Path::new(path), None).unwrap(),
                LocalFileFormat::FileGdb
            );
        }
        let source = |layer: serde_json::Value| FileSource {
            path: "/absent/a.gdb".into(),
            format: None,
            options: [("layer".into(), layer)].into_iter().collect(),
        };
        let mut catalog = LocalFileCatalog::new();
        for (name, layer) in [("a", "Points"), ("b", "Points"), ("c", "Attr_é水")] {
            catalog
                .insert_file_source("public", name, source(layer.into()))
                .unwrap();
            assert_eq!(
                catalog
                    .get(&FileRelation::new(name).unwrap())
                    .unwrap()
                    .layer()
                    .unwrap()
                    .layer,
                layer
            );
        }
        for layer in [serde_json::Value::Null, "".into(), "a\0b".into(), 3.into()] {
            assert!(matches!(
                catalog.insert_file_source("public", "bad", source(layer)),
                Err(FileCatalogError::InvalidLayer(_))
            ));
        }
        assert!(matches!(
            catalog.insert_file("bare", "/absent/a.gdb"),
            Err(FileCatalogError::InvalidLayer(_))
        ));
    }

    #[test]
    fn kml_sources_validate_optional_exact_layers_without_io() {
        use serde_json::json;
        for (path, format, options, layer) in [
            ("/absent/a.kml", None, json!({}), None),
            ("/absent/A.KML", None, json!({"layer":"é 水"}), Some("é 水")),
            (
                "/absent/a.xml",
                Some("kml"),
                json!({"layer":"Folder é 水"}),
                Some("Folder é 水"),
            ),
        ] {
            let mut catalog = LocalFileCatalog::new();
            let source = FileSource {
                path: path.into(),
                format: format.map(str::to_owned),
                options: options.as_object().unwrap().clone(),
            };
            catalog
                .insert_file_source("public", "source", source)
                .unwrap();
            let source = catalog.get(&FileRelation::new("source").unwrap()).unwrap();
            assert_eq!(source.format(), Some(LocalFileFormat::Kml));
            assert_eq!(source.layer().map(|o| o.layer.as_str()), layer);
        }
        for options in [
            json!({"layer":null}),
            json!({"layer":""}),
            json!({"layer":3}),
            json!({"layer":"a\0b"}),
        ] {
            let mut catalog = LocalFileCatalog::new();
            assert!(matches!(
                catalog.insert_file_source(
                    "public",
                    "source",
                    FileSource {
                        path: "/absent/a.kml".into(),
                        format: None,
                        options: options.as_object().unwrap().clone(),
                    }
                ),
                Err(FileCatalogError::InvalidLayer(_))
            ));
        }
        let mut catalog = LocalFileCatalog::new();
        assert!(matches!(
            catalog.insert_file_source(
                "public",
                "source",
                FileSource {
                    path: "/absent/a.kml".into(),
                    format: None,
                    options: [("layers".into(), json!(["a"]))].into_iter().collect(),
                }
            ),
            Err(FileCatalogError::UnsupportedOption(_))
        ));
    }

    #[test]
    fn csv_sources_carry_their_declared_mapping() {
        let mut catalog = LocalFileCatalog::new();
        let points = CsvSourceOptions::new(
            CsvGeometry::PointXy {
                x: "lon".into(),
                y: "lat".into(),
            },
            4326,
        );
        catalog
            .insert_csv("pts", "/d/pts.csv", points.clone())
            .unwrap();
        catalog.insert_file("trip", "/d/trip").unwrap();
        let pts = catalog.get(&FileRelation::new("pts").unwrap()).unwrap();
        assert_eq!(pts.format(), Some(LocalFileFormat::Csv));
        assert_eq!(pts.csv(), Some(&points));
        let trip = catalog.get(&FileRelation::new("trip").unwrap()).unwrap();
        assert_eq!(trip.format(), Some(LocalFileFormat::Parquet));
        assert_eq!(trip.csv(), None);
        // The declaration, not the extension, makes a source CSV.
        catalog
            .insert_csv("odd", "/d/odd.shp", points.clone())
            .unwrap();
        let odd = catalog.get(&FileRelation::new("odd").unwrap()).unwrap();
        assert_eq!(odd.format(), Some(LocalFileFormat::Csv));
        assert_eq!(
            catalog.insert_csv("pts", "/d/other.csv", points.clone()),
            Err(FileCatalogError::DuplicateRelation(
                FileRelation::new("pts").unwrap()
            ))
        );
    }

    #[test]
    fn generic_csv_descriptions_use_the_typed_mapping_validator() {
        use serde_json::json;
        let bind = |options| {
            let source =
                serde_json::from_value(json!({"path":"/missing/input.csv", "options":options}))
                    .unwrap();
            let mut catalog = LocalFileCatalog::new();
            catalog.insert_file_source("public", "input", source)?;
            Ok::<_, FileCatalogError>(
                catalog
                    .get(&FileRelation::new("input").unwrap())
                    .unwrap()
                    .csv()
                    .unwrap()
                    .clone(),
            )
        };
        for (mapping, geometry) in [
            (json!({"type":"none"}), CsvGeometry::None),
            (
                json!({"type":"point_xy", "x":"X", "y":"Y"}),
                CsvGeometry::PointXy {
                    x: "X".into(),
                    y: "Y".into(),
                },
            ),
            (
                json!({"type":"wkt", "column":"shape"}),
                CsvGeometry::Wkt {
                    column: "shape".into(),
                },
            ),
            (
                json!({"type":"hex_wkb", "column":"hex"}),
                CsvGeometry::HexWkb {
                    column: "hex".into(),
                },
            ),
        ] {
            assert_eq!(
                bind(json!({"geometry":mapping})).unwrap(),
                CsvSourceOptions::new(geometry, 0)
            );
        }
        assert_eq!(
            bind(json!({"geometry":{"type":"wkt","column":"g"},"srid":4326,"delimiter":"\t"}))
                .unwrap(),
            CsvSourceOptions {
                geometry: CsvGeometry::Wkt { column: "g".into() },
                srid: 4326,
                delimiter: b'\t'
            }
        );
        for options in [
            json!({}),
            json!({"geometry":null}),
            json!({"geometry":{}}),
            json!({"geometry":{"type":"point_xy","x":"X"}}),
            json!({"geometry":{"type":"point_xy","x":"X","y":"X"}}),
            json!({"geometry":{"type":"wkt","column":""}}),
            json!({"geometry":{"type":"wkt","column":1}}),
            json!({"geometry":{"type":"unknown"}}),
            json!({"geometry":{"type":"none"},"srid":4326}),
            json!({"geometry":{"type":"wkt","column":"g"},"srid":-1}),
            json!({"geometry":{"type":"wkt","column":"g"},"srid":1000000}),
            json!({"geometry":{"type":"wkt","column":"g"},"srid":true}),
            json!({"geometry":{"type":"wkt","column":"g"},"srid":1.0}),
            json!({"geometry":{"type":"none"},"delimiter":"é"}),
            json!({"geometry":{"type":"none"},"delimiter":"ab"}),
            json!({"geometry":{"type":"none"},"delimiter":" "}),
            json!({"geometry":{"type":"none"},"delimiter":"\""}),
            json!({"geometry":{"type":"none"},"delimiter":1}),
        ] {
            assert!(matches!(
                bind(options),
                Err(FileCatalogError::InvalidCsvMapping(_))
            ));
        }
        for options in [
            json!({"geometry":{"type":"none"},"typo":true}),
            json!({"geometry":{"type":"none","typo":true}}),
            json!({"geometry":{"type":"wkt","column":"g","x":"X"}}),
        ] {
            assert!(matches!(
                bind(options),
                Err(FileCatalogError::UnsupportedOption(_))
            ));
        }
    }

    #[test]
    fn csv_mappings_are_validated() {
        let invalid = [
            CsvSourceOptions::new(CsvGeometry::None, 4326),
            CsvSourceOptions::new(CsvGeometry::Wkt { column: "".into() }, 0),
            CsvSourceOptions::new(
                CsvGeometry::PointXy {
                    x: "a".into(),
                    y: "a".into(),
                },
                0,
            ),
            CsvSourceOptions::new(CsvGeometry::HexWkb { column: "g".into() }, -1),
            CsvSourceOptions::new(CsvGeometry::HexWkb { column: "g".into() }, 1_000_000),
            CsvSourceOptions {
                geometry: CsvGeometry::None,
                srid: 0,
                delimiter: b'"',
            },
            CsvSourceOptions {
                geometry: CsvGeometry::None,
                srid: 0,
                delimiter: b'\n',
            },
        ];
        for options in invalid {
            let mut catalog = LocalFileCatalog::new();
            assert!(
                matches!(
                    catalog.insert_csv("t", "/d/t.csv", options.clone()),
                    Err(FileCatalogError::InvalidCsvMapping(_))
                ),
                "{options:?}"
            );
        }
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_csv(
                "t",
                "/d/t.tsv",
                CsvSourceOptions {
                    geometry: CsvGeometry::Wkt { column: "g".into() },
                    srid: 3857,
                    delimiter: b'|',
                },
            )
            .unwrap();
    }

    #[test]
    fn osm_pbf_sources_require_exact_layers_and_unambiguous_format_selection() {
        use serde_json::json;
        for (path, format) in [
            ("/absent/map.osm.pbf", None),
            ("/absent/MAP.OSM.PBF", None),
            ("/absent/map.pbf", Some("osm_pbf")),
            ("/absent/data", Some("OSM_PBF")),
        ] {
            for layer in [
                "points",
                "lines",
                "multilinestrings",
                "multipolygons",
                "other_relations",
            ] {
                let mut catalog = LocalFileCatalog::new();
                catalog
                    .insert_file_source(
                        "public",
                        "source",
                        FileSource {
                            path: path.into(),
                            format: format.map(str::to_owned),
                            options: json!({"layer":layer}).as_object().unwrap().clone(),
                        },
                    )
                    .unwrap();
                let source = catalog.get(&FileRelation::new("source").unwrap()).unwrap();
                assert_eq!(source.format(), Some(LocalFileFormat::OsmPbf));
                assert_eq!(source.layer().unwrap().layer, layer);
            }
        }
        assert!(matches!(
            LocalFileFormat::resolve(Path::new("/absent/map.pbf"), None),
            Err(FileCatalogError::UnknownExtension(_))
        ));
        let mut catalog = LocalFileCatalog::new();
        assert!(matches!(
            catalog.insert_file("source", "/absent/map.osm.pbf"),
            Err(FileCatalogError::InvalidLayer(_))
        ));
        for options in [
            json!({}),
            json!({"layer":null}),
            json!({"layer":""}),
            json!({"layer":7}),
            json!({"layer":"a\0b"}),
        ] {
            assert!(matches!(
                catalog.insert_file_source(
                    "public",
                    "source",
                    FileSource {
                        path: "/absent/map.osm.pbf".into(),
                        format: None,
                        options: options.as_object().unwrap().clone(),
                    }
                ),
                Err(FileCatalogError::InvalidLayer(_))
            ));
        }
        assert!(matches!(
            catalog.insert_file_source(
                "public",
                "source",
                FileSource {
                    path: "/absent/map.osm.pbf".into(),
                    format: None,
                    options: json!({"layer":"points","layers":[]})
                        .as_object()
                        .unwrap()
                        .clone(),
                }
            ),
            Err(FileCatalogError::UnsupportedOption(_))
        ));
    }
}
