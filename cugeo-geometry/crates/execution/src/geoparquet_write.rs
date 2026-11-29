// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A [`GeoParquetWriteRequest`] rewrites one local Parquet relation as a
//! GeoParquet 1.1 file: selected attribute columns plus one WKB geometry
//! column, decoded on the device and re-encoded as ISO WKB with a per-row bbox
//! covering column and row-group statistics that bbox pruning reads back.
//! [`GeoParquetWritePlan::plan`] resolves the request against the source schema
//! without touching the device; the native runtime executes the plan
//! (`NativeGroupedRequestRuntime::write_geoparquet`).
//!
//! The device WKB decode keeps Z (the write does not request the XY
//! projection), and the writer emits Z rows as ISO Z WKB with `" Z"`
//! `geometry_types`. GeoParquet 1.1 cannot express M, so planning rejects a
//! GeoParquet column that declares M or ZM, and the native runtime rejects a
//! column whose WKB rows carry M or an unrecognized header (see
//! `reject_measured_ordinates`). Only planar edges are admitted, and the
//! source CRS form is preserved: an omitted crs (OGC:CRS84) stays omitted, an
//! explicit null or a plain-binary source (no CRS information) is written as
//! `"crs": null`, and a PROJJSON object is copied.

use std::{
    collections::BTreeSet,
    fmt,
    path::{Path, PathBuf},
};

/// Default covering column name (GeoParquet 1.1 convention for one geometry).
pub const DEFAULT_COVERING_NAME: &str = "bbox";

/// Which source columns become attribute columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeoParquetAttributes {
    /// Every column with a writable scalar type, except geometry columns and
    /// the written geometry's source column, in source order.
    AllScalar,
    /// Exactly these columns, in this order.
    Columns(Vec<String>),
}

/// The covering column written next to the geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeoParquetCovering {
    /// A bbox struct column named [`DEFAULT_COVERING_NAME`].
    Default,
    /// A bbox struct column with this name.
    Named(String),
    /// No covering column (the file is then not bbox-prunable).
    None,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeoParquetWriteRequest {
    /// Source Parquet file or dataset directory.
    pub source: PathBuf,
    /// Output GeoParquet file.
    pub output: PathBuf,
    /// Source column holding WKB (GeoParquet WKB or plain binary).
    pub geometry: String,
    pub attributes: GeoParquetAttributes,
    pub covering: GeoParquetCovering,
    /// Rows per chunk and row group; zero selects the native default.
    pub chunk_rows: u64,
    /// WKB bytes per chunk; zero selects the native bound (INT32_MAX bytes).
    pub chunk_bytes: u64,
    /// Replace an existing output file.
    pub replace: bool,
}

impl GeoParquetWriteRequest {
    /// A request writing every scalar attribute and a default covering.
    pub fn new(source: impl Into<PathBuf>, output: impl Into<PathBuf>, geometry: &str) -> Self {
        Self {
            source: source.into(),
            output: output.into(),
            geometry: geometry.to_owned(),
            attributes: GeoParquetAttributes::AllScalar,
            covering: GeoParquetCovering::Default,
            chunk_rows: 0,
            chunk_bytes: 0,
            replace: false,
        }
    }
}

/// Ordinate axes a GeoParquet column declares through `geometry_types`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoParquetAxes {
    Xy,
    Xyz,
    Xym,
    Xyzm,
}

/// A GeoParquet column's `edges`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoParquetEdges {
    /// Absent or `"planar"`.
    Planar,
    Spherical,
    /// Any other value.
    Other,
}

/// A GeoParquet column's `crs` member, as declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeoParquetSourceCrs {
    /// No `crs` member: OGC:CRS84.
    Omitted,
    /// `"crs": null`: unknown.
    Null,
    /// A PROJJSON object, verbatim.
    Object(String),
    /// Any other JSON value (not a GeoParquet 1.1 form).
    Other,
}

/// The `crs` the output declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeoParquetCrs {
    /// No `crs` member (the source omitted it: OGC:CRS84).
    Omitted,
    /// `"crs": null` (unknown, including every plain-binary source).
    Null,
    /// This PROJJSON object.
    Object(String),
}

/// What planning needs to know about one source column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeoParquetSourceColumn {
    pub name: String,
    /// Parquet binary (a WKB candidate).
    pub binary: bool,
    /// The column has a type the native table admits as a scalar attribute.
    pub writable: bool,
    /// GeoParquet geometry encoding when the source footer declares one.
    pub geometry_encoding: Option<String>,
    /// Declared axes, for a GeoParquet geometry column.
    pub geometry_axes: Option<GeoParquetAxes>,
    /// Declared edges, for a GeoParquet geometry column.
    pub edges: Option<GeoParquetEdges>,
    /// Declared crs, for a GeoParquet geometry column.
    pub crs: Option<GeoParquetSourceCrs>,
    pub srid: i32,
}

/// A resolved write: the exact read projection and output layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeoParquetWritePlan {
    pub source: PathBuf,
    pub output: PathBuf,
    /// Attribute columns in output order; the projection is these followed
    /// by the geometry column.
    pub attributes: Vec<String>,
    pub geometry: String,
    pub covering: Option<String>,
    /// The output crs form, derived from the source column.
    pub crs: GeoParquetCrs,
    pub srid: i32,
    pub chunk_rows: u64,
    pub chunk_bytes: u64,
    pub replace: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeoParquetWritePlanError {
    MissingColumn(String),
    GeometryNotWkb(String),
    NotWritable(String),
    GeometryAsAttribute(String),
    DuplicateName(String),
    EmptyName,
    OutputIsSource(PathBuf),
    /// The output path is not valid UTF-8, which the native writer takes.
    OutputNotUtf8(PathBuf),
    /// The source declares M ordinates, which GeoParquet 1.1 cannot express.
    MeasuredAxes(String),
    /// The source declares non-planar edges.
    NonPlanarEdges(String),
    /// The source crs is neither omitted, null nor a PROJJSON object.
    UnsupportedCrs(String),
}

impl fmt::Display for GeoParquetWritePlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingColumn(name) => write!(formatter, "source has no column {name:?}"),
            Self::GeometryNotWkb(name) => write!(
                formatter,
                "geometry column {name:?} is not WKB-encoded Parquet binary"
            ),
            Self::NotWritable(name) => write!(
                formatter,
                "attribute column {name:?} has no writable scalar type"
            ),
            Self::GeometryAsAttribute(name) => write!(
                formatter,
                "geometry column {name:?} cannot be written as a plain attribute"
            ),
            Self::DuplicateName(name) => write!(formatter, "output column {name:?} is duplicated"),
            Self::EmptyName => formatter.write_str("output column names must be non-empty"),
            Self::OutputIsSource(path) => write!(
                formatter,
                "output {} is the source being read",
                path.display()
            ),
            Self::OutputNotUtf8(path) => write!(
                formatter,
                "GeoParquet output path {} is not valid UTF-8",
                path.display()
            ),
            Self::MeasuredAxes(name) => write!(
                formatter,
                "MeasuredAxes: geometry column {name:?} declares M ordinates, which GeoParquet 1.1 cannot express"
            ),
            Self::NonPlanarEdges(name) => write!(
                formatter,
                "NonPlanarEdges: geometry column {name:?} declares non-planar edges"
            ),
            Self::UnsupportedCrs(name) => write!(
                formatter,
                "UnsupportedCrs: geometry column {name:?} declares a crs that is not null or a PROJJSON object"
            ),
        }
    }
}

impl GeoParquetWritePlanError {
    /// The refusal class of a source the writer cannot carry:
    /// [`crate::failure::RefusalClass::GEOPARQUET_WRITE_MEASURED_REFUSAL`]
    /// for [`Self::MeasuredAxes`],
    /// [`crate::failure::RefusalClass::GEOPARQUET_WRITE_EDGES_REFUSAL`] for
    /// [`Self::NonPlanarEdges`] and
    /// [`crate::failure::RefusalClass::GEOPARQUET_WRITE_CRS_REFUSAL`] for
    /// [`Self::UnsupportedCrs`]. Every other reason has none.
    #[cfg(feature = "cudf-request")]
    pub const fn refusal_class(&self) -> Option<crate::failure::RefusalClass> {
        match self {
            Self::MeasuredAxes(_) => {
                Some(crate::failure::RefusalClass::GEOPARQUET_WRITE_MEASURED_REFUSAL)
            }
            Self::NonPlanarEdges(_) => {
                Some(crate::failure::RefusalClass::GEOPARQUET_WRITE_EDGES_REFUSAL)
            }
            Self::UnsupportedCrs(_) => {
                Some(crate::failure::RefusalClass::GEOPARQUET_WRITE_CRS_REFUSAL)
            }
            _ => None,
        }
    }
}

impl std::error::Error for GeoParquetWritePlanError {}

fn same_file(left: &Path, right: &Path) -> bool {
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => left == right,
    }
}

impl GeoParquetWritePlan {
    /// Resolve `request` against the source columns (in source order).
    ///
    /// # Errors
    /// Returns a typed plan error for missing/invalid names or columns, non-WKB
    /// geometry, measured axes, nonplanar edges, unsupported CRS or output options.
    pub fn plan(
        request: &GeoParquetWriteRequest,
        columns: &[GeoParquetSourceColumn],
    ) -> Result<Self, GeoParquetWritePlanError> {
        let find = |name: &str| {
            columns
                .iter()
                .find(|column| column.name == name)
                .ok_or_else(|| GeoParquetWritePlanError::MissingColumn(name.to_owned()))
        };
        if request.geometry.is_empty() {
            return Err(GeoParquetWritePlanError::EmptyName);
        }
        let geometry = find(&request.geometry)?;
        if !geometry.binary
            || geometry
                .geometry_encoding
                .as_deref()
                .is_some_and(|encoding| encoding != "WKB")
        {
            return Err(GeoParquetWritePlanError::GeometryNotWkb(
                request.geometry.clone(),
            ));
        }
        if geometry
            .geometry_axes
            .is_some_and(|axes| matches!(axes, GeoParquetAxes::Xym | GeoParquetAxes::Xyzm))
        {
            return Err(GeoParquetWritePlanError::MeasuredAxes(
                request.geometry.clone(),
            ));
        }
        if geometry
            .edges
            .is_some_and(|edges| edges != GeoParquetEdges::Planar)
        {
            return Err(GeoParquetWritePlanError::NonPlanarEdges(
                request.geometry.clone(),
            ));
        }
        let crs = match &geometry.crs {
            None | Some(GeoParquetSourceCrs::Null) => GeoParquetCrs::Null,
            Some(GeoParquetSourceCrs::Omitted) => GeoParquetCrs::Omitted,
            Some(GeoParquetSourceCrs::Object(object)) => GeoParquetCrs::Object(object.clone()),
            Some(GeoParquetSourceCrs::Other) => {
                return Err(GeoParquetWritePlanError::UnsupportedCrs(
                    request.geometry.clone(),
                ))
            }
        };
        let attributes = match &request.attributes {
            GeoParquetAttributes::AllScalar => columns
                .iter()
                .filter(|column| {
                    column.writable
                        && column.geometry_encoding.is_none()
                        && column.name != request.geometry
                })
                .map(|column| column.name.clone())
                .collect(),
            GeoParquetAttributes::Columns(names) => {
                for name in names {
                    let column = find(name)?;
                    if column.geometry_encoding.is_some() || *name == request.geometry {
                        return Err(GeoParquetWritePlanError::GeometryAsAttribute(name.clone()));
                    }
                    if !column.writable {
                        return Err(GeoParquetWritePlanError::NotWritable(name.clone()));
                    }
                }
                names.clone()
            }
        };
        let covering = match &request.covering {
            GeoParquetCovering::Default => Some(DEFAULT_COVERING_NAME.to_owned()),
            GeoParquetCovering::Named(name) if name.is_empty() => {
                return Err(GeoParquetWritePlanError::EmptyName)
            }
            GeoParquetCovering::Named(name) => Some(name.clone()),
            GeoParquetCovering::None => None,
        };
        let mut names = BTreeSet::new();
        for name in attributes
            .iter()
            .chain(std::iter::once(&request.geometry))
            .chain(covering.iter())
        {
            if !names.insert(name.as_str()) {
                return Err(GeoParquetWritePlanError::DuplicateName(name.clone()));
            }
        }
        if request.output.to_str().is_none() {
            return Err(GeoParquetWritePlanError::OutputNotUtf8(
                request.output.clone(),
            ));
        }
        if same_file(&request.source, &request.output) {
            return Err(GeoParquetWritePlanError::OutputIsSource(
                request.output.clone(),
            ));
        }
        Ok(Self {
            source: request.source.clone(),
            output: request.output.clone(),
            attributes,
            geometry: request.geometry.clone(),
            covering,
            crs,
            srid: geometry.srid,
            chunk_rows: request.chunk_rows,
            chunk_bytes: request.chunk_bytes,
            replace: request.replace,
        })
    }

    /// The read projection: attributes, then the geometry column.
    pub fn projection(&self) -> impl Iterator<Item = &str> {
        self.attributes
            .iter()
            .map(String::as_str)
            .chain(std::iter::once(self.geometry.as_str()))
    }
}

/// What a completed write reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeoParquetWriteSummary {
    pub rows: u64,
    /// libcudf writes, each at least one row group.
    pub chunks: u64,
    pub wkb_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(
        name: &str,
        binary: bool,
        writable: bool,
        encoding: Option<&str>,
    ) -> GeoParquetSourceColumn {
        GeoParquetSourceColumn {
            name: name.to_owned(),
            binary,
            writable,
            geometry_encoding: encoding.map(str::to_owned),
            geometry_axes: encoding.map(|_| GeoParquetAxes::Xy),
            edges: encoding.map(|_| GeoParquetEdges::Planar),
            crs: encoding.map(|_| {
                GeoParquetSourceCrs::Object(r#"{"id":{"authority":"EPSG","code":4326}}"#.to_owned())
            }),
            srid: if encoding.is_some() { 4326 } else { 0 },
        }
    }

    fn schema() -> Vec<GeoParquetSourceColumn> {
        vec![
            column("id", false, true, None),
            column("geom", true, true, Some("WKB")),
            column("name", false, true, None),
            column("raw", true, true, None),
            column("nested", false, false, None),
            column("other_geom", true, true, Some("WKB")),
            column("pt", false, false, Some("point")),
        ]
    }

    #[test]
    fn default_plan_writes_scalar_attributes_and_a_bbox_covering() {
        let request = GeoParquetWriteRequest::new("/data/in.parquet", "/data/out.parquet", "geom");
        let plan = GeoParquetWritePlan::plan(&request, &schema()).unwrap();
        assert_eq!(plan.attributes, ["id", "name", "raw"]);
        assert_eq!(plan.covering.as_deref(), Some("bbox"));
        assert_eq!(plan.srid, 4326);
        assert!(matches!(&plan.crs, GeoParquetCrs::Object(crs) if crs.contains("4326")));
        assert_eq!(
            plan.projection().collect::<Vec<_>>(),
            ["id", "name", "raw", "geom"]
        );
    }

    #[test]
    fn plain_binary_is_a_wkb_source_and_explicit_attributes_keep_their_order() {
        let mut request = GeoParquetWriteRequest::new("/in", "/out", "raw");
        request.attributes = GeoParquetAttributes::Columns(vec!["name".into(), "id".into()]);
        request.covering = GeoParquetCovering::Named("raw_bbox".into());
        let plan = GeoParquetWritePlan::plan(&request, &schema()).unwrap();
        assert_eq!(plan.attributes, ["name", "id"]);
        assert_eq!(plan.covering.as_deref(), Some("raw_bbox"));
        // Plain binary carries no CRS information: written as null (unknown).
        assert_eq!(plan.crs, GeoParquetCrs::Null);
        request.covering = GeoParquetCovering::None;
        assert_eq!(
            GeoParquetWritePlan::plan(&request, &schema())
                .unwrap()
                .covering,
            None
        );
    }

    #[test]
    fn source_crs_forms_are_preserved() {
        let request = GeoParquetWriteRequest::new("/in", "/out", "geom");
        let with_crs = |crs| {
            let mut columns = schema();
            columns[1].crs = Some(crs);
            GeoParquetWritePlan::plan(&request, &columns)
        };
        assert_eq!(
            with_crs(GeoParquetSourceCrs::Omitted).unwrap().crs,
            GeoParquetCrs::Omitted
        );
        assert_eq!(
            with_crs(GeoParquetSourceCrs::Null).unwrap().crs,
            GeoParquetCrs::Null
        );
        assert_eq!(
            with_crs(GeoParquetSourceCrs::Other).unwrap_err(),
            GeoParquetWritePlanError::UnsupportedCrs("geom".into())
        );
    }

    #[test]
    fn only_planar_xy_and_xyz_sources_are_admitted() {
        let request = GeoParquetWriteRequest::new("/in", "/out", "geom");
        let mut columns = schema();
        columns[1].geometry_axes = Some(GeoParquetAxes::Xyz);
        assert_eq!(
            GeoParquetWritePlan::plan(&request, &columns)
                .unwrap()
                .geometry,
            "geom"
        );
        for axes in [GeoParquetAxes::Xym, GeoParquetAxes::Xyzm] {
            let mut columns = schema();
            columns[1].geometry_axes = Some(axes);
            assert_eq!(
                GeoParquetWritePlan::plan(&request, &columns).unwrap_err(),
                GeoParquetWritePlanError::MeasuredAxes("geom".into())
            );
        }
        for edges in [GeoParquetEdges::Spherical, GeoParquetEdges::Other] {
            let mut columns = schema();
            columns[1].edges = Some(edges);
            assert_eq!(
                GeoParquetWritePlan::plan(&request, &columns).unwrap_err(),
                GeoParquetWritePlanError::NonPlanarEdges("geom".into())
            );
        }
    }

    #[test]
    fn planning_fails_closed() {
        let plan = |request: &GeoParquetWriteRequest| GeoParquetWritePlan::plan(request, &schema());
        let base = GeoParquetWriteRequest::new("/in", "/out", "geom");
        let with = |edit: &dyn Fn(&mut GeoParquetWriteRequest)| {
            let mut request = base.clone();
            edit(&mut request);
            plan(&request).unwrap_err()
        };
        assert_eq!(
            with(&|r| r.geometry = "missing".into()),
            GeoParquetWritePlanError::MissingColumn("missing".into())
        );
        assert_eq!(
            with(&|r| r.geometry = "name".into()),
            GeoParquetWritePlanError::GeometryNotWkb("name".into())
        );
        assert_eq!(
            with(&|r| r.geometry = "pt".into()),
            GeoParquetWritePlanError::GeometryNotWkb("pt".into())
        );
        assert_eq!(
            with(&|r| r.attributes = GeoParquetAttributes::Columns(vec!["nested".into()])),
            GeoParquetWritePlanError::NotWritable("nested".into())
        );
        assert_eq!(
            with(&|r| r.attributes = GeoParquetAttributes::Columns(vec!["other_geom".into()])),
            GeoParquetWritePlanError::GeometryAsAttribute("other_geom".into())
        );
        assert_eq!(
            with(&|r| r.attributes = GeoParquetAttributes::Columns(vec!["geom".into()])),
            GeoParquetWritePlanError::GeometryAsAttribute("geom".into())
        );
        assert_eq!(
            with(&|r| r.attributes = GeoParquetAttributes::Columns(vec!["id".into(), "id".into()])),
            GeoParquetWritePlanError::DuplicateName("id".into())
        );
        assert_eq!(
            with(&|r| r.covering = GeoParquetCovering::Named("name".into())),
            GeoParquetWritePlanError::DuplicateName("name".into())
        );
        assert_eq!(
            with(&|r| r.covering = GeoParquetCovering::Named(String::new())),
            GeoParquetWritePlanError::EmptyName
        );
        assert_eq!(
            with(&|r| r.output = "/in".into()),
            GeoParquetWritePlanError::OutputIsSource("/in".into())
        );
    }
}
