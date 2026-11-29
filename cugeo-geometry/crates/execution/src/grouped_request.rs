// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native request values shared by local-file execution: the
//! projected-input and host-result carriers that cross the
//! [`crate::file_query::FileQueryRuntime`] seam, the loaded
//! image's implementation identity, and the request limits the native context
//! is created with. SQL planning and the request choreography belong to
//! [`crate::file_query`].

use crate::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_MAX_ROWS,
        CUGEO_GEOMETRY_CUDF_MAX_STREAMED_ROWS,
    },
    data::{HostColumnValues, InputId},
    planning::{
        physical::{
            capability::{
                CapabilityError, CapabilityLimits, CountLowering, ImplementationIdentity,
            },
            contract::{ContractTarget, ResultGeometryEncoding},
        },
        GeometrySourceEncoding,
    },
};
use cugeo_geometry_plan::{Field, FieldId, RelationId};
use std::collections::BTreeMap;

/// Request limits that must agree with the bootstrapped native context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedRequestLimits {
    /// Rows of one materialized table: a complete input or one streamed
    /// chunk. This is the native context row envelope, at most
    /// [`CUGEO_GEOMETRY_CUDF_MAX_ROWS`].
    pub maximum_rows_per_input: u64,
    pub maximum_distinct_keys: u64,
    /// Total rows of one input streamed in chunks, at most
    /// [`CUGEO_GEOMETRY_CUDF_MAX_STREAMED_ROWS`].
    pub maximum_streamed_rows_per_input: u64,
}

impl Default for GroupedRequestLimits {
    fn default() -> Self {
        Self {
            maximum_rows_per_input: CUGEO_GEOMETRY_CUDF_MAX_ROWS,
            maximum_distinct_keys: CUGEO_GEOMETRY_CUDF_MAX_ROWS,
            maximum_streamed_rows_per_input: CUGEO_GEOMETRY_CUDF_MAX_STREAMED_ROWS,
        }
    }
}

/// Decode role of one geometry column of a relation in the admitted grouped
/// graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupedInputRole {
    Points,
    Regions,
    /// A resident stage-program constant source: decoded once with the
    /// family-discovering decode kind; the consuming stage dispatches on the
    /// observed family.
    Any,
}

/// Exact canonical projection the physical scanner must produce.
///
/// This contains schema and lineage facts only. It deliberately contains no
/// host buffers, file paths, or backend-specific handles. A source catalog
/// resolves [`Self::relation`] to an opaque physical descriptor and the runtime
/// loads this projection directly into its native table representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupedGeometryProjection {
    field: FieldId,
    policy: cugeo_geometry_plan::functions::WkbDecodePolicy,
    encoding: GeometrySourceEncoding,
    value_type: cugeo_geometry_plan::ValueType,
    /// The decode this column's consumers require.
    role: GroupedInputRole,
    /// Declared GeoParquet family mask (`CUGEO_GEOMETRY_CUDF_FAMILY_*`), 0 = undeclared.
    declared_family_mask: u32,
    /// The spatial operators consuming the decoded rows (stage programs).
    consumer: Option<String>,
    /// The loaded input also keeps the WKB column (a Read reads it raw).
    keeps_wkb: bool,
    /// The decoded rows reach a result geometry that keeps their Z and M.
    keeps_axes: bool,
    checked_point_xy: bool,
    /// Every read of the column in the query is `ST_GeomFromWKB`.
    geom_from_wkb_only: bool,
    geography_only: bool,
}

impl GroupedGeometryProjection {
    pub(crate) fn new(
        field: FieldId,
        encoding: GeometrySourceEncoding,
        value_type: cugeo_geometry_plan::ValueType,
        role: GroupedInputRole,
    ) -> Self {
        Self {
            field,
            policy: cugeo_geometry_plan::functions::WkbDecodePolicy::Unary,
            encoding,
            value_type,
            role,
            declared_family_mask: 0,
            consumer: None,
            keeps_wkb: false,
            keeps_axes: false,
            checked_point_xy: false,
            geom_from_wkb_only: false,
            geography_only: false,
        }
    }

    pub(crate) fn with_policy(
        mut self,
        policy: cugeo_geometry_plan::functions::WkbDecodePolicy,
    ) -> Self {
        self.policy = policy;
        self
    }

    pub const fn policy(&self) -> cugeo_geometry_plan::functions::WkbDecodePolicy {
        self.policy
    }

    /// Whether decoding overrides the encoded or declared SRID with a literal,
    /// including zero, without transforming coordinates.
    pub const fn has_explicit_srid(&self) -> bool {
        matches!(
            self.policy,
            cugeo_geometry_plan::functions::WkbDecodePolicy::Explicit { .. }
        )
    }

    /// This projection, loading the WKB column beside its decoded geometry.
    pub(crate) const fn with_kept_wkb(mut self) -> Self {
        self.keeps_wkb = true;
        self
    }

    /// Whether the loaded input carries the WKB column as well as the
    /// geometry decoded from it (both under the field's id).
    pub const fn keeps_wkb(&self) -> bool {
        self.keeps_wkb
    }

    /// The source decoder must check original families and axes before projection.
    pub const fn checked_point_xy(&self) -> bool {
        self.checked_point_xy
    }

    /// The spatial operators consuming the decoded rows, e.g.
    /// `spatial:dwithin`; a decode failure names them as the operation that
    /// cannot execute the row. `None` when unknown.
    pub fn consumer(&self) -> Option<&str> {
        self.consumer.as_deref()
    }

    /// Whether source loading retains the dimensions of geography values or explicit construction.
    pub fn preserves_geography_axes(&self) -> bool {
        self.geography_only
            || matches!(
                self.value_type.data,
                cugeo_geometry_plan::DataType::Geography(_)
            )
    }

    /// Whether the decoded rows reach a result geometry that keeps their Z
    /// and M ordinates (the column itself, or an overlay of it), so a decode
    /// that projects them to planar XY must refuse records with Z or M.
    pub const fn keeps_axes(&self) -> bool {
        self.keeps_axes
    }

    /// This projection with a declared GeoParquet family mask (0 = undeclared).
    pub(crate) const fn with_declared_family_mask(mut self, mask: u32) -> Self {
        self.declared_family_mask = mask;
        self
    }

    /// Declared GeoParquet families the decoded rows must stay within
    /// (`CUGEO_GEOMETRY_CUDF_DATA_CONTRACT` otherwise); 0 when undeclared.
    pub const fn declared_family_mask(&self) -> u32 {
        self.declared_family_mask
    }

    pub const fn field(&self) -> FieldId {
        self.field
    }

    pub const fn encoding(&self) -> GeometrySourceEncoding {
        self.encoding
    }

    pub fn value_type(&self) -> &cugeo_geometry_plan::ValueType {
        &self.value_type
    }

    /// The decode role of this column: one input may decode Point, region
    /// and family-discovering columns side by side.
    pub const fn role(&self) -> GroupedInputRole {
        self.role
    }
}

/// The table one source loads for its canonical Reads: the source
/// ([`Self::relation`], the catalog key and the loaded table's input ID) and
/// row domain, the Reads that bind the table ([`Self::reads`]), and the fields
/// and decodes of those Reads together. Each Read binds the table as its own
/// execution input and reads only its own fields of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupedInputProjection {
    relation: InputId,
    reads: Vec<RelationId>,
    row_domain: String,
    fields: Vec<Field>,
    geometries: Vec<GroupedGeometryProjection>,
    wkb_declarations: Vec<(FieldId, u32)>,
    grouping_fields: Vec<FieldId>,
    row_filter: Option<ProjectionRowFilter>,
    bbox_prune: Option<ProjectionBboxPrune>,
    streamable: bool,
    partitionable: bool,
    unread: bool,
}

/// A SQL TRUE filter that the planner proved may be evaluated by the scan.
///
/// It is attached only when the read's sole consumer is a Filter whose
/// condition implies `field = literal` (byte-wise text equality, or integer
/// equality over an Int32 or Int64 field), so reading only the matching rows,
/// in original order, is observationally identical to reading every row and
/// filtering. NULL never equals the literal. The loaded input is then a
/// filtered row domain whose rows keep their original source row identities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionRowFilter {
    field: FieldId,
    literal: RowFilterLiteral,
}

/// The literal a [`ProjectionRowFilter`] compares its field with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowFilterLiteral {
    /// Byte-wise UTF-8 text.
    Text(String),
    /// An exact integer; a value outside the field type's range matches no row.
    Integer(i64),
}

/// A finite `[xmin, ymin, xmax, ymax]` planar envelope that bounds every
/// row whose `field` geometry can satisfy the Read's sole Filter consumer.
/// Only whole Parquet row groups proved disjoint may be dropped; the Filter
/// still evaluates the exact predicate. No other operator may read the
/// unfiltered row domain. `field` must be projected.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionBboxPrune {
    field: FieldId,
    envelope: [f64; 4],
}

impl ProjectionBboxPrune {
    /// `None` unless the envelope is finite with `min <= max` on both axes.
    pub(crate) fn new(field: FieldId, envelope: [f64; 4]) -> Option<Self> {
        let [xmin, ymin, xmax, ymax] = envelope;
        (envelope.iter().all(|value| value.is_finite()) && xmin <= xmax && ymin <= ymax)
            .then_some(Self { field, envelope })
    }

    pub fn field(&self) -> FieldId {
        self.field
    }

    pub fn envelope(&self) -> [f64; 4] {
        self.envelope
    }
}

// The envelope is finite by construction, so equality is reflexive.
impl Eq for ProjectionBboxPrune {}

impl ProjectionRowFilter {
    pub(crate) fn text_equal(field: FieldId, literal: String) -> Self {
        Self {
            field,
            literal: RowFilterLiteral::Text(literal),
        }
    }

    pub(crate) fn integer_equal(field: FieldId, literal: i64) -> Self {
        Self {
            field,
            literal: RowFilterLiteral::Integer(literal),
        }
    }

    pub fn field(&self) -> FieldId {
        self.field
    }

    pub fn literal(&self) -> &RowFilterLiteral {
        &self.literal
    }
}

impl GroupedInputProjection {
    #[cfg(test)]
    pub(crate) fn discovering_families(mut self) -> Self {
        for geometry in &mut self.geometries {
            geometry.role = GroupedInputRole::Any;
        }
        self
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        relation: InputId,
        reads: Vec<RelationId>,
        row_domain: impl Into<String>,
        role: GroupedInputRole,
        fields: Vec<Field>,
        geometry_field: FieldId,
        geometry_encoding: GeometrySourceEncoding,
        geometry_type: cugeo_geometry_plan::ValueType,
        grouping_fields: Vec<FieldId>,
    ) -> Self {
        Self::with_geometries(
            relation,
            reads,
            row_domain,
            fields,
            vec![GroupedGeometryProjection::new(
                geometry_field,
                geometry_encoding,
                geometry_type,
                role,
            )],
            grouping_fields,
        )
    }

    pub(crate) fn with_geometries(
        relation: InputId,
        reads: Vec<RelationId>,
        row_domain: impl Into<String>,
        fields: Vec<Field>,
        geometries: Vec<GroupedGeometryProjection>,
        grouping_fields: Vec<FieldId>,
    ) -> Self {
        Self {
            relation,
            reads,
            row_domain: row_domain.into(),
            fields,
            geometries,
            wkb_declarations: Vec::new(),
            grouping_fields,
            row_filter: None,
            bbox_prune: None,
            streamable: false,
            partitionable: false,
            unread: false,
        }
    }

    /// Attach a planner-proven scan filter. The filter field must be one of
    /// the projected fields.
    pub(crate) fn with_row_filter(mut self, filter: ProjectionRowFilter) -> Self {
        self.row_filter = Some(filter);
        self
    }

    pub fn row_filter(&self) -> Option<&ProjectionRowFilter> {
        self.row_filter.as_ref()
    }

    /// Attach a planner-proven row-group prune. Its geometry field must be
    /// one of the projected fields. A streamed scan reads its planned row
    /// ranges unpruned.
    pub(crate) fn with_bbox_prune(mut self, prune: ProjectionBboxPrune) -> Self {
        self.bbox_prune = Some(prune);
        self
    }

    pub fn bbox_prune(&self) -> Option<&ProjectionBboxPrune> {
        self.bbox_prune.as_ref()
    }

    /// Attach declared GeoParquet families to the geometry projections of
    /// this input: `declared(source column name)` is the declared mask.
    pub(crate) fn with_declared_families(mut self, declared: impl Fn(&str) -> Option<u32>) -> Self {
        self.wkb_declarations = self
            .fields
            .iter()
            .filter(|field| field.value_type.data == cugeo_geometry_plan::DataType::Binary)
            .filter_map(|field| {
                declared(&field.name)
                    .filter(|mask| *mask != 0)
                    .map(|mask| (field.id, mask))
            })
            .collect();
        for geometry in &mut self.geometries {
            if let Some(field) = self.fields.iter().find(|field| field.id == geometry.field) {
                *geometry = geometry
                    .clone()
                    .with_declared_family_mask(declared(&field.name).unwrap_or(0));
            }
        }
        self
    }

    pub fn wkb_declarations(&self) -> &[(FieldId, u32)] {
        &self.wkb_declarations
    }

    /// Attach the consuming spatial operators to the geometry projections of
    /// this input: `consumer(source column name)`.
    pub(crate) fn with_consumers(mut self, consumer: impl Fn(&str) -> Option<String>) -> Self {
        for geometry in &mut self.geometries {
            if let Some(field) = self.fields.iter().find(|field| field.id == geometry.field) {
                geometry.consumer = consumer(&field.name);
            }
        }
        self
    }

    /// Mark the geometry projections of this input every read of which in
    /// the query is `ST_GeomFromWKB`: `only(source column name)`.
    pub(crate) fn with_geom_from_wkb_only(mut self, only: impl Fn(&str) -> bool) -> Self {
        for geometry in &mut self.geometries {
            if let Some(field) = self.fields.iter().find(|field| field.id == geometry.field) {
                geometry.geom_from_wkb_only = only(&field.name);
            }
        }
        self
    }

    pub(crate) fn with_geography_only(mut self, only: impl Fn(&str) -> bool) -> Self {
        for geometry in &mut self.geometries {
            if let Some(field) = self.fields.iter().find(|field| field.id == geometry.field) {
                geometry.geography_only = only(&field.name);
            }
        }
        self
    }

    /// Mark the geometry projections of this input whose decoded rows reach
    /// a result geometry keeping Z and M: `keeps(source column name)`.
    pub(crate) fn with_kept_axes(mut self, keeps: impl Fn(&str) -> bool) -> Self {
        for geometry in &mut self.geometries {
            if let Some(field) = self.fields.iter().find(|field| field.id == geometry.field) {
                geometry.keeps_axes = keeps(&field.name);
            }
        }
        self
    }

    pub(crate) fn with_checked_point_xy(mut self, checked: impl Fn(&str) -> bool) -> Self {
        for geometry in &mut self.geometries {
            if let Some(field) = self.fields.iter().find(|field| field.id == geometry.field) {
                geometry.checked_point_xy = checked(&field.name);
            }
        }
        self
    }

    /// Mark this input as streamable: the planner recognized a physical shape
    /// whose execution reduces this input's rows into mergeable state, so a
    /// runtime may scan it as contiguous bounded row-range chunks instead of
    /// materializing it whole. Resident inputs are never marked.
    pub(crate) fn with_streaming(mut self) -> Self {
        self.streamable = true;
        self
    }

    pub const fn streamable(&self) -> bool {
        self.streamable
    }

    /// Mark this input as partitionable: the planner proved the stage program
    /// reads it only as the region input of stages that accept row-range
    /// partitions, so a runtime that cannot hold it resident may pass it as
    /// partitions instead. Streamable inputs are never marked.
    pub(crate) fn with_partitioning(mut self) -> Self {
        self.partitionable = true;
        self
    }

    pub const fn partitionable(&self) -> bool {
        self.partitionable
    }

    /// Mark this input as read by no executed stage (every consumer chain
    /// from its Reads passes a LIMIT 0). It loads as zero rows of its row
    /// domain where the runtime loads its source so
    /// ([`crate::file_query::FileQueryRuntime::loads_unread_as_zero_rows`]):
    /// none of its rows is read or decoded, and a bbox prune does not
    /// apply; elsewhere it loads whole, under its bbox prune. Never marked
    /// with streaming, partitioning or a scan filter.
    pub(crate) fn with_unread(mut self) -> Self {
        self.unread = true;
        self
    }

    pub const fn unread(&self) -> bool {
        self.unread
    }

    /// Whether the decode admits malformed rows with separate rejections:
    /// typed Geometry, or Binary WKB read only through ST_GeomFromWKB.
    /// The native field/decode evaluator consumes the rejection only when
    /// demanded; an enclosing LIMIT uses the shared row-error owner.
    pub fn admits_malformed_rows(&self, geometry: &GroupedGeometryProjection) -> bool {
        geometry.encoding() == GeometrySourceEncoding::NativeGeometry
            || (geometry.encoding() == GeometrySourceEncoding::Wkb && geometry.geom_from_wkb_only)
    }

    /// Whether a malformed row the decode of `geometry` fails on is a
    /// missing capability rather than an input error: a WKB-encoded Binary
    /// field the query also reads other than through ST_GeomFromWKB (a NULL
    /// test, COUNT, a result column), whose decode admits no malformed row
    /// ([`Self::admits_malformed_rows`]) although PostgreSQL decodes only the
    /// rows it evaluates ST_GeomFromWKB on.
    pub fn refuses_malformed_rows(&self, geometry: &GroupedGeometryProjection) -> bool {
        geometry.encoding() == GeometrySourceEncoding::Wkb && !geometry.geom_from_wkb_only
    }

    pub fn relation(&self) -> &InputId {
        &self.relation
    }

    /// The canonical Reads that bind the loaded table, in plan order: each
    /// Read's relation ID is the subject of its READ operation and its
    /// execution input's `read_id`.
    pub fn reads(&self) -> &[RelationId] {
        &self.reads
    }

    pub fn row_domain(&self) -> &str {
        &self.row_domain
    }

    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub fn geometry_field(&self) -> FieldId {
        self.geometries[0].field
    }

    pub fn geometry_encoding(&self) -> GeometrySourceEncoding {
        self.geometries[0].encoding
    }

    pub fn geometry_type(&self) -> &cugeo_geometry_plan::ValueType {
        &self.geometries[0].value_type
    }

    pub fn geometries(&self) -> &[GroupedGeometryProjection] {
        &self.geometries
    }

    pub fn grouping_fields(&self) -> &[FieldId] {
        &self.grouping_fields
    }

    /// Whether a complete table loaded for `self` is the table a load for
    /// `other` would make: the same input, row domain, fields and geometry
    /// decodes, neither narrowed by a row filter or bbox prune, and `other`'s
    /// Reads each one of `self`'s. Such a table, bound to `other`'s Reads
    /// alone, stands for `other`'s load.
    pub fn loads_same_table(&self, other: &Self) -> bool {
        fn same<T: PartialEq>(left: &[T], right: &[T]) -> bool {
            left.len() == right.len() && right.iter().all(|item| left.contains(item))
        }
        self.relation == other.relation
            && self.row_domain == other.row_domain
            && [self, other].iter().all(|projection| {
                projection.row_filter.is_none() && projection.bbox_prune.is_none()
            })
            && other.reads.iter().all(|read| self.reads.contains(read))
            && same(&self.fields, &other.fields)
            && same(&self.geometries, &other.geometries)
    }
}

/// Physical sources for canonical relations used by one request.
///
/// `LocalFileCatalog` implements this boundary by returning a cloneable opaque
/// dataset descriptor. Resolution must not read or decode column populations.
pub trait GroupedSourceCatalog {
    type Source;

    fn resolve(&self, relation: &InputId) -> Option<Self::Source>;

    /// Known physical source rows before filters, or `None` when metadata
    /// does not provide a count. This must not read column populations.
    fn row_count(&self, _relation: &InputId) -> Option<u64> {
        None
    }

    /// Whether the source's reader pushes a planned exact scan filter down.
    /// A source that cannot is read completely; the plan's Filter still
    /// selects the same rows.
    fn pushes_row_filter(_source: &Self::Source) -> bool {
        true
    }

    /// Whether the source's reader prunes row groups by the bounds of its
    /// geometry column `column` (a GeoParquet bbox covering or native Point
    /// encoding with planar edges). A planned prune on any other column reads
    /// every row group, so it does not narrow the scan.
    fn prunes_bbox(_source: &Self::Source, _column: &str) -> bool {
        false
    }

    /// SRID assured for one-argument Binary decode by a field's declared WKB
    /// encoding. A demanded record contradicting it must fail decode.
    /// Missing encoding evidence returns `None`.
    fn wkb_srid(_source: &Self::Source, _column: &str) -> Option<i32> {
        None
    }

    /// Whether the source's reader loads a Binary geometry column as its WKB
    /// bytes, so a column only `spatial:is_empty` decodes may be loaded
    /// undecoded. A source whose geometry has no WKB form decodes it.
    fn carries_wkb(_source: &Self::Source) -> bool {
        true
    }
}

impl GroupedSourceCatalog for crate::source::BoundFileCatalog {
    type Source = crate::source::BoundParquetSource;

    fn resolve(&self, relation: &InputId) -> Option<Self::Source> {
        self.get(relation).cloned()
    }

    fn row_count(&self, relation: &InputId) -> Option<u64> {
        self.get(relation)?.row_count()
    }

    /// Only Parquet reads filter rows. A Shapefile read is complete, a
    /// FlatGeobuf read complete or an R-tree selection, and a registered
    /// table is read whole; the Filter selects.
    fn pushes_row_filter(source: &Self::Source) -> bool {
        source.format() == Some(crate::source::LocalFileFormat::Parquet)
    }

    /// Discovery records the columns the Parquet reader reports prunable.
    fn prunes_bbox(source: &Self::Source, column: &str) -> bool {
        source.bbox_prunable(column)
    }

    fn wkb_srid(source: &Self::Source, column: &str) -> Option<i32> {
        source.wkb_srid(column)
    }

    /// Parquet and registered tables keep WKB: Shapefile, FlatGeobuf,
    /// GeoJSON and CSV geometry is decoded from its own encoding.
    fn carries_wkb(source: &Self::Source) -> bool {
        source.registered().is_some()
            || source.format() == Some(crate::source::LocalFileFormat::Parquet)
    }
}

/// Native table plus scanner-observed identity and schema facts.
///
/// The adapter validates these facts before execution. A projected Parquet
/// reader constructs this only after it has produced the requested native
/// columns and geometry representation.
pub struct GroupedLoadedInput<T> {
    table: T,
    relation: InputId,
    reads: Vec<RelationId>,
    row_domain: String,
    row_count: u64,
    fields: Vec<Field>,
}

impl<T> GroupedLoadedInput<T> {
    pub fn new(
        table: T,
        relation: InputId,
        reads: Vec<RelationId>,
        row_domain: impl Into<String>,
        row_count: u64,
        fields: Vec<Field>,
    ) -> Self {
        Self {
            table,
            relation,
            reads,
            row_domain: row_domain.into(),
            row_count,
            fields,
        }
    }

    pub fn relation(&self) -> &InputId {
        &self.relation
    }

    /// The canonical Reads that bind the loaded table.
    pub fn reads(&self) -> &[RelationId] {
        &self.reads
    }

    pub fn row_domain(&self) -> &str {
        &self.row_domain
    }

    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub(crate) fn into_table(self) -> T {
        self.table
    }
}

/// One copied typed host column returned by the native runtime.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedHostColumn {
    field: Field,
    values: HostColumnValues,
    validity: Option<Vec<u8>>,
    geometry_encoding: Option<ResultGeometryEncoding>,
}

impl GroupedHostColumn {
    /// A column; a Geometry column's values are EWKB unless
    /// [`Self::with_geometry_encoding`] says otherwise.
    pub fn new(field: Field, values: HostColumnValues, validity: Option<Vec<u8>>) -> Self {
        let geometry_encoding = matches!(
            field.value_type.data,
            cugeo_geometry_plan::DataType::Geometry(_)
                | cugeo_geometry_plan::DataType::Geography(_)
        )
        .then_some(ResultGeometryEncoding::Ewkb);
        Self {
            field,
            values,
            validity,
            geometry_encoding,
        }
    }

    /// This Geometry column with values in `encoding`; any other column
    /// unchanged.
    pub fn with_geometry_encoding(mut self, encoding: ResultGeometryEncoding) -> Self {
        if self.geometry_encoding.is_some() {
            self.geometry_encoding = Some(encoding);
        }
        self
    }

    /// The encoding of a Geometry column's values; None for other columns.
    pub fn geometry_encoding(&self) -> Option<ResultGeometryEncoding> {
        self.geometry_encoding
    }

    pub fn field(&self) -> &Field {
        &self.field
    }

    pub fn values(&self) -> &HostColumnValues {
        &self.values
    }

    pub fn int64_values(&self) -> Option<&[i64]> {
        match &self.values {
            HostColumnValues::Int64(values) => Some(values),
            _ => None,
        }
    }

    pub fn text_values(&self) -> Option<&[String]> {
        match &self.values {
            HostColumnValues::Text(values) => Some(values),
            _ => None,
        }
    }

    pub fn validity(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }
}

/// Validated host-visible result of one complete warm-process request.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedHostResult {
    row_count: u64,
    columns: Vec<GroupedHostColumn>,
}

impl GroupedHostResult {
    pub fn new(row_count: u64, columns: Vec<GroupedHostColumn>) -> Self {
        Self { row_count, columns }
    }

    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    pub fn columns(&self) -> &[GroupedHostColumn] {
        &self.columns
    }
}

/// The semantic profiles a loaded cugeo-geometry-cudf image implements: its stage
/// programs answer with the pinned planar geometry meaning.
pub(crate) fn cugeo_geometry_cudf_profiles(
) -> [(&'static str, cugeo_geometry_plan::ContentDigest); 1] {
    let postgis = cugeo_geometry_plan::catalog::Profile::Postgis;
    [(postgis.id(), postgis.digest())]
}

/// The implementation identity a program lowered for the loaded cugeo-geometry-cudf
/// image carries on every stage: the image's complete backend digest and the
/// profiles the image implements ([`cugeo_geometry_cudf_profiles`]). Lowering a plan
/// under another profile onto it fails verification with
/// `SemanticProfileMismatch`.
///
/// Native compilation and execution perform admission separately.
///
/// # Errors
/// Returns `CapabilityError` if the generated implementation identity or its
/// limits/profile declarations fail validation.
pub fn grouped_implementation_identity(
    complete_backend_digest: CugeoGeometryCudfDigest256,
    capability_limits: CapabilityLimits,
) -> Result<ImplementationIdentity, CapabilityError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut digest = String::with_capacity(64);
    for byte in complete_backend_digest.bytes {
        digest.push(char::from(HEX[usize::from(byte >> 4)]));
        digest.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    ImplementationIdentity::try_new(
        "cugeo-geometry-cudf",
        "native-grouped-request",
        1,
        &digest,
        "spatial-cudf-v1",
        cugeo_geometry_cudf_profiles(),
        BTreeMap::new(),
        BTreeMap::from([("loaded-libcugeo-geometry-cudf".into(), digest.clone())]),
        capability_limits,
    )
}

pub(crate) fn phase4_contract_target() -> ContractTarget {
    let base = ContractTarget::default();
    ContractTarget::try_new(
        base.residency(),
        base.fixed_width_layout(),
        base.text_layout(),
        base.geometry_layout(),
        base.opaque_layout(),
        base.stream(),
        base.synchronization(),
        base.intermediate_resources(),
        base.result_resources(),
        CountLowering::SignedInt64SumOfOnes,
        base.count_valid_lowering(),
    )
    .expect("fixed Phase 4 contract target")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::physical::{ir::PhysicalLimits, lower_with_options};
    use cugeo_geometry_plan::{Family, InputSchema, Shape, ValueType};
    use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlTable};

    /// The rule by which a retry keeps a loaded table for another binding
    /// (`file_query::attempt`): a table loaded for two Reads is the table of
    /// one of them with the same fields and geometry decodes, and of no
    /// table that differs from it in input, row domain, a Read, a field or a
    /// geometry decode (one more, one fewer or another), nor one where either
    /// table carries a row filter or bbox prune.
    #[test]
    fn a_projection_loads_the_same_table_only_for_equal_columns() {
        let field = |id, name: &str, value_type| Field {
            id: FieldId(id),
            name: name.into(),
            value_type,
        };
        let origin = field(1, "origin", ValueType::binary(true));
        let rider = field(2, "rider", ValueType::text(false));
        let fare = field(3, "fare", ValueType::int64(false));
        let projection = |relation: &str, reads: &[u32], row_domain: &str, fields: &[&Field]| {
            GroupedInputProjection::new(
                InputId::try_new(relation.to_owned()).unwrap(),
                reads.iter().copied().map(RelationId).collect(),
                row_domain,
                GroupedInputRole::Points,
                fields.iter().copied().cloned().collect(),
                FieldId(1),
                GeometrySourceEncoding::Wkb,
                ValueType::geometry([Family::Point], true),
                Vec::new(),
            )
        };
        let shared = projection("rides", &[1, 2], "ride-rows", &[&origin, &rider]);
        let partner = projection("rides", &[2], "ride-rows", &[&rider, &origin]);
        assert!(shared.loads_same_table(&partner));
        let with_decodes = |projection: &GroupedInputProjection, geometries| {
            GroupedInputProjection::with_geometries(
                projection.relation().clone(),
                projection.reads().to_vec(),
                projection.row_domain(),
                projection.fields().to_vec(),
                geometries,
                Vec::new(),
            )
        };
        let filter = ProjectionRowFilter::text_equal(FieldId(2), "r1".into());
        let prune = ProjectionBboxPrune::new(FieldId(1), [0.0, 0.0, 1.0, 1.0]).unwrap();
        let depot = field(4, "depot", ValueType::text(false));
        let differing = [
            (
                "input",
                projection("trips", &[2], "ride-rows", &[&origin, &rider]),
            ),
            (
                "row domain",
                projection("rides", &[2], "trip-rows", &[&origin, &rider]),
            ),
            (
                "Read",
                projection("rides", &[3], "ride-rows", &[&origin, &rider]),
            ),
            (
                "field",
                projection("rides", &[2], "ride-rows", &[&origin, &depot]),
            ),
            (
                "fewer fields",
                projection("rides", &[2], "ride-rows", &[&origin]),
            ),
            (
                "more fields",
                projection("rides", &[2], "ride-rows", &[&origin, &rider, &fare]),
            ),
            (
                "geometry decode",
                partner.clone().with_consumers(|_| Some("spatial:x".into())),
            ),
            ("fewer geometry decodes", with_decodes(&partner, Vec::new())),
            (
                "more geometry decodes",
                with_decodes(
                    &partner,
                    vec![
                        partner.geometries()[0].clone(),
                        GroupedGeometryProjection::new(
                            FieldId(2),
                            GeometrySourceEncoding::Wkb,
                            ValueType::geometry([Family::Point], true),
                            GroupedInputRole::Points,
                        ),
                    ],
                ),
            ),
            (
                "row filter",
                partner.clone().with_row_filter(filter.clone()),
            ),
            ("bbox prune", partner.clone().with_bbox_prune(prune.clone())),
        ];
        for (differs, other) in differing {
            assert!(!shared.loads_same_table(&other), "{differs}");
        }
        assert!(!shared
            .clone()
            .with_row_filter(filter)
            .loads_same_table(&partner));
        assert!(!shared.with_bbox_prune(prune).loads_same_table(&partner));
    }

    #[test]
    fn lowering_targets_the_loaded_image_identity() {
        let field = |id, name: &str, value_type| Field {
            id: FieldId(id),
            name: name.into(),
            value_type,
        };
        let inputs = [
            InputSchema {
                name: "points".into(),
                fields: vec![field(
                    10,
                    "geom",
                    ValueType::geometry([Family::Point], true),
                )],
                shape: Shape::Relation,
                row_domain: "point-rows".into(),
                active_geometry: Some(FieldId(10)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![
                    field(20, "geom", ValueType::geometry([Family::Polygon], true)),
                    field(21, "key", ValueType::int64(false)),
                ],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(20)),
                host: None,
            },
        ];
        let sql_catalog = SqlCatalog {
            version: "query-capability-test:1".into(),
            tables: inputs
                .into_iter()
                .map(|declaration| SqlTable {
                    schema: "public".into(),
                    name: declaration.name.clone(),
                    source_types: cugeo_geometry_sql::SqlSourceProfile {
                        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                    }
                    .fields(&declaration.fields),
                    declaration,
                    plain_relation: true,
                    geometry_typmods: BTreeMap::new(),
                })
                .collect(),
            ..SqlCatalog::default()
        };
        let sql = "SELECT z.key, count(*) FROM points p JOIN zones z ON ST_Intersects(p.geom,z.geom) GROUP BY z.key";
        let digest = CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] };
        let plan = match cugeo_geometry_sql::compile(sql, &sql_catalog, &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("fixture SQL did not compile: {other:?}"),
        };
        let implementation =
            grouped_implementation_identity(digest, CapabilityLimits::default()).unwrap();
        assert!(implementation.satisfies(plan.semantic_profile(), plan.semantic_profile_digest()));
        // The configured envelopes, not defaults, bound the identity.
        let tiny_text = CapabilityLimits::try_new(1, 1, 64, 8, 32).unwrap();
        assert!(grouped_implementation_identity(digest, tiny_text).is_err());
        let program = lower_with_options(
            &plan,
            &implementation,
            phase4_contract_target(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap();
        assert!(program
            .graph()
            .stages()
            .iter()
            .all(|stage| stage.implementation() == &implementation));
    }

    /// The loaded image declares only the planar XY profile, so a plan bound
    /// under the Presto profile is not lowered onto it; an identity that also
    /// declares the Presto pair is.
    #[test]
    fn the_image_identity_does_not_serve_a_presto_plan() {
        use crate::engine::EngineBuilder;
        use crate::planning::physical::{LoweringErrorCode, PlanningFailureKind};
        use cugeo_geometry_plan::{
            catalog::{Operation, Profile},
            BindingOutcome, CompilerLimits, SchemaSnapshot, SemanticEnvironment,
        };
        let schema = SchemaSnapshot {
            version: "presto-area:1".into(),
            inputs: vec![InputSchema {
                name: "shapes".into(),
                fields: vec![Field {
                    id: FieldId(1),
                    name: "geom".into(),
                    value_type: ValueType::geometry([Family::Polygon], true),
                }],
                shape: Shape::Relation,
                row_domain: "shape-rows".into(),
                active_geometry: Some(FieldId(1)),
                host: None,
            }],
            ..Default::default()
        };
        let environment = SemanticEnvironment::under(Profile::Presto);
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&schema, &environment, &limits);
        let read = builder.read("shapes").unwrap();
        let field = builder.source_field(&read, FieldId(1)).unwrap();
        let geometry = builder.field(&field).unwrap();
        let area = builder.call(Operation::Area, &[&geometry]).unwrap();
        let project = builder.project(&read, &[("area", &area)]).unwrap();
        let BindingOutcome::Bound { plan, .. } = builder.bind(&project).unwrap() else {
            panic!("Area binds under the Presto profile")
        };
        let digest = CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] };
        let image = grouped_implementation_identity(digest, CapabilityLimits::default()).unwrap();
        assert!(!image.satisfies(plan.semantic_profile(), plan.semantic_profile_digest()));
        let lower = |implementation: &ImplementationIdentity| {
            lower_with_options(
                &plan,
                implementation,
                phase4_contract_target(),
                PhysicalLimits::default(),
                CapabilityLimits::default(),
            )
        };
        let refused = lower(&image).unwrap_err();
        assert_eq!(
            (refused.code(), refused.kind()),
            (
                LoweringErrorCode::ProgramVerification,
                PlanningFailureKind::Internal
            ),
            "{refused:?}"
        );
        let both = ImplementationIdentity::try_new(
            image.key().provider(),
            image.key().implementation(),
            image.key().version(),
            image.key().artifact_sha256(),
            image.abi(),
            [
                (Profile::Postgis.id(), Profile::Postgis.digest()),
                (Profile::Presto.id(), Profile::Presto.digest()),
            ],
            image.build().clone(),
            image.sources().clone(),
            CapabilityLimits::default(),
        )
        .unwrap();
        lower(&both).unwrap();
    }
}
