// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub struct NativeGroupedContext {
    pub(super) programs: std::collections::VecDeque<(
        [CugeoGeometryCudfDigest256; 5],
        Option<String>,
        NativeGroupedProgram,
    )>,
    pub(super) warm: warm::WarmCache,
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfContext,
    pub(super) info: CugeoGeometryCudfContextInfo,
    pub(super) namespace: u64,
    pub(super) next_identity: u64,
    /// Parquet sources opened through this context, keyed by the exact
    /// caller-mapped path. Schema discovery and every projected load of the
    /// same path share one native source, so its footers are parsed once.
    pub(super) parquet_sources: Vec<(PathBuf, Rc<NativeParquetSourceHandle>)>,
    /// Shapefile sources opened through this context, keyed like
    /// `parquet_sources`; each holds its parsed `.shx` and `.dbf` header.
    pub(super) shapefile_sources: Vec<(PathBuf, Rc<NativeShapefileSourceHandle>)>,
    /// FlatGeobuf sources opened through this context, keyed like
    /// `parquet_sources`; each holds its verified header.
    pub(super) flatgeobuf_sources: Vec<(PathBuf, Rc<NativeFlatGeobufSourceHandle>)>,
    /// FileGDB handles keyed by exact directory path and logical layer.
    pub(super) filegdb_sources: Vec<((PathBuf, String), Rc<NativeFileGdbSourceHandle>)>,
    /// KML handles keyed by path and optional exact layer.
    pub(super) kml_sources: Vec<((PathBuf, String), Rc<NativeKmlSourceHandle>)>,
    pub(super) geopackage_sources: Vec<((PathBuf, String), Rc<NativeGeoPackageSourceHandle>)>,
    /// OSM PBF handles keyed by path and required exact layer.
    pub(super) osm_pbf_sources: Vec<((PathBuf, String), Rc<NativeOsmPbfSourceHandle>)>,
    /// GeoJSON sources opened through this context, keyed by the exact path
    /// and the document format (a FeatureCollection and a text sequence of
    /// one path are two sources); each keeps the document resident.
    pub(super) geojson_sources: Vec<(
        PathBuf,
        crate::source::LocalFileFormat,
        Rc<NativeGeoJsonSourceHandle>,
    )>,
    /// CSV sources opened through this context, keyed by the exact path and
    /// the whole declared mapping (the geometry column depends on it); each
    /// keeps the file's text columns resident.
    pub(super) csv_sources: Vec<(
        PathBuf,
        crate::source::CsvSourceOptions,
        Rc<csv_source::NativeCsvSourceHandle>,
    )>,
    /// The prepared geometry objects registered on this context
    /// (`prepared`); dropped with it.
    pub(super) prepared: Arc<Mutex<prepared::PreparedRegistry>>,
}

impl NativeGroupedContext {
    pub(super) fn identity(
        &mut self,
    ) -> Result<CugeoGeometryCudfIdentity, NativeGroupedRequestError> {
        let value = self.next_identity;
        self.next_identity = self.next_identity.checked_add(1).ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "request identity allocation",
                "request-local native identity space exhausted",
            )
        })?;
        Ok(CugeoGeometryCudfIdentity::new(self.namespace, value))
    }
}

impl NativeGroupedContext {
    /// Release this query's file handles and resident CSV text. Bounded Parquet
    /// handles remain in the footer cache; the next query checks their file
    /// identities before reuse.
    pub fn release_sources(&mut self) {
        self.parquet_sources.clear();
        self.shapefile_sources.clear();
        self.filegdb_sources.clear();
        self.kml_sources.clear();
        self.geopackage_sources.clear();
        self.osm_pbf_sources.clear();
        self.flatgeobuf_sources.clear();
        self.geojson_sources.clear();
        self.csv_sources.clear();
    }
}

impl Drop for NativeGroupedContext {
    fn drop(&mut self) {
        self.programs.clear();
        self.warm = warm::WarmCache::default();
        // Release context-owned sources and prepared objects before the
        // context reference they retain, preserving reverse acquisition order.
        self.release_sources();
        // Destroying an object frees device memory through the caller's
        // resource, whose callbacks may read a prepared object's counters
        // and so take the registry lock: destroy them after unlocking.
        let retained = std::mem::take(
            &mut *self
                .prepared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        drop(retained);
        // SAFETY: this is the sole Rust owner of the acquired caller reference.
        unsafe { (self.image.symbols.context_release)(self.raw) };
    }
}

#[derive(Clone)]
pub(super) struct NativeField {
    pub(super) id: u32,
    pub(super) logical_type: u32,
    pub(super) decimal_precision: i32,
    pub(super) decimal_scale: i32,
    pub(super) time_unit: u32,
    pub(super) timestamp_adjusted_to_utc: u32,
    pub(super) nullable: u32,
    pub(super) name: Vec<u8>,
    pub(super) type_digest: CugeoGeometryCudfDigest256,
}

/// The source and fields one Read of a compiled program binds.
#[derive(Clone)]
pub(super) struct ProgramRead {
    /// The source the Read names (its binding record's input ID).
    pub(super) input_id: Vec<u8>,
    /// The Read's fields by source field ID.
    pub(super) fields: BTreeMap<u32, NativeField>,
}

/// Every Read of `program` by its relation ID (its operation's subject).
/// Reads of one source may bind different fields; a source field two Reads
/// share has one contract.
pub(super) fn collect_read_fields(
    program: &CugeoGeometryCudfOwnedProgramDesc,
) -> Result<BTreeMap<u64, ProgramRead>, NativeGroupedRequestError> {
    let operation_names = program.operation_name_bytes();
    let field_names = program.field_name_bytes();
    let semantic_text0 = program.semantic_text0_bytes();
    let mut reads = BTreeMap::<u64, ProgramRead>::new();
    let mut sources = BTreeMap::<(Vec<u8>, u32), NativeField>::new();

    for (operation, input_id) in program.operations().iter().zip(operation_names) {
        if operation.semantic_kind != CUGEO_GEOMETRY_CUDF_SEMANTIC_READ {
            continue;
        }
        let stage = program
            .stages()
            .iter()
            .find(|stage| stage.stage_id == operation.stage_id)
            .ok_or_else(|| read_graph_error("read operation references a missing stage"))?;
        let boundary = program
            .boundaries()
            .iter()
            .find(|boundary| boundary.boundary_id == stage.output_boundary_id)
            .ok_or_else(|| read_graph_error("read stage references a missing output boundary"))?;
        let semantic_start = usize::try_from(operation.semantic_offset)
            .map_err(|_| read_graph_error("read semantic offset is not addressable"))?;
        let semantic_count = usize::try_from(operation.semantic_count)
            .map_err(|_| read_graph_error("read semantic count is not addressable"))?;
        let semantic_end = semantic_start
            .checked_add(semantic_count)
            .ok_or_else(|| read_graph_error("read semantic range overflows"))?;
        let semantic_records = program
            .semantics()
            .get(semantic_start..semantic_end)
            .ok_or_else(|| read_graph_error("read semantic range exceeds the program"))?;
        let semantic_names = semantic_text0
            .get(semantic_start..semantic_end)
            .ok_or_else(|| read_graph_error("read semantic text range exceeds the program"))?;
        let binding_count = semantic_records
            .iter()
            .zip(semantic_names)
            .filter(|(record, text)| {
                record.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING && **text == input_id
            })
            .count();
        if binding_count != 1 {
            return Err(read_graph_error(
                "read operation does not have one matching source binding",
            ));
        }

        let boundary_offset = usize::try_from(boundary.field_offset)
            .map_err(|_| read_graph_error("read boundary field offset is not addressable"))?;
        let boundary_count = usize::try_from(boundary.field_count)
            .map_err(|_| read_graph_error("read boundary field count is not addressable"))?;
        let boundary_end = boundary_offset
            .checked_add(boundary_count)
            .ok_or_else(|| read_graph_error("read boundary field range overflows"))?;
        if program
            .fields()
            .get(boundary_offset..boundary_end)
            .is_none()
            || field_names.get(boundary_offset..boundary_end).is_none()
        {
            return Err(read_graph_error(
                "read boundary field range exceeds the program",
            ));
        }
        let mut input_fields = BTreeMap::new();
        for mapping in semantic_records
            .iter()
            .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD)
        {
            let ordinal = usize::try_from(mapping.arguments[0])
                .map_err(|_| read_graph_error("read field ordinal is not addressable"))?;
            if ordinal >= boundary_count {
                return Err(read_graph_error(
                    "read field ordinal exceeds its output boundary",
                ));
            }
            let source_id = u32::try_from(mapping.arguments[1])
                .map_err(|_| read_graph_error("read source field ID exceeds u32"))?;
            let output_id = u32::try_from(mapping.arguments[2])
                .map_err(|_| read_graph_error("read output field ID exceeds u32"))?;
            let index = boundary_offset
                .checked_add(ordinal)
                .ok_or_else(|| read_graph_error("read field index overflows"))?;
            let field = &program.fields()[index];
            if field.field_id != output_id {
                return Err(read_graph_error(
                    "read semantic output field differs from its boundary field",
                ));
            }
            let metadata = NativeField {
                id: source_id,
                logical_type: field.logical_type,
                decimal_precision: field.decimal_precision,
                decimal_scale: field.decimal_scale,
                time_unit: field.time_unit,
                timestamp_adjusted_to_utc: field.timestamp_adjusted_to_utc,
                nullable: field.nullable,
                name: field_names[index].to_vec(),
                type_digest: field.type_digest,
            };
            if let Some(existing) = sources.get(&(input_id.to_vec(), source_id)) {
                if existing.logical_type != metadata.logical_type
                    || existing.decimal_precision != metadata.decimal_precision
                    || existing.decimal_scale != metadata.decimal_scale
                    || existing.time_unit != metadata.time_unit
                    || existing.timestamp_adjusted_to_utc != metadata.timestamp_adjusted_to_utc
                    || existing.nullable != metadata.nullable
                    || existing.name != metadata.name
                    || existing.type_digest != metadata.type_digest
                {
                    return Err(read_graph_error(
                        "repeated reads disagree about one source field",
                    ));
                }
            } else {
                sources.insert((input_id.to_vec(), source_id), metadata.clone());
            }
            if input_fields.insert(source_id, metadata).is_some() {
                return Err(read_graph_error("read maps one source field twice"));
            }
        }
        if input_fields.len() != boundary_count {
            return Err(read_graph_error(
                "read field mappings do not cover the output boundary",
            ));
        }
        let read = ProgramRead {
            input_id: input_id.to_vec(),
            fields: input_fields,
        };
        if reads.insert(operation.subject_id, read).is_some() {
            return Err(read_graph_error("two read operations share one relation"));
        }
    }
    Ok(reads)
}

fn read_graph_error(detail: &'static str) -> NativeGroupedRequestError {
    NativeGroupedRequestError::contract("bind compiled read graph", detail)
}

/// The terminal source Read whose row domain native preflight preserves,
/// or no source for a result with a computed domain.
pub(super) fn result_source_read(
    operations: &[crate::data::c_abi::CugeoGeometryCudfProgramOperation],
    semantics: &[crate::data::c_abi::CugeoGeometryCudfSemanticRecord],
    reads: &BTreeMap<u64, ProgramRead>,
) -> Result<Option<u64>, NativeGroupedRequestError> {
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_OP_RESULT, CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
        CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN, CUGEO_GEOMETRY_CUDF_REF_RELATION,
        CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN,
    };
    let mut results = operations
        .iter()
        .filter(|op| op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT);
    let result = results
        .next()
        .ok_or_else(|| read_graph_error("missing result operation"))?;
    if results.next().is_some() {
        return Err(read_graph_error("ambiguous result operation"));
    }
    let start = usize::try_from(result.semantic_offset)
        .map_err(|_| read_graph_error("result semantic offset is not addressable"))?;
    let end = result
        .semantic_offset
        .checked_add(result.semantic_count)
        .and_then(|end| usize::try_from(end).ok())
        .ok_or_else(|| read_graph_error("result semantic range overflows"))?;
    let records = semantics
        .get(start..end)
        .ok_or_else(|| read_graph_error("result semantic range exceeds the program"))?;
    let capability = records
        .first()
        .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY)
        .ok_or_else(|| read_graph_error("missing result capability"))?;
    let relation = if result.input0 == u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION) {
        result.subject_id
    } else if capability.arguments[2] == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN {
        let mut domains = records
            .iter()
            .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN);
        let domain = domains
            .next()
            .ok_or_else(|| read_graph_error("missing result domain"))?;
        if domains.next().is_some() {
            return Err(read_graph_error("ambiguous result domain"));
        }
        domain.arguments[0]
    } else {
        return Ok(None);
    };
    Ok(reads.contains_key(&relation).then_some(relation))
}

pub struct NativeGroupedProgram {
    image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfProgram,
    pub(super) info: CugeoGeometryCudfProgramInfo,
    pub(super) read_fields: BTreeMap<u64, ProgramRead>,
    pub(super) result_source_read: Option<u64>,
    pub(super) parameter_names: Arc<[Vec<u8>]>,
}

impl NativeGroupedProgram {
    pub(super) fn retained(&self) -> Self {
        let read_fields = self.read_fields.clone();
        // SAFETY: this live handle belongs to the retained image.
        unsafe { (self.image.symbols.program_retain)(self.raw) };
        Self {
            image: Arc::clone(&self.image),
            raw: self.raw,
            info: self.info,
            read_fields,
            result_source_read: self.result_source_read,
            parameter_names: Arc::clone(&self.parameter_names),
        }
    }
}

impl NativeGroupedProgram {
    /// Field `id` of a Read among `reads` (Reads that bind one table agree on
    /// every source field they share), checked to have `logical_type`.
    pub(super) fn field(
        &self,
        reads: &[cugeo_geometry_plan::RelationId],
        id: FieldId,
        logical_type: u32,
    ) -> Result<&NativeField, NativeGroupedRequestError> {
        let Some((read, field)) = reads.iter().find_map(|read| {
            let field = self
                .read_fields
                .get(&u64::from(read.0))?
                .fields
                .get(&id.0)?;
            Some((read, field))
        }) else {
            return Err(NativeGroupedRequestError::contract(
                "bind imported field",
                format!(
                    "compiled program has no read binding for field {} of reads {reads:?}",
                    id.0,
                ),
            ));
        };
        if field.logical_type != logical_type {
            return Err(NativeGroupedRequestError::contract(
                "bind imported field",
                format!(
                    "compiled read binding for read {}.{} has logical type {}, expected {logical_type}",
                    read.0, id.0, field.logical_type
                ),
            ));
        }
        Ok(field)
    }
}

impl Drop for NativeGroupedProgram {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired caller reference.
        unsafe { (self.image.symbols.program_release)(self.raw) };
    }
}

pub struct NativeGroupedTable {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfTable,
    /// The source the table was loaded from (its input ID).
    pub(super) input_id: Vec<u8>,
    /// The canonical Reads that bind the table, each as its own execution
    /// input (its `read_id`).
    pub(super) read_ids: Vec<u64>,
    pub(super) table_version: CugeoGeometryCudfIdentity,
    pub(super) table_owner: CugeoGeometryCudfIdentity,
    /// Device bytes the projected scanner table charges to the input envelope.
    pub(super) input_bytes: u64,
    pub(super) geometry_occurrences: Option<Box<super::geometry_occurrences::OwnedOccurrences>>,
}

impl Drop for NativeGroupedTable {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired caller reference.
        unsafe { (self.image.symbols.table_release)(self.raw) };
    }
}

pub struct NativeGroupedResult {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfResult,
    pub(super) contract: CugeoGeometryCudfResultContractIdentity,
    pub(super) result_version: CugeoGeometryCudfIdentity,
    pub(super) result_owner: CugeoGeometryCudfIdentity,
    pub(super) row_domain_version: CugeoGeometryCudfIdentity,
    pub(super) row_domain_owner: CugeoGeometryCudfIdentity,
    pub(super) cuda_context: NativeResultCudaContext,
}

// SAFETY: the handle's reference count is atomic and every native call on it,
// release included, enters the result's own CUDA context, so the handle may
// move between threads. It is not Sync: callers serialize access.
unsafe impl Send for NativeGroupedResult {}

impl NativeGroupedResult {
    /// The native result record: shape, row and column counts, identities
    /// and the device and host bytes the result retains.
    ///
    /// # Errors
    /// Propagates the native result-info status on failure.
    pub fn info(&self) -> Result<CugeoGeometryCudfResultInfo, NativeGroupedRequestError> {
        let mut info = result_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the result and output record are live.
        let status =
            unsafe { (self.image.symbols.result_get_info)(self.raw, &mut info, &mut diagnostic) };
        check_status("cugeo_geometry_cudf_result_get_info", status, &diagnostic)?;
        Ok(info)
    }

    /// Copy the result into independently owned host columns, checked
    /// against `expected_fields` (the program's result fields in order) and
    /// the identities the execution requested. Synchronous; the result
    /// stays valid.
    ///
    /// # Errors
    /// Returns native host-export/resource errors or contract errors for mismatched
    /// fields/identities, invalid schema, column values, validity or extents.
    pub fn export_host(
        &mut self,
        expected_fields: &[Field],
    ) -> Result<GroupedHostResult, NativeGroupedRequestError> {
        let (rows, storage) = self.export_host_storage(expected_fields, None)?;
        Ok(GroupedHostResult::new(
            rows,
            expected_fields
                .iter()
                .cloned()
                .zip(storage)
                .map(|(field, storage)| -> Result<_, NativeGroupedRequestError> {
                    let encoding = storage.geometry_encoding();
                    let (values, validity) = storage.into_values()?;
                    let column = GroupedHostColumn::new(field, values, validity);
                    Ok(match encoding {
                        Some(encoding) => column.with_geometry_encoding(encoding),
                        None => column,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
        ))
    }

    /// The row count and each column's host storage, as the native host
    /// export writes it: the checks and copy of [`Self::export_host`].
    pub(super) fn export_host_storage(
        &mut self,
        expected_fields: &[Field],
        ordinals: Option<&[usize]>,
    ) -> Result<(u64, Vec<HostColumnStorage>), NativeGroupedRequestError> {
        let mut info = result_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the result and output record are live.
        let status =
            unsafe { (self.image.symbols.result_get_info)(self.raw, &mut info, &mut diagnostic) };
        check_status("cugeo_geometry_cudf_result_get_info", status, &diagnostic)?;
        if info.shape != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION
            || info.residency != CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA
            || info.column_count != expected_fields.len() as u64
            || info.contract != self.contract
            || info.result_version != self.result_version
            || info.result_owner != self.result_owner
            || info.row_domain_version != self.row_domain_version
            || info.row_domain_owner != self.row_domain_owner
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_info",
                "native result shape, residency, columns, contract, or identities differ from the request contract",
            ));
        }
        let rows = usize::try_from(info.row_count).map_err(|_| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_to_host",
                "result row count is not host-addressable",
            )
        })?;
        let mut layouts = expected_fields
            .iter()
            .map(|_| CugeoGeometryCudfHostColumnLayout {
                field_id: 0,
                logical_type: 0,
                decimal_precision: 0,
                decimal_scale: 0,
                time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
                type_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
                nullable: 0,
                layout: 0,
                field_name: CugeoGeometryCudfBytes {
                    data: ptr::null(),
                    size: 0,
                },
                row_count: 0,
                values_bytes: 0,
                text_offsets_bytes: 0,
                text_chars_bytes: 0,
                validity_bytes: 0,
                ..CugeoGeometryCudfHostColumnLayout::new()
            })
            .collect::<Vec<_>>();
        let mut table_layout = CugeoGeometryCudfHostTableLayout {
            shape: 0,
            row_count: 0,
            column_count: layouts.len() as u64,
            columns: layouts.as_mut_ptr(),
            ..CugeoGeometryCudfHostTableLayout::new()
        };
        // SAFETY: the result, table layout, and complete column layout array
        // remain live for this side-effect-free discovery call.
        let status = unsafe {
            (self.image.symbols.result_get_host_layout)(
                self.raw,
                &mut table_layout,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_result_get_host_layout",
            status,
            &diagnostic,
        )?;
        if table_layout.struct_size != size_of::<CugeoGeometryCudfHostTableLayout>() as u32
            || table_layout.shape != info.shape
            || table_layout.reserved0 != 0
            || table_layout.row_count != info.row_count
            || table_layout.column_count != info.column_count
            || table_layout.reserved != [0; 4]
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_get_host_layout",
                "host layout table extent differs from result info",
            ));
        }
        let selected = ordinals.map_or_else(
            || (0..expected_fields.len()).collect::<Vec<_>>(),
            |ordinals| ordinals.to_vec(),
        );
        let fields = selected
            .iter()
            .map(|&ordinal| {
                expected_fields.get(ordinal).ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "host export selection",
                        "column ordinal exceeds result",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut storage = fields
            .iter()
            .zip(&selected)
            .map(|(field, &ordinal)| HostColumnStorage::from_layout(field, &layouts[ordinal], rows))
            .collect::<Result<Vec<_>, _>>()?;
        let mut columns = fields
            .iter()
            .zip(&mut storage)
            .map(|(field, storage)| host_column_desc(field, info.row_count, storage))
            .collect::<Result<Vec<_>, _>>()?;
        let mut table = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: info.row_count,
            column_count: columns.len() as u64,
            columns: if columns.is_empty() {
                ptr::null_mut()
            } else {
                columns.as_mut_ptr()
            },
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        // SAFETY: every destination buffer and descriptor remains live and has
        // exact capacity for the synchronous host export.
        let status =
            unsafe { (self.image.symbols.result_to_host)(self.raw, &mut table, &mut diagnostic) };
        let storage = host_export_storage(status, storage);
        check_status("cugeo_geometry_cudf_result_to_host", status, &diagnostic)?;
        let storage = storage.ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_to_host",
                "success withheld storage",
            )
        })?;
        Ok((info.row_count, storage))
    }
}

impl Drop for NativeGroupedResult {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired caller reference.
        unsafe { (self.image.symbols.result_release)(self.raw) };
    }
}

/// A native result stream (`cugeo_geometry_cudf_execute_result_stream`) and the request
/// identities every batch it publishes carries.
pub struct NativeResultStream {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfResultStream,
    pub(super) contract: CugeoGeometryCudfResultContractIdentity,
    pub(super) result_version: CugeoGeometryCudfIdentity,
    pub(super) result_owner: CugeoGeometryCudfIdentity,
    pub(super) row_domain_version: CugeoGeometryCudfIdentity,
    pub(super) row_domain_owner: CugeoGeometryCudfIdentity,
    pub(super) cuda_context: NativeResultCudaContext,
}

// SAFETY: the stream's reference count is atomic and its calls run its
// execution on a thread of its own, so the handle may move between threads.
// It is not Sync: calls on one stream are serialized by its owner.
unsafe impl Send for NativeResultStream {}

impl NativeResultStream {
    /// The next batch, `None` once every row was published (again on every
    /// later call). A failure ends the stream: every later call returns it.
    ///
    /// # Errors
    /// Returns the terminal native execution or batch-delivery error; later pulls
    /// repeat that failure.
    pub fn next_batch(&mut self) -> Result<Option<NativeGroupedResult>, NativeGroupedRequestError> {
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the stream and the output slot are live for the call.
        let status = query_profile_native_execute(|| unsafe {
            (self.image.symbols.result_stream_next)(self.raw, &mut raw, &mut diagnostic)
        });
        check_status(
            "cugeo_geometry_cudf_result_stream_next",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Ok(None);
        }
        Ok(Some(NativeGroupedResult {
            image: Arc::clone(&self.image),
            raw,
            contract: self.contract,
            result_version: self.result_version,
            result_owner: self.result_owner,
            row_domain_version: self.row_domain_version,
            row_domain_owner: self.row_domain_owner,
            cuda_context: self.cuda_context,
        }))
    }

    /// An owned copy of the stream's Arrow schema with its Decimals at
    /// `decimal_width` (`cugeo_geometry_cudf_result_stream_export_arrow_schema`): every
    /// batch's under the same width but for its column owner and version
    /// identities. On a stream not yet started it starts the execution up to
    /// the schema, before any join runs.
    ///
    /// # Errors
    /// Returns native schema-export errors or a contract error for a released or
    /// malformed Arrow schema returned by the image.
    pub fn export_schema(
        &mut self,
        decimal_width: ArrowDecimalWidth,
    ) -> Result<crate::data::arrow::SchemaCopy, NativeGroupedRequestError> {
        use crate::data::arrow::{release_schema, ArrowSchema, SchemaCopy};
        struct Root(ArrowSchema);
        impl Drop for Root {
            fn drop(&mut self) {
                // SAFETY: this root is exclusively owned here; the stream
                // borrow keeps its image loaded through this release.
                unsafe { release_schema(&mut self.0) };
            }
        }
        const CALL: &str = "cugeo_geometry_cudf_result_stream_export_arrow_schema";
        let mut root = Root(ArrowSchema::default());
        let mut diagnostic = new_diagnostic();
        let options = decimal_width.options();
        // SAFETY: the stream, the options and the writable schema root are
        // live for the call; the image stays loaded through the root's release.
        let status = unsafe {
            (self.image.symbols.result_stream_export_arrow_schema)(
                self.raw,
                &options,
                &mut root.0,
                &mut diagnostic,
            )
        };
        check_status(CALL, status, &diagnostic)?;
        if root.0.release.is_none() {
            return Err(NativeGroupedRequestError::contract(
                CALL,
                "native Arrow schema export returned a released root",
            ));
        }
        // SAFETY: the native schema root is live until root drops.
        unsafe { SchemaCopy::of(&root.0) }
            .map_err(|error| NativeGroupedRequestError::contract(CALL, error.to_string()))
    }
}

impl Drop for NativeResultStream {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the stream reference; the
        // last release of an open stream closes it.
        unsafe { (self.image.symbols.result_stream_release)(self.raw) };
    }
}

pub(super) struct NativeGeometry {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudaGeometry,
}

// SAFETY: the handle owns one reference to an immutable decoded geometry;
// the image's retain and release of geometry are thread-safe, and Rust only
// reads `raw`.
unsafe impl Send for NativeGeometry {}
// SAFETY: as `Send`.
unsafe impl Sync for NativeGeometry {}

impl Drop for NativeGeometry {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the upload reference.
        unsafe { (self.image.symbols.spatial_geometry_release)(self.raw.cast()) };
    }
}

pub(super) struct NativeExternalOwner {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfExternalOwner,
}

impl Drop for NativeExternalOwner {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired caller reference.
        unsafe { (self.image.symbols.external_owner_release)(self.raw) };
    }
}

impl NativeGroupedRequestRuntime {
    pub(super) fn compile_owned_program(
        &self,
        context: &mut NativeGroupedContext,
        program: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<NativeGroupedProgram, NativeGroupedRequestError> {
        let mut descriptor = program.descriptor();
        descriptor.required_backend_digest = self.backend_digest;
        let read_fields = collect_read_fields(program)?;
        let result_source_read =
            result_source_read(program.operations(), program.semantics(), &read_fields)?;
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: every owned descriptor backing span remains live throughout
        // synchronous compilation and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.program_compile)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_program_compile_records",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_program_compile_records"));
        }
        let mut parameter_names: Vec<_> = program
            .operations()
            .iter()
            .zip(program.operation_name_bytes())
            .filter(|(operation, _)| {
                operation.operation_kind == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_PARAMETER
            })
            .map(|(_, name)| name.to_vec())
            .collect();
        parameter_names.sort_unstable();
        let mut native = NativeGroupedProgram {
            image: Arc::clone(&self.image),
            raw,
            info: program_info(),
            read_fields,
            result_source_read,
            parameter_names: Arc::from(parameter_names),
        };
        // SAFETY: program and output record remain live.
        let status = unsafe {
            (self.image.symbols.program_get_info)(native.raw, &mut native.info, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_program_get_info", status, &diagnostic)?;
        if native.info.bound_backend_digest != self.backend_digest
            || native.info.program_identity.is_zero()
            || native.info.physical_program_seal != descriptor.physical_program_seal
            || native.info.result_contract_digest != descriptor.result_contract_digest
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_program_get_info",
                "compiled program identity, seal, result contract, or backend binding differs from the submitted descriptor",
            ));
        }
        Ok(native)
    }
}
