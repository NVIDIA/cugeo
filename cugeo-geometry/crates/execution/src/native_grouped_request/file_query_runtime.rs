// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::grouped_request::GroupedSourceCatalog;

impl FileQueryRuntime for NativeGroupedRequestRuntime {
    type Error = NativeGroupedRequestError;
    type Source = crate::source::BoundParquetSource;
    type Context = NativeGroupedContext;
    type Program = NativeGroupedProgram;
    type Table = NativeGroupedTable;
    type Result = NativeGroupedResult;
    type ResultStream = NativeResultStream;

    fn complete_backend_digest(&self) -> CugeoGeometryCudfDigest256 {
        self.backend_digest
    }

    fn prepare_query<C: GroupedSourceCatalog<Source = Self::Source>>(
        &mut self,
        context: Option<&mut Self::Context>,
        request: &crate::file_query::BoundQuery,
        sources: &C,
    ) -> Result<crate::file_query::PlannedFileQuery<Self::Source>, crate::file_query::FileQueryError>
    {
        match context {
            Some(context) => context.warm.prepare(request, sources, self.backend_digest),
            None => crate::file_query::prepare_bound_query(request, sources, self.backend_digest),
        }
    }

    fn refuses_observed_family(error: &Self::Error) -> bool {
        error.observed_family_refusal
    }

    fn refuted_family(error: &Self::Error) -> Option<crate::file_query::RefutedFamily> {
        error.refuted.clone()
    }

    fn raises_input_rejection(error: &Self::Error) -> bool {
        error.input_row_rejected
    }

    /// Retained indexes, then retained geometry
    /// ([`NativeGroupedRequestRuntime::reclaim_retained`]).
    const RECLAIM_TIERS: u32 = 2;

    fn reclaim(&mut self, context: &mut Self::Context) -> Result<u64, Self::Error> {
        self.reclaim_retained(context)
    }

    fn lease_inputs<'a>(
        &mut self,
        context: &mut Self::Context,
        inputs: impl Iterator<Item = (&'a Self::Source, &'a GroupedInputProjection)>,
    ) where
        Self::Source: 'a,
    {
        context.lease_reads(inputs);
    }

    fn create_context(
        &mut self,
        limits: GroupedRequestLimits,
    ) -> Result<Self::Context, Self::Error> {
        let spatial = &self.spatial;
        let resources = self.config.resources;
        let device_allocator = self
            .config
            .device_allocator
            .as_ref()
            .map(|allocator| allocator.for_context());
        let prepared = Arc::<Mutex<prepared::PreparedRegistry>>::default();
        let reclaimer = prepared::ContextReclaimer::new(&prepared);
        let crs_definitions = abi_support::crs_definitions();
        let desc = CugeoGeometryCudfContextDesc {
            device_ordinal: resources.device_ordinal,
            pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE,
            process_id: u64::from(std::process::id()),
            maximum_rows: limits.maximum_rows_per_input,
            input_device_bytes: resources.input_device_bytes,
            spatial_device_bytes: resources.spatial_device_bytes,
            relational_device_bytes: resources.relational_device_bytes,
            export_device_bytes: resources.export_device_bytes,
            composite_device_bytes: resources.composite_device_bytes,
            pinned_host_bytes: resources.pinned_host_bytes,
            device_memory_limit_bytes: resources.device_memory_limit_bytes,
            spatial_provider: bytes(&spatial.provider),
            spatial_profile: bytes(&spatial.profile),
            spatial_qualification_digest: spatial.qualification_digest,
            complete_backend_digest: self.backend_digest,
            device_allocator: device_allocator
                .as_ref()
                .map_or(ptr::null(), |allocator| allocator.descriptor()),
            host_allocator: ptr::null(),
            device_reclaimer: reclaimer.descriptor(),
            crs_definitions: pointer_or_null(&crs_definitions),
            crs_definition_count: crs_definitions.len() as u64,
            ..CugeoGeometryCudfContextDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: descriptor byte spans and output storage remain live.
        let status =
            unsafe { (self.image.symbols.context_create)(&desc, &mut raw, &mut diagnostic) };
        check_status("cugeo_geometry_cudf_context_create", status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_context_create"));
        }
        if let Some(allocator) = device_allocator {
            allocator.created();
        }
        reclaimer.created();
        let mut context = NativeGroupedContext {
            programs: Default::default(),
            warm: Default::default(),
            image: Arc::clone(&self.image),
            raw,
            info: context_info(),
            namespace: next_request_namespace(),
            next_identity: 1,
            parquet_sources: Vec::new(),
            shapefile_sources: Vec::new(),
            filegdb_sources: Vec::new(),
            kml_sources: Vec::new(),
            geopackage_sources: Vec::new(),
            osm_pbf_sources: Vec::new(),
            flatgeobuf_sources: Vec::new(),
            geojson_sources: Vec::new(),
            csv_sources: Vec::new(),
            prepared,
        };
        // SAFETY: `raw` is live and the output record remains addressable.
        let status = unsafe {
            (self.image.symbols.context_get_info)(context.raw, &mut context.info, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_context_get_info", status, &diagnostic)?;
        if context.info.complete_backend_digest != self.backend_digest
            || context.info.maximum_rows != limits.maximum_rows_per_input
            || context.info.process_id != u64::from(std::process::id())
            || context.info.context_identity.is_zero()
            || context.info.cuda_context == 0
            || context.info.execution_stream == 0
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_context_get_info",
                "created context does not report the requested image/process/row envelope and live CUDA identity",
            ));
        }
        Ok(context)
    }

    fn compile_program(
        &mut self,
        context: &mut Self::Context,
        _physical: &crate::planning::physical::PhysicalProgram,
        descriptor: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error> {
        let desc = descriptor.descriptor();
        let identity = [
            descriptor.normalized_record_digest(),
            desc.physical_program_seal,
            desc.canonical_plan_digest,
            desc.declaration_digest,
            desc.result_contract_digest,
        ];
        if Arc::ptr_eq(&self.image, &context.image) {
            if let Some(position) = context.programs.iter().position(|(key, preparation, _)| {
                *key == identity && *preparation == context.warm.active
            }) {
                let entry = context.programs.remove(position).expect("located program");
                profile_program(&entry.2, true);
                let program = entry.2.retained();
                context.programs.push_back(entry);
                return Ok(program);
            }
        }
        let program = self.compile_owned_program(context, descriptor)?;
        profile_program(&program, false);
        if context.programs.len() >= warm::PLAN_ENTRIES {
            context.programs.pop_front();
        }
        context
            .programs
            .push_back((identity, context.warm.active.clone(), program.retained()));
        Ok(program)
    }

    fn load_projected(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        let loaded =
            self.load_parquet_projected(context, program, source, projection, None, false)?;
        self.after_resident_load(projection)?;
        Ok(loaded)
    }

    fn load_resident_projected(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        let loaded =
            self.load_parquet_projected(context, program, source, projection, None, true)?;
        self.after_resident_load(projection)?;
        Ok(loaded)
    }

    fn execute(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        parameters: &[crate::file_query::ParameterBinding],
        tables: &mut [Self::Table],
    ) -> Result<Self::Result, Self::Error> {
        let request = self.execute_request(context, program, parameters, tables)?;
        let desc = request.descriptor(program);
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: all handles belong to this loaded image and every descriptor
        // span/output remains live for the complete synchronous call.
        let status = query_profile_native_execute(|| unsafe {
            (self.image.symbols.execute)(context.raw, program.raw, &desc, &mut raw, &mut diagnostic)
        });
        check_status("cugeo_geometry_cudf_execute", status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_execute"));
        }
        if self.take_armed_exhaustion()?.is_some() {
            // SAFETY: the result was just published to this call only.
            unsafe { (self.image.symbols.result_release)(raw) };
            return Err(injected_exhaustion("cugeo_geometry_cudf_execute"));
        }
        Ok(NativeGroupedResult {
            image: Arc::clone(&self.image),
            raw,
            contract: request.contract,
            result_version: request.result_version,
            result_owner: request.result_owner,
            row_domain_version: request.row_domain_version,
            row_domain_owner: request.row_domain_owner,
            cuda_context: NativeResultCudaContext::of(&context.info),
        })
    }

    fn execute_stream(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        parameters: &[crate::file_query::ParameterBinding],
        tables: &mut [Self::Table],
        chunk_read_limit: u64,
    ) -> Result<Self::ResultStream, Self::Error> {
        let request = self.execute_request(context, program, parameters, tables)?;
        let desc = request.descriptor(program);
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: all handles belong to this loaded image and every descriptor
        // span/output remains live for the call; the stream retains what it
        // reads later.
        let status = unsafe {
            (self.image.symbols.execute_result_stream)(
                context.raw,
                program.raw,
                &desc,
                chunk_read_limit,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_execute_result_stream",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_execute_result_stream"));
        }
        let stream = NativeResultStream {
            image: Arc::clone(&self.image),
            raw,
            contract: request.contract,
            result_version: request.result_version,
            result_owner: request.result_owner,
            row_domain_version: request.row_domain_version,
            row_domain_owner: request.row_domain_owner,
            cuda_context: NativeResultCudaContext::of(&context.info),
        };
        if self.take_armed_exhaustion()?.is_some() {
            drop(stream);
            return Err(injected_exhaustion(
                "cugeo_geometry_cudf_execute_result_stream",
            ));
        }
        Ok(stream)
    }

    fn stream_next(
        &mut self,
        stream: &mut Self::ResultStream,
    ) -> Result<Option<Self::Result>, Self::Error> {
        stream.next_batch()
    }

    fn release_stream(&mut self, stream: Self::ResultStream) {
        drop(stream);
    }

    fn export_host(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
    ) -> Result<GroupedHostResult, Self::Error> {
        result.export_host(expected_fields)
    }

    fn release_result(&mut self, result: Self::Result) {
        drop(result);
    }

    fn bind_reads(&mut self, table: &mut Self::Table, reads: &[cugeo_geometry_plan::RelationId]) {
        table.read_ids = reads.iter().map(|read| u64::from(read.0)).collect();
    }

    fn release_table(&mut self, table: Self::Table) {
        drop(table);
    }

    fn release_program(&mut self, program: Self::Program) {
        drop(program);
    }

    fn release_context(&mut self, context: Self::Context) {
        drop(context);
    }

    fn supports_streamed_scan(&self) -> bool {
        true
    }

    /// Parquet, FileGDB, KML and OSM PBF accept empty row ranges; a registered table
    /// imports none of its selected rows. Other readers accept no row range.
    fn loads_unread_as_zero_rows(&self, source: &Self::Source) -> bool {
        source.registered().is_some()
            || matches!(
                source.format(),
                Some(
                    crate::source::LocalFileFormat::Parquet
                        | crate::source::LocalFileFormat::FileGdb
                        | crate::source::LocalFileFormat::GeoPackage
                        | crate::source::LocalFileFormat::Kml
                        | crate::source::LocalFileFormat::OsmPbf
                )
            )
    }

    fn plan_streamed_scan(
        &mut self,
        context: &mut Self::Context,
        _program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
        resident: &[Self::Table],
    ) -> Result<Option<Vec<crate::file_query::ScanChunk>>, Self::Error> {
        if !projection.streamable() || projection.row_filter().is_some() {
            return Ok(None);
        }
        let Some(range_source) = self.range_source(context, source)? else {
            return Ok(None);
        };
        let budget = self.streamed_chunk_budget(context, &range_source, resident)?;
        let plan = self.plan_range_scan(
            context,
            &range_source,
            projection,
            budget,
            crate::file_query::PartitionRequest::IfNeeded,
        )?;
        Ok(Some(
            plan.ranges
                .into_iter()
                .map(|range| crate::file_query::ScanChunk {
                    first_row: range.first_row,
                    row_count: range.row_count,
                })
                .collect(),
        ))
    }

    fn load_projected_rows(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
        chunk: crate::file_query::ScanChunk,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        self.load_parquet_projected(
            context,
            program,
            source,
            projection,
            Some(CugeoGeometryCudfParquetRowRange::span(
                chunk.first_row,
                chunk.row_count,
            )),
            true,
        )
    }

    /// A Parquet source re-reads the planned row ranges from its bound file,
    /// and a registered table selects them again from its immutable rows,
    /// unless [`STREAM_FORWARD_ONLY_OVERRIDE`] offers it as forward-only.
    fn streamed_replay(&self, _source: &Self::Source) -> crate::file_query::StreamReplay {
        if std::env::var_os(STREAM_FORWARD_ONLY_OVERRIDE).is_some() {
            return crate::file_query::StreamReplay::ForwardOnly;
        }
        crate::file_query::StreamReplay::Rewindable
    }

    fn execute_streamed(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        parameters: &[crate::file_query::ParameterBinding],
        resident: &mut [Self::Table],
        first_chunk: Self::Table,
        source: &Self::Source,
        projection: &GroupedInputProjection,
        chunks: &[crate::file_query::ScanChunk],
    ) -> Result<Self::Result, crate::file_query::StreamedExecutionError<Self::Error>> {
        let mut chunk_load_failed = false;
        let streamed = crate::file_query::StreamedScan {
            first_chunk,
            source,
            projection,
            chunks,
        };
        self.execute_scans_native(
            context,
            program,
            parameters,
            resident,
            Some(streamed),
            None,
            &mut chunk_load_failed,
        )
        .map_err(|error| scan_error(error, chunk_load_failed))
    }

    fn plan_partitioned_input(
        &mut self,
        context: &mut Self::Context,
        _program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
        streamed: Option<(&Self::Source, &GroupedInputProjection)>,
        request: crate::file_query::PartitionRequest,
    ) -> Result<Option<Vec<crate::file_query::ScanChunk>>, Self::Error> {
        self.plan_region_partitions(context, source, projection, streamed, request)
    }

    fn exhausts_resources(error: &Self::Error) -> bool {
        error.exhausts_device_memory() || error.exhausts_host_memory()
    }

    fn native_status(error: &Self::Error) -> Option<i32> {
        error.status()
    }

    fn refuses_capability(error: &Self::Error) -> bool {
        error.is_capability_gap()
    }

    fn execute_partitioned(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        parameters: &[crate::file_query::ParameterBinding],
        resident: &mut [Self::Table],
        streamed: Option<crate::file_query::StreamedScan<'_, Self::Table, Self::Source>>,
        partitioned: crate::file_query::PartitionedScan<'_, Self::Source>,
    ) -> Result<Self::Result, crate::file_query::StreamedExecutionError<Self::Error>> {
        let mut chunk_load_failed = false;
        self.execute_scans_native(
            context,
            program,
            parameters,
            resident,
            streamed,
            Some(partitioned),
            &mut chunk_load_failed,
        )
        .map_err(|error| scan_error(error, chunk_load_failed))
    }

    fn context_matches_limits(
        &self,
        context: &Self::Context,
        limits: GroupedRequestLimits,
    ) -> bool {
        // Images are shared across runtimes loaded from the same path, so the
        // image identity alone does not prove the context was created under
        // this runtime's resource envelope. Compare the whole envelope the
        // native context reports and fail closed on any difference.
        Arc::ptr_eq(&context.image, &self.image)
            && context_envelope_matches(
                &context.info,
                &self.config.resources,
                limits,
                self.backend_digest,
            )
    }
}

fn scan_error(
    error: NativeGroupedRequestError,
    chunk_load_failed: bool,
) -> crate::file_query::StreamedExecutionError<NativeGroupedRequestError> {
    if chunk_load_failed {
        crate::file_query::StreamedExecutionError::InputLoad(error)
    } else {
        crate::file_query::StreamedExecutionError::Execution(error)
    }
}

/// Whether a native context reports exactly the envelope that
/// [`FileQueryRuntime::create_context`] would request for `resources`,
/// `limits` and `backend_digest` in this process.
pub(super) fn context_envelope_matches(
    info: &CugeoGeometryCudfContextInfo,
    resources: &NativeGroupedResources,
    limits: GroupedRequestLimits,
    backend_digest: CugeoGeometryCudfDigest256,
) -> bool {
    info.complete_backend_digest == backend_digest
        && info.process_id == u64::from(std::process::id())
        && info.maximum_rows == limits.maximum_rows_per_input
        && info.pinned_host_policy == CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE
        && info.device_ordinal == resources.device_ordinal
        && info.input_device_bytes == resources.input_device_bytes
        && info.spatial_device_bytes == resources.spatial_device_bytes
        && info.relational_device_bytes == resources.relational_device_bytes
        && info.export_device_bytes == resources.export_device_bytes
        && info.composite_device_bytes == resources.composite_device_bytes
        && info.pinned_host_bytes == resources.pinned_host_bytes
        && info.device_memory_limit_bytes == resources.device_memory_limit_bytes
}

/// Check that `actual` (each execution input's `read_id` and input ID) binds
/// every Read of `expected` exactly once, each to the source that Read names.
/// Two Reads of one source are two inputs, which may share one table.
pub(super) fn verify_execution_input_topology(
    expected: &BTreeMap<u64, ProgramRead>,
    actual: &[(u64, &[u8])],
) -> Result<(), NativeGroupedRequestError> {
    if actual.len() != expected.len() {
        return Err(NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_execute",
            "local-file spatial execution requires one input per verified read",
        ));
    }
    let mut bound = std::collections::BTreeSet::new();
    for (read, input_id) in actual {
        let declared = expected.get(read);
        if !bound.insert(*read) || declared.is_none_or(|declared| declared.input_id != *input_id) {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_execute",
                "execution input identities differ from the verified read topology",
            ));
        }
    }
    Ok(())
}

/// Each Read that binds one of `tables`, with the table's input ID.
pub(super) fn read_topology<'a>(
    tables: impl IntoIterator<Item = &'a NativeGroupedTable>,
) -> Vec<(u64, &'a [u8])> {
    tables
        .into_iter()
        .flat_map(|table| {
            table
                .read_ids
                .iter()
                .map(|read| (*read, table.input_id.as_slice()))
        })
        .collect()
}

pub(super) fn result_row_domain<'a>(
    source_read: Option<u64>,
    tables: impl IntoIterator<Item = (*mut CugeoGeometryCudfTable, &'a [u64])>,
    get_info: unsafe extern "C" fn(
        *mut CugeoGeometryCudfTable,
        *mut CugeoGeometryCudfTableInfo,
        *mut CugeoGeometryCudfDiagnostic,
    ) -> i32,
    mut fresh: impl FnMut() -> Result<CugeoGeometryCudfIdentity, NativeGroupedRequestError>,
) -> Result<(CugeoGeometryCudfIdentity, CugeoGeometryCudfIdentity), NativeGroupedRequestError> {
    let Some(read) = source_read else {
        return Ok((fresh()?, fresh()?));
    };
    let mut matched = tables.into_iter().flat_map(|(table, reads)| {
        reads
            .iter()
            .filter(move |id| **id == read)
            .map(move |_| table)
    });
    let table = matched.next().ok_or_else(|| {
        NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_execute",
            "result source Read has no loaded table",
        )
    })?;
    if matched.next().is_some() {
        return Err(NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_execute",
            "result source Read has ambiguous loaded tables",
        ));
    }
    let mut info = table_info();
    let mut diagnostic = new_diagnostic();
    // SAFETY: the caller retains the loaded table throughout this metadata lookup.
    let status = unsafe { get_info(table, &mut info, &mut diagnostic) };
    check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
    if info.row_domain_version.is_zero() || info.row_domain_owner.is_zero() {
        return Err(NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_table_get_info",
            "loaded result source has no row domain identity",
        ));
    }
    Ok((info.row_domain_version, info.row_domain_owner))
}

/// The inputs, envelopes and result identities of one execution
/// (`cugeo_geometry_cudf_execute` or `cugeo_geometry_cudf_execute_result_stream`).
struct ExecuteRequest {
    inputs: Vec<CugeoGeometryCudfExecutionInput>,
    parameters: Vec<crate::data::c_abi::CugeoGeometryCudfParameterValue>,
    envelopes: [CugeoGeometryCudfMemoryEnvelope; 4],
    contract: CugeoGeometryCudfResultContractIdentity,
    result_version: CugeoGeometryCudfIdentity,
    result_owner: CugeoGeometryCudfIdentity,
    row_domain_version: CugeoGeometryCudfIdentity,
    row_domain_owner: CugeoGeometryCudfIdentity,
}

fn profile_program(program: &NativeGroupedProgram, reused: bool) {
    if query_profile_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({
                "cugeo_geometry_cudf_query_profile": 1, "stage": "native_program",
                "identity": [program.info.program_identity.hi, program.info.program_identity.lo],
                "reused": reused,
            })
        );
    }
}

impl ExecuteRequest {
    /// The descriptor, borrowing this request's spans.
    fn descriptor(&self, program: &NativeGroupedProgram) -> CugeoGeometryCudfExecuteDesc {
        CugeoGeometryCudfExecuteDesc {
            input_count: self.inputs.len() as u64,
            inputs: pointer_or_null(&self.inputs),
            envelope_count: self.envelopes.len() as u64,
            envelopes: self.envelopes.as_ptr(),
            parameter_count: self.parameters.len() as u64,
            parameters: if self.parameters.is_empty() {
                ptr::null()
            } else {
                self.parameters.as_ptr()
            },
            expected_program_identity: program.info.program_identity,
            result_version: self.result_version,
            result_owner: self.result_owner,
            result_row_domain_version: self.row_domain_version,
            result_row_domain_owner: self.row_domain_owner,
            result_contract: self.contract,
            ..CugeoGeometryCudfExecuteDesc::new()
        }
    }
}

impl NativeGroupedRequestRuntime {
    /// Check `tables` against the program's Read topology and draw the
    /// execution's envelopes and result identities, preserving a source
    /// Read's row domain when the terminal result requires it.
    fn execute_request(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        parameters: &[crate::file_query::ParameterBinding],
        tables: &[NativeGroupedTable],
    ) -> Result<ExecuteRequest, NativeGroupedRequestError> {
        verify_execution_input_topology(&program.read_fields, &read_topology(tables))?;
        let result_version = context.identity()?;
        let result_owner = context.identity()?;
        let (row_domain_version, row_domain_owner) = result_row_domain(
            program.result_source_read,
            tables
                .iter()
                .map(|table| (table.raw, table.read_ids.as_slice())),
            self.image.symbols.table_get_info,
            || context.identity(),
        )?;
        let resources = self.query_resources();
        Ok(ExecuteRequest {
            parameters: crate::data::c_abi::parameter_descriptors(
                parameters,
                &program.parameter_names,
            )
            .map_err(NativeGroupedRequestError::abi)?,
            inputs: tables.iter().flat_map(execution_inputs).collect(),
            envelopes: [
                memory_envelope(CUGEO_GEOMETRY_CUDF_MEMORY_INPUT, 0),
                memory_envelope(
                    CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL,
                    resources.spatial_device_bytes,
                ),
                memory_envelope(
                    CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL,
                    resources.relational_device_bytes,
                ),
                memory_envelope(
                    CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT,
                    resources.export_device_bytes,
                ),
            ],
            contract: CugeoGeometryCudfResultContractIdentity {
                algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
                result_contract: program.info.result_contract_digest,
                physical_program_seal: program.info.physical_program_seal,
            },
            result_version,
            result_owner,
            row_domain_version,
            row_domain_owner,
        })
    }
}
