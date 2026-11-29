// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! FakeRuntime, the FileQueryRuntime test double that records loads, executions and releases, and its source catalog and error types.

use super::*;

#[derive(Clone)]
pub(crate) struct Sources(pub(crate) BTreeMap<InputId, String>);

impl Sources {
    pub(crate) fn for_relations(names: &[&str]) -> Self {
        Self(
            names
                .iter()
                .map(|name| (InputId::try_new(*name).unwrap(), format!("{name}.parquet")))
                .collect(),
        )
    }
}

impl GroupedSourceCatalog for Sources {
    type Source = String;

    fn resolve(&self, relation: &InputId) -> Option<Self::Source> {
        self.0.get(relation).cloned()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoadedProjection {
    pub(crate) source: String,
    pub(crate) relation: String,
    pub(crate) row_domain: String,
    pub(crate) roles: Vec<GroupedInputRole>,
    pub(crate) field_ids: Vec<u32>,
    pub(crate) geometry_fields: Vec<u32>,
    pub(crate) grouping_fields: Vec<u32>,
}

/// Resident tables, streamed first chunk, partitioned table position and
/// partitions of one partitioned execution.
pub(crate) type PartitionedExecution = (Vec<String>, Option<String>, usize, Vec<ScanChunk>);

#[derive(Default)]
pub(crate) struct FakeRuntime {
    pub(crate) loaded: Vec<LoadedProjection>,
    pub(crate) loaded_field_types: Vec<Vec<ValueType>>,
    /// The canonical Reads that bind each loaded table.
    pub(crate) loaded_reads: Vec<Vec<cugeo_geometry_plan::RelationId>>,
    /// Each table bound again (`bind_reads`) and the Reads it then binds.
    pub(crate) rebound: Vec<(String, Vec<cugeo_geometry_plan::RelationId>)>,
    pub(crate) loaded_streamable: Vec<bool>,
    pub(crate) loaded_partitionable: Vec<bool>,
    pub(crate) loaded_geometry_types: Vec<Vec<ValueType>>,
    pub(crate) loaded_row_filters: Vec<Option<(u32, RowFilterLiteral)>>,
    // Whether each whole load carried a scan bbox prune.
    pub(crate) loaded_bbox_prunes: Vec<bool>,
    pub(crate) context_creations: usize,
    pub(crate) compiled_stages: usize,
    // `CugeoGeometryCudfProgramStage::implementation` of every compiled stage, in order.
    pub(crate) stage_implementations: Vec<u64>,
    pub(crate) top_k_limits: Vec<u64>,
    pub(crate) knn_k: Vec<i64>,
    pub(crate) int32_literals: Vec<i32>,
    pub(crate) execute_calls: usize,
    pub(crate) executed_inputs: Vec<String>,
    pub(crate) released: Vec<String>,
    pub(crate) fail_second_load: bool,
    // Fail context creation, execution or host export.
    pub(crate) fail_at: Option<FileQueryStage>,
    // Refuse program compilation with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, as native
    // admission does.
    pub(crate) reject_program: bool,
    pub(crate) reject_shared_context: bool,
    // Streamed-scan emulation: when a plan is set the fake reports streaming
    // support and returns it for every streamable input.
    pub(crate) stream_plan: Option<Vec<ScanChunk>>,
    pub(crate) stream_planned_with: Vec<Vec<String>>,
    pub(crate) resident_loads: Vec<String>,
    // Whether each geometry of each resident load keeps its WKB column.
    pub(crate) resident_kept_wkb: Vec<Vec<bool>>,
    pub(crate) streamed_loads: Vec<(String, ScanChunk)>,
    pub(crate) streamed_execution: Option<(Vec<String>, String, Vec<ScanChunk>)>,
    // Fail a later chunk load (Some(true)) or the streamed execution itself.
    pub(crate) fail_streamed: Option<bool>,
    // The error the streamed execution itself fails with (FAILURE without
    // one).
    pub(crate) streamed_failure: Option<FakeError>,
    // Partition emulation: the plan returned for every partitionable input
    // (`None`: it fits), the inputs asked about (with whether a streamed
    // input was planned) and the partitioned execution (resident tables,
    // streamed first chunk, partitioned table position, partitions).
    pub(crate) partition_plan: Option<Vec<ScanChunk>>,
    pub(crate) partition_planned: Vec<(String, bool)>,
    pub(crate) partitioned_execution: Option<PartitionedExecution>,
    // Exhaustion emulation: the plans returned after an exhaustion, by
    // halvings (`None` past the end), every partition request, the next
    // executions (of any kind) that run out of device memory, whether a
    // partitionable input's resident load does, and the kind of every
    // execution ("resident", "streamed" or "partitioned:<count>").
    pub(crate) exhaustion_plans: Vec<Vec<ScanChunk>>,
    pub(crate) partition_requests: Vec<PartitionRequest>,
    // The inputs loaded resident when each partition plan was asked for.
    pub(crate) planned_after: Vec<Vec<String>>,
    pub(crate) exhaust_executions: usize,
    // The native status those executions fail with (`None`: a plain device
    // memory exhaustion); see `FakeError::native`.
    pub(crate) exhaust_status: Option<i32>,
    pub(crate) exhaust_partitionable_load: bool,
    // Whether the next load of a table that two or more Reads bind runs out
    // of device memory, as `CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION=shared-input-load`
    // makes the native runtime do.
    pub(crate) exhaust_shared_load: bool,
    pub(crate) executions: Vec<String>,
    // Misreport the load with this zero-based index (resident loads and the
    // first streamed chunk count alike).
    pub(crate) corrupt_load: Option<(usize, LoadCorruption)>,
    pub(crate) loads: usize,
    // Tables handed out and not yet released or consumed by an execution,
    // and that count when each `load_projected` call began.
    pub(crate) live_tables: usize,
    pub(crate) live_at_load: Vec<usize>,
    // Refusals returned, in order, by the next input loads or executions at
    // their stage (InputLoad or Execution).
    pub(crate) refusals: std::collections::VecDeque<(FileQueryStage, FakeError)>,
    // Bytes the next `reclaim` calls release, in order (0 past the end), and
    // how many calls there were.
    pub(crate) reclaimable: std::collections::VecDeque<u64>,
    pub(crate) reclaims: usize,
    // The error every reclaim fails with (`None`: reclaims succeed).
    pub(crate) reclaim_failure: Option<FakeError>,
    // Result stream emulation: the batches each stream publishes, the
    // 1-based batch whose `stream_next` fails (with what), the
    // `chunk_read_limit` of every stream created and the batches pulled.
    pub(crate) stream_batches: usize,
    pub(crate) fail_stream_batch: Option<(usize, FakeError)>,
    pub(crate) streams_created: Vec<u64>,
    pub(crate) batches_pulled: usize,
}

/// A fake result stream: the batches it published, and whether it failed.
#[derive(Debug)]
pub(crate) struct FakeStream {
    pub(crate) published: usize,
    pub(crate) failed: Option<FakeError>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LoadCorruption {
    Relation,
    Reads,
    RowDomain,
    Fields,
    Rows(u64),
}

impl FakeRuntime {
    pub(crate) fn exhaustion(&mut self, kind: String) -> Result<(), FakeError> {
        self.executions.push(kind);
        if self.exhaust_executions == 0 {
            return Ok(());
        }
        self.exhaust_executions -= 1;
        Err(self
            .exhaust_status
            .map_or(FakeError::EXHAUSTED, FakeError::native))
    }

    pub(crate) fn refusal(&mut self, stage: FileQueryStage) -> Result<(), FakeError> {
        match self.refusals.front() {
            Some((at, _)) if *at == stage => Err(self.refusals.pop_front().unwrap().1),
            _ => Ok(()),
        }
    }

    pub(crate) fn loaded_input(
        &mut self,
        projection: &GroupedInputProjection,
        row_count: u64,
    ) -> GroupedLoadedInput<FakeTable> {
        let index = self.loads;
        self.loads += 1;
        self.live_tables += 1;
        let mut relation = projection.relation().clone();
        let mut reads = projection.reads().to_vec();
        let mut row_domain = projection.row_domain().to_owned();
        let mut fields = projection.fields().to_vec();
        let mut row_count = row_count;
        match self.corrupt_load {
            Some((at, corruption)) if at == index => match corruption {
                LoadCorruption::Relation => relation = InputId::try_new("elsewhere").unwrap(),
                LoadCorruption::Reads => {
                    reads.pop();
                }
                LoadCorruption::RowDomain => row_domain.push_str("#other"),
                LoadCorruption::Fields => {
                    fields.pop();
                }
                LoadCorruption::Rows(rows) => row_count = rows,
            },
            _ => {}
        }
        GroupedLoadedInput::new(
            FakeTable(projection.relation().as_str().to_owned()),
            relation,
            reads,
            row_domain,
            row_count,
            fields,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FakeError {
    pub(crate) message: &'static str,
    pub(crate) capability_gap: bool,
    pub(crate) observed_family: bool,
    pub(crate) exhausted: bool,
    /// (input, column, family) a refused decode met.
    pub(crate) refuted: Option<(&'static str, &'static str, u32)>,
    /// The native status (`CUGEO_GEOMETRY_CUDF_*`), when the fake image raised it.
    pub(crate) status: Option<i32>,
    /// An execution raised a loaded input's decode rejection.
    pub(crate) input_rejection: bool,
}

impl FakeError {
    pub(crate) const FAILURE: Self = Self {
        message: "fake runtime failure",
        capability_gap: false,
        observed_family: false,
        exhausted: false,
        refuted: None,
        status: None,
        input_rejection: false,
    };

    pub(crate) const EXHAUSTED: Self = Self {
        message: "fake device memory exhaustion",
        capability_gap: false,
        observed_family: false,
        exhausted: true,
        refuted: None,
        status: None,
        input_rejection: false,
    };

    /// A failure with native `status`: exhausted memory exactly when
    /// the C ABI classifies the status as a resource refusal, as the native
    /// runtime does.
    pub(crate) const fn native(status: i32) -> Self {
        Self {
            message: "fake native status",
            capability_gap: false,
            observed_family: false,
            exhausted: cugeo_geometry_cudf_status_exhausts_resources(status),
            refuted: None,
            status: Some(status),
            input_rejection: false,
        }
    }

    /// An execution's failure with the decode rejection a loaded input
    /// carries, as the native runtime reports `CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED`.
    pub(crate) const INPUT_REJECTION: Self = Self {
        message: "fake carried decode rejection",
        capability_gap: false,
        observed_family: false,
        exhausted: false,
        refuted: None,
        status: Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH),
        input_rejection: true,
    };

    /// A refusal of a join side by the family the data shows.
    pub(crate) const fn observed_family(message: &'static str) -> Self {
        Self {
            message,
            capability_gap: false,
            observed_family: true,
            exhausted: false,
            refuted: None,
            status: None,
            input_rejection: false,
        }
    }

    /// A decode's refusal of `family` (a `CUGEO_GEOMETRY_CUDF_FAMILY_*` bit) in `column`
    /// of `input`.
    pub(crate) const fn refuted(
        message: &'static str,
        input: &'static str,
        column: &'static str,
        family: u32,
    ) -> Self {
        Self {
            message,
            capability_gap: false,
            observed_family: true,
            exhausted: false,
            refuted: Some((input, column, family)),
            status: None,
            input_rejection: false,
        }
    }

    /// Any other NotExecutable refusal.
    pub(crate) const fn other_refusal(message: &'static str) -> Self {
        Self {
            message,
            capability_gap: false,
            observed_family: false,
            exhausted: false,
            refuted: None,
            status: None,
            input_rejection: false,
        }
    }
}

impl fmt::Display for FakeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message)
    }
}

impl Error for FakeError {}

#[derive(Debug)]
pub(crate) struct FakeTable(pub(crate) String);

impl FileQueryRuntime for FakeRuntime {
    type Error = FakeError;
    type Source = String;
    type Context = ();
    type Program = ();
    type Table = FakeTable;
    type Result = ();
    type ResultStream = FakeStream;

    fn complete_backend_digest(&self) -> CugeoGeometryCudfDigest256 {
        CugeoGeometryCudfDigest256 { bytes: [7; 32] }
    }

    fn refuses_observed_family(error: &Self::Error) -> bool {
        error.observed_family
    }

    fn raises_input_rejection(error: &Self::Error) -> bool {
        error.input_rejection
    }

    fn refuted_family(error: &Self::Error) -> Option<RefutedFamily> {
        error.refuted.map(|(input, column, family)| RefutedFamily {
            axes_mask: 0,
            input: input.to_owned(),
            column: column.to_owned(),
            family,
        })
    }

    const RECLAIM_TIERS: u32 = 2;

    fn exhausts_resources(error: &Self::Error) -> bool {
        error.exhausted
    }

    fn native_status(error: &Self::Error) -> Option<i32> {
        error.status
    }

    fn refuses_capability(error: &Self::Error) -> bool {
        error.capability_gap
    }

    fn create_context(
        &mut self,
        _limits: GroupedRequestLimits,
    ) -> Result<Self::Context, Self::Error> {
        self.context_creations += 1;
        if self.fail_at == Some(FileQueryStage::ContextCreation) {
            return Err(FakeError::FAILURE);
        }
        Ok(())
    }

    fn compile_program(
        &mut self,
        _context: &mut Self::Context,
        physical: &PhysicalProgram,
        descriptor: &cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error> {
        if self.reject_program {
            return Err(FakeError::native(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE));
        }
        self.compiled_stages = physical.graph().stages().len();
        self.stage_implementations = descriptor
            .stages()
            .iter()
            .map(|stage| stage.implementation)
            .collect();
        self.top_k_limits = physical
            .graph()
            .stages()
            .iter()
            .flat_map(|stage| stage.operations())
            .filter_map(|operation| match operation {
                PhysicalOperation::TopK { limit, .. } => Some(*limit),
                _ => None,
            })
            .collect();
        self.knn_k = physical
            .graph()
            .stages()
            .iter()
            .flat_map(|stage| stage.operations())
            .filter_map(|operation| match operation {
                PhysicalOperation::KnnJoin {
                    selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
                    ..
                } => Some(*k),
                _ => None,
            })
            .collect();
        self.int32_literals = descriptor
            .operations()
            .iter()
            .filter(|operation| {
                operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL
                    && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                    && operation.value_valid == 1
            })
            .map(|operation| operation.value_bits as u32 as i32)
            .collect();
        Ok(())
    }

    fn load_projected(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        self.live_at_load.push(self.live_tables);
        if self.fail_second_load && self.loaded.len() == 1 {
            return Err(FakeError::FAILURE);
        }
        self.refusal(FileQueryStage::InputLoad)?;
        if self.exhaust_partitionable_load && projection.partitionable() {
            self.exhaust_partitionable_load = false;
            return Err(FakeError::EXHAUSTED);
        }
        if self.exhaust_shared_load && projection.reads().len() > 1 {
            self.exhaust_shared_load = false;
            return Err(FakeError::EXHAUSTED);
        }
        self.loaded.push(LoadedProjection {
            source: source.clone(),
            relation: projection.relation().as_str().to_owned(),
            row_domain: projection.row_domain().to_owned(),
            roles: projection
                .geometries()
                .iter()
                .map(|geometry| geometry.role())
                .collect(),
            field_ids: projection.fields().iter().map(|field| field.id.0).collect(),
            geometry_fields: projection
                .geometries()
                .iter()
                .map(|geometry| geometry.field().0)
                .collect(),
            grouping_fields: projection
                .grouping_fields()
                .iter()
                .map(|field| field.0)
                .collect(),
        });
        self.loaded_reads.push(projection.reads().to_vec());
        self.loaded_streamable.push(projection.streamable());
        self.loaded_partitionable.push(projection.partitionable());
        self.loaded_field_types.push(
            projection
                .fields()
                .iter()
                .map(|field| field.value_type.clone())
                .collect(),
        );
        self.loaded_geometry_types.push(
            projection
                .geometries()
                .iter()
                .map(|geometry| geometry.value_type().clone())
                .collect(),
        );
        self.loaded_row_filters.push(
            projection
                .row_filter()
                .map(|filter| (filter.field().0, filter.literal().clone())),
        );
        self.loaded_bbox_prunes
            .push(projection.bbox_prune().is_some());
        Ok(self.loaded_input(projection, 17))
    }

    fn execute(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _parameters: &[cugeo_geometry_execution::file_query::ParameterBinding],
        inputs: &mut [Self::Table],
    ) -> Result<Self::Result, Self::Error> {
        self.execute_calls += 1;
        self.executed_inputs = inputs.iter().map(|table| table.0.clone()).collect();
        if self.fail_at == Some(FileQueryStage::Execution) {
            return Err(FakeError::FAILURE);
        }
        self.exhaustion("resident".into())?;
        self.refusal(FileQueryStage::Execution)?;
        Ok(())
    }

    fn execute_stream(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _parameters: &[cugeo_geometry_execution::file_query::ParameterBinding],
        inputs: &mut [Self::Table],
        chunk_read_limit: u64,
    ) -> Result<Self::ResultStream, Self::Error> {
        self.executed_inputs = inputs.iter().map(|table| table.0.clone()).collect();
        self.streams_created.push(chunk_read_limit);
        Ok(FakeStream {
            published: 0,
            failed: None,
        })
    }

    fn stream_next(
        &mut self,
        stream: &mut Self::ResultStream,
    ) -> Result<Option<Self::Result>, Self::Error> {
        if let Some(error) = stream.failed {
            return Err(error);
        }
        if stream.published == 0 {
            // The execution runs up to the first batch here.
            let first = self
                .exhaustion("result_stream".into())
                .and_then(|()| self.refusal(FileQueryStage::Execution));
            if let Err(error) = first {
                stream.failed = Some(error);
                return Err(error);
            }
        }
        if let Some((batch, error)) = self.fail_stream_batch {
            if batch == stream.published + 1 {
                stream.failed = Some(error);
                return Err(error);
            }
        }
        if stream.published == self.stream_batches.max(1) {
            return Ok(None);
        }
        stream.published += 1;
        self.batches_pulled += 1;
        Ok(Some(()))
    }

    fn release_stream(&mut self, _stream: Self::ResultStream) {
        self.released.push("stream".into());
    }

    fn export_host(
        &mut self,
        _result: &mut Self::Result,
        expected_fields: &[Field],
    ) -> Result<GroupedHostResult, Self::Error> {
        if self.fail_at == Some(FileQueryStage::HostExport) {
            return Err(FakeError::FAILURE);
        }
        Ok(GroupedHostResult::new(
            1,
            expected_fields
                .iter()
                .cloned()
                .map(|field| {
                    let values = match field.value_type.data {
                        DataType::Boolean => HostColumnValues::Boolean(vec![1].into()),
                        DataType::Int32 => HostColumnValues::Int32(vec![1].into()),
                        DataType::Int64 => HostColumnValues::Int64(vec![541].into()),
                        DataType::Float64 => HostColumnValues::Float64(vec![1.0].into()),
                        DataType::Decimal { .. }
                        | DataType::Duration { .. }
                        | DataType::Timestamp { .. } => HostColumnValues::Int64(vec![1].into()),
                        DataType::Numeric => HostColumnValues::Text(vec!["1".into()].into()),
                        DataType::Text { .. } => {
                            HostColumnValues::Text(vec!["fixture".into()].into())
                        }
                        DataType::Binary => HostColumnValues::Binary(vec![vec![1]].into()),
                        _ => panic!("unexpected file-query result type"),
                    };
                    let validity = field.value_type.nullable.then(|| vec![1]);
                    GroupedHostColumn::new(field, values, validity)
                })
                .collect(),
        ))
    }

    fn release_result(&mut self, _result: Self::Result) {
        self.released.push("result".into());
    }

    fn bind_reads(&mut self, table: &mut Self::Table, reads: &[cugeo_geometry_plan::RelationId]) {
        self.rebound.push((table.0.clone(), reads.to_vec()));
    }

    fn release_table(&mut self, table: Self::Table) {
        self.live_tables -= 1;
        self.released.push(format!("table:{}", table.0));
    }

    fn release_program(&mut self, _program: Self::Program) {
        self.released.push("program".into());
    }

    fn release_context(&mut self, _context: Self::Context) {
        self.released.push("context".into());
    }

    fn reclaim(&mut self, _context: &mut Self::Context) -> Result<u64, Self::Error> {
        self.reclaims += 1;
        if let Some(failure) = self.reclaim_failure {
            return Err(failure);
        }
        Ok(self.reclaimable.pop_front().unwrap_or(0))
    }

    fn context_matches_limits(
        &self,
        _context: &Self::Context,
        _limits: GroupedRequestLimits,
    ) -> bool {
        !self.reject_shared_context
    }

    fn supports_streamed_scan(&self) -> bool {
        self.stream_plan.is_some()
    }

    /// As for local files, only a Parquet source loads an unread input as
    /// zero rows.
    fn loads_unread_as_zero_rows(&self, source: &Self::Source) -> bool {
        source.ends_with(".parquet")
    }

    fn load_resident_projected(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        source: &Self::Source,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        self.resident_loads
            .push(projection.relation().as_str().to_owned());
        self.resident_kept_wkb.push(
            projection
                .geometries()
                .iter()
                .map(|geometry| geometry.keeps_wkb())
                .collect(),
        );
        self.load_projected(context, program, source, projection)
    }

    fn plan_streamed_scan(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _source: &Self::Source,
        projection: &GroupedInputProjection,
        resident: &[Self::Table],
    ) -> Result<Option<Vec<ScanChunk>>, Self::Error> {
        assert!(projection.streamable());
        self.stream_planned_with
            .push(resident.iter().map(|table| table.0.clone()).collect());
        Ok(self.stream_plan.clone())
    }

    fn load_projected_rows(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _source: &Self::Source,
        projection: &GroupedInputProjection,
        chunk: ScanChunk,
    ) -> Result<GroupedLoadedInput<Self::Table>, Self::Error> {
        self.streamed_loads
            .push((projection.relation().as_str().to_owned(), chunk));
        Ok(self.loaded_input(projection, chunk.row_count))
    }

    fn execute_streamed(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _parameters: &[cugeo_geometry_execution::file_query::ParameterBinding],
        resident: &mut [Self::Table],
        first_chunk: Self::Table,
        _source: &Self::Source,
        _projection: &GroupedInputProjection,
        chunks: &[ScanChunk],
    ) -> Result<Self::Result, StreamedExecutionError<Self::Error>> {
        self.live_tables -= 1;
        self.streamed_execution = Some((
            resident.iter().map(|table| table.0.clone()).collect(),
            first_chunk.0,
            chunks.to_vec(),
        ));
        self.exhaustion("streamed".into())
            .map_err(StreamedExecutionError::Execution)?;
        match self.fail_streamed {
            Some(true) => Err(StreamedExecutionError::InputLoad(FakeError::FAILURE)),
            Some(false) => Err(StreamedExecutionError::Execution(
                self.streamed_failure.unwrap_or(FakeError::FAILURE),
            )),
            None => Ok(()),
        }
    }

    fn plan_partitioned_input(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _source: &Self::Source,
        projection: &GroupedInputProjection,
        streamed: Option<(&Self::Source, &GroupedInputProjection)>,
        request: PartitionRequest,
    ) -> Result<Option<Vec<ScanChunk>>, Self::Error> {
        assert!(projection.partitionable() && !projection.streamable());
        assert!(streamed.is_none_or(|(_, streamed)| streamed.streamable()));
        self.partition_planned.push((
            projection.relation().as_str().to_owned(),
            streamed.is_some(),
        ));
        self.partition_requests.push(request);
        self.planned_after.push(
            self.loaded
                .iter()
                .map(|loaded| loaded.relation.clone())
                .collect(),
        );
        Ok(match request {
            PartitionRequest::IfNeeded => self.partition_plan.clone(),
            PartitionRequest::AfterExhaustion { halvings } => {
                self.exhaustion_plans.get(halvings as usize).cloned()
            }
        })
    }

    fn execute_partitioned(
        &mut self,
        _context: &mut Self::Context,
        _program: &mut Self::Program,
        _parameters: &[cugeo_geometry_execution::file_query::ParameterBinding],
        resident: &mut [Self::Table],
        streamed: Option<StreamedScan<'_, Self::Table, Self::Source>>,
        partitioned: PartitionedScan<'_, Self::Source>,
    ) -> Result<Self::Result, StreamedExecutionError<Self::Error>> {
        self.live_tables -= usize::from(streamed.is_some());
        self.partitioned_execution = Some((
            resident.iter().map(|table| table.0.clone()).collect(),
            streamed.map(|scan| scan.first_chunk.0),
            partitioned.input,
            partitioned.partitions.to_vec(),
        ));
        self.exhaustion(format!("partitioned:{}", partitioned.partitions.len()))
            .and_then(|()| self.refusal(FileQueryStage::Execution))
            .map_err(StreamedExecutionError::Execution)
    }
}

pub(crate) fn chunks(ranges: &[(u64, u64)]) -> Vec<ScanChunk> {
    ranges
        .iter()
        .map(|&(first_row, row_count)| ScanChunk {
            first_row,
            row_count,
        })
        .collect()
}
