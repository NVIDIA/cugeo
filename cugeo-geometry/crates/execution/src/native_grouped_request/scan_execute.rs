// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native execution with a streamed input, a partitioned input or
//! both (`cugeo_geometry_cudf_execute_streamed`): the execute descriptor, the chunk and
//! partition producers it is given and the attribution of their failures.

use super::*;
use crate::file_query::{PartitionedScan, ScanChunk, StreamReplay, StreamedScan};
use std::cell::RefCell;

/// Planned rows of a scan, checked against overflow.
fn scan_rows(chunks: &[ScanChunk]) -> Result<u64, NativeGroupedRequestError> {
    chunks.iter().try_fold(0_u64, |total, chunk| {
        total.checked_add(chunk.row_count).ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_execute_streamed",
                "streamed row count overflows",
            )
        })
    })
}

impl NativeGroupedRequestRuntime {
    /// `execute_streamed` and `execute_partitioned` of the file-query runtime.
    /// Each table is one execution input per Read that binds it, in table
    /// order. The streamed input's first chunk follows the resident tables in
    /// the descriptor; a partitioned input keeps its resident position,
    /// holding a 0-row table, and its partition stream names its first
    /// execution input. Sets `chunk_load_failed` when the error comes from loading
    /// a later chunk or a partition (read, decode or import), which the
    /// caller reports as an input load.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_scans_native(
        &mut self,
        context: &mut NativeGroupedContext,
        program: &mut NativeGroupedProgram,
        parameters: &[crate::file_query::ParameterBinding],
        resident: &mut [NativeGroupedTable],
        streamed: Option<StreamedScan<'_, NativeGroupedTable, crate::source::BoundParquetSource>>,
        partitioned: Option<PartitionedScan<'_, crate::source::BoundParquetSource>>,
        chunk_load_failed: &mut bool,
    ) -> Result<NativeGroupedResult, NativeGroupedRequestError> {
        if streamed.as_ref().is_some_and(|scan| scan.chunks.is_empty()) {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_execute_streamed",
                "empty streamed scan",
            ));
        }
        if partitioned
            .as_ref()
            .is_some_and(|scan| scan.input >= resident.len())
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_execute_streamed",
                "a partitioned input has no resident execution table",
            ));
        }
        let streamed_first_row = streamed.as_ref().map_or(0, |scan| scan.chunks[0].first_row);
        let streamed_rows = streamed
            .as_ref()
            .map(|scan| scan_rows(scan.chunks))
            .transpose()?;
        let partitioned_rows = partitioned
            .as_ref()
            .map(|scan| scan_rows(scan.partitions))
            .transpose()?;
        let topology = read_topology(
            resident
                .iter()
                .chain(streamed.as_ref().map(|scan| &scan.first_chunk)),
        );
        verify_execution_input_topology(&program.read_fields, &topology)?;
        let mut inputs = resident
            .iter()
            .flat_map(execution_inputs)
            .collect::<Vec<_>>();
        let streamed_ordinal = inputs.len() as u64;
        // The descriptor must not borrow from the first chunk's handle: the
        // feeder drops that handle when execution pulls the second chunk.
        let streamed_input_id = streamed
            .as_ref()
            .map(|scan| scan.first_chunk.input_id.clone());
        if let (Some(scan), Some(id)) = (&streamed, &streamed_input_id) {
            inputs.extend(execution_inputs(&scan.first_chunk).map(|input| {
                CugeoGeometryCudfExecutionInput {
                    input_id: bytes(id),
                    ..input
                }
            }));
        }
        let partitioned_ordinal = partitioned.as_ref().map(|scan| {
            resident[..scan.input]
                .iter()
                .map(|table| table.read_ids.len() as u64)
                .sum::<u64>()
        });
        let resources = self.query_resources();
        let envelopes = [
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
        ];
        let result_version = context.identity()?;
        let result_owner = context.identity()?;
        let result_row_domain_version = context.identity()?;
        let result_row_domain_owner = context.identity()?;
        let contract = CugeoGeometryCudfResultContractIdentity {
            algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            result_contract: program.info.result_contract_digest,
            physical_program_seal: program.info.physical_program_seal,
        };
        let parameter_values =
            crate::data::c_abi::parameter_descriptors(parameters, &program.parameter_names)
                .map_err(NativeGroupedRequestError::abi)?;
        let desc = CugeoGeometryCudfExecuteDesc {
            input_count: inputs.len() as u64,
            inputs: pointer_or_null(&inputs),
            envelope_count: envelopes.len() as u64,
            envelopes: envelopes.as_ptr(),
            parameter_count: parameter_values.len() as u64,
            parameters: if parameter_values.is_empty() {
                ptr::null()
            } else {
                parameter_values.as_ptr()
            },
            expected_program_identity: program.info.program_identity,
            result_version,
            result_owner,
            result_row_domain_version,
            result_row_domain_owner,
            result_contract: contract,
            ..CugeoGeometryCudfExecuteDesc::new()
        };
        let context_raw = context.raw;
        let program_raw = program.raw;
        let replay = streamed
            .as_ref()
            .map(|scan| self.streamed_replay(scan.source));
        let fault = if streamed.is_some() {
            stream_fault()?
        } else {
            None
        };
        let armed = if partitioned.is_none() {
            self.take_armed_exhaustion()?
        } else {
            None
        };
        let fault = match armed {
            Some(ResidentExhaustion::Chunk) if streamed.is_some() => Some(StreamFault::Exhausted),
            _ => fault,
        };
        let read_ahead = match (&streamed, &partitioned) {
            (Some(scan), None) => {
                self.streamed_reads_ahead(context, scan.source, scan.projection, resident)?
            }
            _ => false,
        };
        #[cfg(test)]
        if read_ahead {
            super::streaming::READ_AHEAD_SCANS.with(|count| count.set(count.get() + 1));
        }
        let this = &*self;
        let shared = RefCell::new(&mut *context);
        let (status, raw, diagnostic, producer_error, panicked) = std::thread::scope(|scope| {
            let mut chunk_feeder = streamed.map(|scan| ChunkFeeder {
                runtime: this,
                context: &shared,
                program: &*program,
                source: scan.source,
                projection: scan.projection,
                cursor: ChunkCursor::new(scan.chunks),
                // The feeder holds the Rust reference to the first chunk so the
                // chunk is released as soon as execution pulls the second one.
                current: Some(scan.first_chunk),
                error: None,
                panicked: false,
                fault,
                read_ahead: read_ahead.then_some(scope),
                ahead: None,
            });
            if let Some(feeder) = chunk_feeder.as_mut() {
                feeder.read_next_ahead();
            }
            let mut partition_feeder = partitioned.as_ref().map(|scan| ChunkFeeder {
                runtime: this,
                context: &shared,
                program: &*program,
                source: scan.source,
                projection: scan.projection,
                cursor: ChunkCursor::from_start(scan.partitions),
                current: None,
                error: None,
                panicked: false,
                fault: None,
                read_ahead: None,
                ahead: None,
            });
            let stream = chunk_feeder.as_mut().map(|feeder| {
                CugeoGeometryCudfTableChunkStream::from_producer(
                    streamed_ordinal,
                    streamed_rows.unwrap_or(0),
                    streamed_first_row,
                    ptr::from_mut(feeder).cast(),
                    next_streamed_chunk,
                    match replay {
                        Some(StreamReplay::Rewindable) => {
                            CugeoGeometryCudfChunkReplay::Rewindable(rewind_streamed_chunks)
                        }
                        _ => CugeoGeometryCudfChunkReplay::ForwardOnly,
                    },
                )
            });
            let partition_stream =
                partition_feeder
                    .as_mut()
                    .zip(partitioned_ordinal)
                    .map(|(feeder, ordinal)| {
                        CugeoGeometryCudfTablePartitionStream::from_producer(
                            ordinal,
                            partitioned_rows.unwrap_or(0),
                            ptr::from_mut(feeder).cast(),
                            next_streamed_chunk,
                            rewind_streamed_chunks,
                        )
                    });
            let mut raw = ptr::null_mut();
            let mut diagnostic = new_diagnostic();
            // SAFETY: every handle belongs to this loaded image; the descriptor,
            // inputs, envelopes and streams (including the feeders they point to)
            // stay live and unaliased for the complete synchronous call, which
            // invokes the feeders only on this thread, one at a time.
            let status = query_profile_native_execute(|| unsafe {
                (this.image.symbols.execute_streamed)(
                    context_raw,
                    program_raw,
                    &desc,
                    stream.as_ref().map_or(ptr::null(), ptr::from_ref),
                    partition_stream.as_ref().map_or(ptr::null(), ptr::from_ref),
                    u64::from(partition_stream.is_some()),
                    &mut raw,
                    &mut diagnostic,
                )
            });
            let mut producer_error = None;
            let mut panicked = false;
            for feeder in [chunk_feeder.as_mut(), partition_feeder.as_mut()]
                .into_iter()
                .flatten()
            {
                producer_error = producer_error.or(feeder.error.take());
                panicked |= feeder.panicked;
            }
            (status, raw, diagnostic, producer_error, panicked)
        });
        if let Some(error) = producer_error {
            *chunk_load_failed = true;
            if !raw.is_null() {
                // SAFETY: a result is never published when the producer failed,
                // but release defensively rather than leak.
                unsafe { (self.image.symbols.result_release)(raw) };
            }
            return Err(error);
        }
        if panicked {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_execute_streamed",
                "the streamed chunk producer panicked",
            ));
        }
        #[cfg(test)]
        let mut diagnostic = diagnostic;
        #[cfg(test)]
        super::tests::streamed_family_replan::record_diagnostic(status, &mut diagnostic);
        check_status("cugeo_geometry_cudf_execute_streamed", status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_execute_streamed"));
        }
        if armed.is_some() {
            // SAFETY: the result was just published to this call only.
            unsafe { (self.image.symbols.result_release)(raw) };
            return Err(injected_exhaustion("cugeo_geometry_cudf_execute_streamed"));
        }
        Ok(NativeGroupedResult {
            image: Arc::clone(&self.image),
            raw,
            contract,
            result_version,
            result_owner,
            row_domain_version: result_row_domain_version,
            row_domain_owner: result_row_domain_owner,
            cuda_context: NativeResultCudaContext::of(&context.info),
        })
    }
}
