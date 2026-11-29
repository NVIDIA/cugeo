// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl EqualityLiveHarness {
    fn execute_desc(
        &self,
        relational_bytes: u64,
        nonce: u64,
    ) -> (
        CugeoGeometryCudfExecutionInput,
        [CugeoGeometryCudfMemoryEnvelope; 4],
        CugeoGeometryCudfExecuteDesc,
    ) {
        let input = CugeoGeometryCudfExecutionInput {
            input_id: self.input_owner.descriptor().input_id,
            read_id: sole_read(&self.program_owner),
            table: self.table,
            table_version: self.input_owner.descriptor().table_version,
            table_owner: self.input_owner.descriptor().table_owner,
            ..CugeoGeometryCudfExecutionInput::new()
        };
        let envelopes = std::array::from_fn(|index| CugeoGeometryCudfMemoryEnvelope {
            domain: CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index as u32,
            bytes: if index == 2 {
                relational_bytes
            } else if index == 3 {
                1024 * 1024
            } else {
                0
            },
            ..CugeoGeometryCudfMemoryEnvelope::new()
        });
        let table_desc = self.input_owner.descriptor();
        let execute = CugeoGeometryCudfExecuteDesc {
            input_count: 1,
            inputs: ptr::null(),
            envelope_count: 4,
            envelopes: ptr::null(),
            parameter_count: 0,
            parameters: ptr::null(),
            expected_program_identity: self.program_info.program_identity,
            result_version: CugeoGeometryCudfIdentity::new(nonce, nonce + 1),
            result_owner: CugeoGeometryCudfIdentity::new(nonce + 2, nonce + 3),
            result_row_domain_version: table_desc.row_domain_version,
            result_row_domain_owner: table_desc.row_domain_owner,
            result_contract: CugeoGeometryCudfResultContractIdentity {

                algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
                result_contract: self.program_info.result_contract_digest,
                physical_program_seal: self.program_info.physical_program_seal,
            },
            ..CugeoGeometryCudfExecuteDesc::new()
        };
        (input, envelopes, execute)
    }

    fn execute(&mut self) -> *mut CugeoGeometryCudfResult {
        self.execute_with_profiler(None)
    }

    fn execute_profiled(&mut self, profiler: &EqualityProfiler) -> *mut CugeoGeometryCudfResult {
        self.execute_with_profiler(Some(profiler))
    }

    fn execute_with_profiler(
        &mut self,
        profiler: Option<&EqualityProfiler>,
    ) -> *mut CugeoGeometryCudfResult {
        let nonce = self.nonce;
        self.nonce += 10;
        let (input, envelopes, mut execute) = self.execute_desc(8 * 1024 * 1024, nonce);
        execute.inputs = &input;
        execute.envelopes = envelopes.as_ptr();
        let mut result = ptr::null_mut();
        let mut diag = diagnostic();
        if let Some(profiler) = profiler {
            profiler.start();
        }
        let status =
            self.native
                .execute(self.context, self.program, &execute, &mut result, &mut diag);
        if let Some(profiler) = profiler {
            profiler.stop();
        }
        let diagnostic_message = unsafe { CStr::from_ptr(diag.message.as_ptr()) }.to_string_lossy();
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "Equal execute diagnostic status {}: {diagnostic_message}",
            diag.status
        );
        assert!(!result.is_null());
        self.assert_current_resource_observer_clean();
        result
    }

    fn assert_host(&self, result: *mut CugeoGeometryCudfResult) {
        self.assert_result_field_order();
        let fields = self.result_fields();
        let mut values = vec![vec![0xa5_u8; self.rows]; fields.len()];
        let mut validity = vec![vec![0xa5_u8; self.rows]; fields.len()];
        let mut columns = fields
            .iter()
            .enumerate()
            .map(|(index, field)| CugeoGeometryCudfMutableHostColumnDesc {
                field_id: field.field_id,
                logical_type: field.logical_type,
                decimal_precision: field.decimal_precision,
                decimal_scale: field.decimal_scale,
                time_unit: field.time_unit,
                timestamp_adjusted_to_utc: field.timestamp_adjusted_to_utc,
                type_digest: field.type_digest,
                nullable: field.nullable,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                field_name: field.name,
                row_count: self.rows as u64,
                values: if self.rows == 0 {
                    ptr::null_mut()
                } else {
                    values[index].as_mut_ptr().cast()
                },
                values_bytes: self.rows as u64,
                text_offsets: ptr::null_mut(),
                text_offsets_bytes: 0,
                text_chars: ptr::null_mut(),
                text_chars_bytes: 0,
                validity: if field.nullable == 0 || self.rows == 0 {
                    ptr::null_mut()
                } else {
                    validity[index].as_mut_ptr()
                },
                validity_bytes: if field.nullable == 0 {
                    0
                } else {
                    self.rows as u64
                },
                ..CugeoGeometryCudfMutableHostColumnDesc::new()
            })
            .collect::<Vec<_>>();
        let mut output = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: self.rows as u64,
            column_count: columns.len() as u64,
            columns: columns.as_mut_ptr(),
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        let mut diag = diagnostic();
        assert_eq!(
            self.native.result_to_host(result, &mut output, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        self.assert_current_resource_observer_clean();
        for (ordinal, expected) in self.equality_expected().iter().enumerate() {
            for row in 0..self.rows {
                let left = equality_live_operand_value(expected.left, expected.kind, row);
                let right = equality_live_operand_value(expected.right, expected.kind, row);
                let valid = left.is_some() && right.is_some();
                if fields[ordinal].nullable != 0 {
                    assert_eq!(
                        validity[ordinal][row],
                        u8::from(valid),
                        "validity ordinal {ordinal} row {row}"
                    );
                } else {
                    assert!(valid);
                }
                if valid {
                    assert_eq!(
                        values[ordinal][row],
                        u8::from(left == right),
                        "value ordinal {ordinal} row {row}"
                    );
                }
            }
        }
    }

    fn assert_cuda(&self, result: *mut CugeoGeometryCudfResult) {
        self.assert_result_field_order();
        let stream = self.cuda.create_stream(self.context_info.cuda_context);
        let consumer = CugeoGeometryCudfCudaConsumer {
            device_ordinal: self.context_info.device_ordinal,
            cuda_context: self.context_info.cuda_context,
            consumer_stream: stream,
            context_identity: self.context_info.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        };
        let mut view = CugeoGeometryCudfTableView {
            shape: 0,
            row_count: 0,
            column_count: 0,
            columns: ptr::null(),
            contract: CugeoGeometryCudfResultContractIdentity {

                algorithm: 0,
                result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
                physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            },
            ..CugeoGeometryCudfTableView::new()
        };
        let mut lease = ptr::null_mut();
        let mut diag = diagnostic();
        assert_eq!(
            self.native
                .borrow_result_cuda(result, &consumer, &mut view, &mut lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_eq!((view.row_count, view.column_count), (self.rows as u64, 48));
        let columns = unsafe { std::slice::from_raw_parts(view.columns, 48) };
        assert_eq!(view.shape, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
        assert_eq!(
            view.contract,
            CugeoGeometryCudfResultContractIdentity {

                algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
                result_contract: self.program_info.result_contract_digest,
                physical_program_seal: self.program_info.physical_program_seal,
            }
        );
        assert!(columns
            .iter()
            .all(|column| column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN));
        let field_ids = columns
            .iter()
            .map(|column| column.field_id)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            field_ids.len(),
            48,
            "projected provenance identities remain distinct"
        );
        for (ordinal, column) in columns.iter().enumerate() {
            let field = &self.result_fields()[ordinal];
            assert_eq!(column.field_id, field.field_id);
            assert_eq!(column.nullable, field.nullable);
            assert_eq!(column.row_count, self.rows as u64);
            assert_eq!(column.values_bytes, self.rows as u64);
            if self.rows == 0 {
                assert!(column.values.is_null());
                assert!(column.validity.data.is_null());
                assert_eq!(column.validity.byte_length, 0);
            } else {
                assert!(!column.values.is_null());
                if column.nullable == 0 {
                    assert_eq!(column.validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
                    assert!(column.validity.data.is_null());
                    assert_eq!(column.validity.byte_length, 0);
                } else {
                    assert_eq!(column.validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0);
                    assert!(!column.validity.data.is_null());
                    assert_eq!(column.validity.byte_length, 1);
                }
                assert_eq!(column.validity.bit_offset, 0);
            }
        }
        if self.rows != 0 {
            assert_equality_live_columns_do_not_alias(columns);
        } else {
            assert!(columns
                .iter()
                .all(|column| column.values.is_null() && column.values_bytes == 0));
        }
        diag = diagnostic();
        assert_eq!(
            self.native.release_result_lease(lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        self.assert_current_resource_observer_clean();
        self.cuda
            .destroy_stream(self.context_info.cuda_context, stream);
    }

    fn assert_cuda_result_first(&self, result: *mut CugeoGeometryCudfResult) {
        let stream = self.cuda.create_stream(self.context_info.cuda_context);
        let consumer = CugeoGeometryCudfCudaConsumer {
            device_ordinal: self.context_info.device_ordinal,
            cuda_context: self.context_info.cuda_context,
            consumer_stream: stream,
            context_identity: self.context_info.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        };
        let mut view = CugeoGeometryCudfTableView {
            shape: 0,
            row_count: 0,
            column_count: 0,
            columns: ptr::null(),
            contract: CugeoGeometryCudfResultContractIdentity {

                algorithm: 0,
                result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
                physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            },
            ..CugeoGeometryCudfTableView::new()
        };
        let mut lease = ptr::null_mut();
        let mut diag = diagnostic();
        assert_eq!(
            self.native
                .borrow_result_cuda(result, &consumer, &mut view, &mut lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        let columns = unsafe { std::slice::from_raw_parts(view.columns, 48) };
        assert_equality_live_columns_do_not_alias(columns);
        let first_values = columns[1].values;
        let second_values = columns[9].values;
        let first_validity = columns[1].validity.data;
        let second_validity = columns[9].validity.data;
        self.native.release_result(result);
        let mut first = [0xff_u8; 3];
        let mut second = [0xff_u8; 3];
        let mut first_mask = [0xff_u8; 1];
        let mut second_mask = [0xff_u8; 1];
        self.cuda.copy_to_host_async(
            self.context_info.cuda_context,
            stream,
            first.as_mut_ptr().cast(),
            first_values,
            first.len(),
        );
        self.cuda.copy_to_host_async(
            self.context_info.cuda_context,
            stream,
            second.as_mut_ptr().cast(),
            second_values,
            second.len(),
        );
        self.cuda.copy_to_host_async(
            self.context_info.cuda_context,
            stream,
            first_mask.as_mut_ptr().cast(),
            first_validity,
            first_mask.len(),
        );
        self.cuda.copy_to_host_async(
            self.context_info.cuda_context,
            stream,
            second_mask.as_mut_ptr().cast(),
            second_validity,
            second_mask.len(),
        );
        diag = diagnostic();
        assert_eq!(
            self.native.release_result_lease(lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_eq!(first, second);
        assert_eq!((first[0], first[2]), (1, 1));
        assert_eq!(first_mask, second_mask);
        assert_eq!(first_mask[0] & 0b111, 0b101);
        self.assert_current_resource_observer_clean();
        self.cuda
            .destroy_stream(self.context_info.cuda_context, stream);
    }

    fn release_callers(&mut self) {
        if !self.table.is_null() {
            self.native.release_table(self.table);
            self.table = ptr::null_mut();
        }
        if !self.program.is_null() {
            self.native.release_program(self.program);
            self.program = ptr::null_mut();
        }
    }

    /// [`poison_released_input`] over this harness's input allocations.
    fn poison_released_input(&self) {
        poison_released_input(
            &self.cuda,
            self.context_info.cuda_context,
            self.producer_stream,
            &self.owner_calls,
            &self.allocations,
        );
    }

    fn finish(mut self) {
        self.release_callers();
        assert_eq!(self.owner_calls.load(Ordering::Acquire), 1);
        let memory = self.native.context_memory_telemetry(self.context);
        assert_eq!(memory.live_queries, 0);
        assert_eq!(memory.live_input_reservations, 0);
        assert_eq!(memory.live_result_reservations, 0);
        assert_eq!(memory.live_export_reservations, 0);
        assert_eq!(memory.live_export_resource_adaptors, 0);
        for (allocation, _) in self.allocations.drain(..) {
            self.cuda.free(self.context_info.cuda_context, allocation);
        }
        self.cuda
            .destroy_stream(self.context_info.cuda_context, self.producer_stream);
        self.native.verify_pinned_resource();
        if !self.current_resource_observer.is_null() {
            assert_current_resource_sentinel_retired(
                self.native
                    .release_current_resource_observer(self.current_resource_observer),
            );
        }
        if !self.context.is_null() {
            self.native.release_context(self.context);
        }
        self.native.release_context(self.compatible_context);
        let _ = (&self.cuda_accesses, &self.device_columns);
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_equality_profiles_all_three_types_execution_range() {
    let mut harness = EqualityLiveHarness::new_profiled_without_current_resource_observer(3);
    let profiler = EqualityProfiler::load();
    let result = harness.execute_profiled(&profiler);
    harness.assert_host(result);
    harness.native.release_result(result);
    harness.finish();
    println!(
        "phase5-equality-profile-v1 rows=3 columns=48 equalities_by_operand_type=boolean:16,int32:16,int64:16 result=correct"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_equality_executes_cuda_host_and_zero_rows() {
    for rows in [3, 0] {
        let mut harness = EqualityLiveHarness::new(rows);
        let result = harness.execute();
        // The result stays readable after the caller releases its table and
        // program. Whether the input owner has run while the result is live is
        // unspecified (api.h); it runs once, by the time the result is released.
        harness.release_callers();
        assert!(harness.owner_calls.load(Ordering::Acquire) <= 1);
        harness.poison_released_input();
        harness.assert_cuda(result);
        harness.assert_host(result);
        harness.native.release_result(result);
        harness.finish();
    }
    let mut repeated = EqualityLiveHarness::new_variant(3, true);
    let result = repeated.execute();
    repeated.assert_host(result);
    repeated.assert_cuda_result_first(result);
    repeated.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_equality_failures_roll_back_and_retry_same_context() {
    let mut harness = EqualityLiveHarness::new(3);
    let initial = harness.native.context_memory_telemetry(harness.context);
    let (input, envelopes, mut cap_execute) = harness.execute_desc(1, 1200);
    cap_execute.inputs = &input;
    cap_execute.envelopes = envelopes.as_ptr();
    let mut rejected = ptr::null_mut();
    let mut diag = diagnostic();
    assert_eq!(
        harness.native.execute(
            harness.context,
            harness.program,
            &cap_execute,
            &mut rejected,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
    );
    assert!(rejected.is_null());
    assert_current_resource_sentinel(
        harness
            .native
            .current_resource_telemetry(harness.current_resource_observer),
    );
    let after_cap = harness.native.context_memory_telemetry(harness.context);
    assert_equality_no_live_memory_residue(&after_cap, &initial);
    assert_eq!(
        after_cap.published_result_reservations,
        initial.published_result_reservations
    );
    harness.execute_host_release_assert_retired();


    for (offset, failure_stage) in [
        CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE,
        CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD,
    ]
    .into_iter()
    .enumerate()
    {
        let before = harness.native.context_memory_telemetry(harness.context);
        let (input, envelopes, mut publication_execute) =
            harness.execute_desc(8 * 1024 * 1024, 1220 + offset as u64 * 10);
        publication_execute.inputs = &input;
        publication_execute.envelopes = envelopes.as_ptr();
        diag = diagnostic();
        assert_eq!(
            harness.native.execute_fail_result_state_once(
                harness.context,
                harness.program,
                &publication_execute,
                failure_stage,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        );
        assert_current_resource_sentinel(
            harness
                .native
                .current_resource_telemetry(harness.current_resource_observer),
        );
        let failed = harness.native.context_memory_telemetry(harness.context);
        assert_eq!(failed.live_queries, 0);
        assert_eq!(failed.live_result_reservations, 0);
        assert_eq!(failed.live_export_reservations, 0);
        assert_eq!(failed.admitted_queries, before.admitted_queries + 1);
        assert_eq!(
            failed.published_result_reservations,
            before.published_result_reservations + 1
        );
        assert_eq!(
            failed.retired_result_reservations,
            before.retired_result_reservations + 1
        );

        harness.execute_host_release_assert_retired();
    }

    harness.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_equality_arrow_libcudf_survives_early_caller_result_context_release() {
    for schema_first in [true, false] {
        let mut harness = EqualityLiveHarness::new(3);
        let result = harness.execute();
        let stream = harness
            .cuda
            .create_stream(harness.context_info.cuda_context);
        let consumer = CugeoGeometryCudfCudaConsumer {
            device_ordinal: harness.context_info.device_ordinal,
            cuda_context: harness.context_info.cuda_context,
            consumer_stream: stream,
            context_identity: harness.context_info.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        };
        let mut schema = ArrowSchema::default();
        let mut device = ArrowDeviceArray::default();
        let mut diag = diagnostic();
        assert_eq!(
            harness.native.export_result_arrow_device(
                result,
                &consumer,
                &mut schema,
                &mut device,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_eq!((schema.n_children, device.array.n_children), (48, 48));
        assert_eq!(device.device_type, ARROW_DEVICE_CUDA);
        assert_eq!(
            device.device_id,
            i64::from(harness.context_info.device_ordinal)
        );
        assert!(!device.sync_event.is_null());
        let fields = harness.result_fields().to_vec();
        let schema_children = unsafe { std::slice::from_raw_parts(schema.children, 48) };
        let array_children = unsafe { std::slice::from_raw_parts(device.array.children, 48) };
        let mut arrow_value_pointers = BTreeSet::new();
        for ordinal in 0..48 {
            let schema_child = unsafe { &*schema_children[ordinal] };
            let array_child = unsafe { &*array_children[ordinal] };
            assert_eq!(
                unsafe { CStr::from_ptr(schema_child.format) }.to_bytes(),
                b"b"
            );
            let expected_name = unsafe {
                std::slice::from_raw_parts(
                    fields[ordinal].name.data,
                    fields[ordinal].name.size as usize,
                )
            };
            assert_eq!(
                unsafe { CStr::from_ptr(schema_child.name) }.to_bytes(),
                expected_name
            );
            assert_eq!(
                schema_child.flags,
                if fields[ordinal].nullable == 0 {
                    0
                } else {
                    ARROW_FLAG_NULLABLE
                }
            );
            assert_eq!(array_child.length, 3);
            assert_eq!(array_child.n_buffers, 2);
            let expected = harness.equality_expected()[ordinal];
            let expected_nulls = if matches!(expected.left, EqualityLiveOperand::NullLiteral)
                || matches!(expected.right, EqualityLiveOperand::NullLiteral)
            {
                3
            } else if matches!(
                expected.left,
                EqualityLiveOperand::Field { nullable: true, .. }
            ) || matches!(
                expected.right,
                EqualityLiveOperand::Field { nullable: true, .. }
            ) {
                1
            } else {
                0
            };
            assert_eq!(array_child.null_count, expected_nulls);
            let buffers = unsafe { std::slice::from_raw_parts(array_child.buffers, 2) };
            assert_eq!(buffers[0].is_null(), expected_nulls == 0);
            assert!(!buffers[1].is_null());
            arrow_value_pointers.insert(buffers[1] as usize);
        }
        assert_eq!(arrow_value_pointers.len(), 48);
        for (left, right) in
            [(2, 8), (6, 9), (18, 24), (22, 25), (34, 40), (38, 41)]
        {
            let left_buffers =
                unsafe { std::slice::from_raw_parts((*array_children[left]).buffers, 2) };
            let right_buffers =
                unsafe { std::slice::from_raw_parts((*array_children[right]).buffers, 2) };
            assert_ne!(left_buffers[1], right_buffers[1]);
        }
        assert_current_resource_sentinel(
            harness
                .native
                .current_resource_telemetry(harness.current_resource_observer),
        );

        harness.release_callers();
        assert!(harness.owner_calls.load(Ordering::Acquire) <= 1);
        harness.poison_released_input();
        harness.native.release_result(result);
        harness.native.release_context(harness.context);
        harness.context = ptr::null_mut();

        let mut values = vec![vec![0xa5_u8; 3]; 48];
        let mut validity = vec![vec![0xa5_u8; 3]; 48];
        let mut columns = fields
            .iter()
            .enumerate()
            .map(|(index, field)| CugeoGeometryCudfMutableHostColumnDesc {
                field_id: field.field_id,
                logical_type: field.logical_type,
                decimal_precision: field.decimal_precision,
                decimal_scale: field.decimal_scale,
                time_unit: field.time_unit,
                timestamp_adjusted_to_utc: field.timestamp_adjusted_to_utc,
                type_digest: field.type_digest,
                nullable: field.nullable,
                layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                field_name: field.name,
                row_count: 3,
                values: values[index].as_mut_ptr().cast(),
                values_bytes: 3,
                text_offsets: ptr::null_mut(),
                text_offsets_bytes: 0,
                text_chars: ptr::null_mut(),
                text_chars_bytes: 0,
                validity: validity[index].as_mut_ptr(),
                validity_bytes: 3,
                ..CugeoGeometryCudfMutableHostColumnDesc::new()
            })
            .collect::<Vec<_>>();
        let mut host = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: 3,
            column_count: 48,
            columns: columns.as_mut_ptr(),
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        diag = diagnostic();
        assert_eq!(
            harness
                .native
                .consume_arrow_device_with_cudf(&schema, &device, stream, &mut host, &mut diag,),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_current_resource_sentinel(
            harness
                .native
                .current_resource_telemetry(harness.current_resource_observer),
        );
        for (ordinal, expected) in harness.equality_expected().iter().enumerate() {
            for row in 0..3 {
                let left = equality_live_operand_value(expected.left, expected.kind, row);
                let right = equality_live_operand_value(expected.right, expected.kind, row);
                let valid = left.is_some() && right.is_some();
                assert_eq!(validity[ordinal][row], u8::from(valid));
                if valid {
                    assert_eq!(values[ordinal][row], u8::from(left == right));
                }
            }
        }
        let schema_release = schema.release.unwrap();
        let array_release = device.array.release.unwrap();
        if schema_first {
            unsafe { schema_release(&mut schema) };
            unsafe { array_release(&mut device.array) };
        } else {
            unsafe { array_release(&mut device.array) };
            unsafe { schema_release(&mut schema) };
        }
        assert_eq!(harness.owner_calls.load(Ordering::Acquire), 1);
        for (allocation, _) in harness.allocations.drain(..) {
            harness
                .cuda
                .free(harness.context_info.cuda_context, allocation);
        }
        harness
            .cuda
            .destroy_stream(harness.context_info.cuda_context, stream);
        harness
            .cuda
            .destroy_stream(harness.context_info.cuda_context, harness.producer_stream);
        harness.native.verify_pinned_resource();
        assert_current_resource_sentinel_retired(
            harness
                .native
                .release_current_resource_observer(harness.current_resource_observer),
        );
        harness.native.release_context(harness.compatible_context);
    }
}
