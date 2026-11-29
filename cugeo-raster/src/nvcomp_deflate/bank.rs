// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct DeflateTiffBank {
    _binding: Arc<crate::cuda::StreamBinding>,
    context: usize,
    stream: usize,
    options: DeflateTiffReaderOptions,
    input_alignment: usize,
    pinned_upload: ScratchBuffer,
    pinned_results: ScratchBuffer,
    device_upload: ScratchBuffer,
    device_results: ScratchBuffer,
    device_arena: ScratchBuffer,
    device_temp: ScratchBuffer,
    started: *mut c_void,
    finished: *mut c_void,
    submissions: usize,
    in_flight: bool,
}

unsafe impl Send for DeflateTiffBank {}

impl Drop for DeflateTiffBank {
    fn drop(&mut self) {
        let guard =
            crate::cuda::activate_context(self.context).unwrap_or_else(|_| std::process::abort());
        if self.in_flight && unsafe { crate::cuda::synchronize(self.stream as *mut c_void) } != 0 {
            std::process::abort();
        }
        let (buffers, options) = self.buffers_mut();
        let mut freed_to_resource = false;
        for buffer in buffers {
            let resource = resource_for(options, buffer);
            freed_to_resource |= resource.is_some() && !buffer.pointer.is_null();
            // A resource free that fails stays tracked and charged by that
            // resource, whose final destruction drains and releases it.
            let _ = buffer.release(resource, options.stream);
        }
        // Completing the stream-ordered frees lets the caller close the
        // resource as soon as the reader and its last batch are closed.
        if freed_to_resource && unsafe { crate::cuda::synchronize(self.stream as *mut c_void) } != 0
        {
            std::process::abort();
        }
        if unsafe { cudaEventDestroy(self.started) } != 0
            || unsafe { cudaEventDestroy(self.finished) } != 0
        {
            std::process::abort();
        }
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}

struct TilePlan {
    source: usize,
    offset: u64,
    byte_count: usize,
    image_tile: u64,
    expected_bytes: usize,
    row_samples: u32,
    rows: u32,
    predictor: u32,
}

struct Plan {
    sources: Vec<crate::tiff::BatchFileReader>,
    tiles: Vec<TilePlan>,
    pieces: Vec<PieceDescriptor>,
    requests: Vec<RequestDescriptor>,
    output_bytes: u64,
    conversion_bytes: u64,
}

struct SendPointer(*mut u8);
unsafe impl Send for SendPointer {}
unsafe impl Sync for SendPointer {}

impl DeflateTiffBank {
    unsafe fn new(
        options: DeflateTiffReaderOptions,
        binding: Arc<crate::cuda::StreamBinding>,
    ) -> Result<Self> {
        nvcomp_available()?;
        let mut context = ptr::null_mut();
        let status = unsafe { crate::cuda::current_context_raw(&mut context) };
        if status != 0 || context.is_null() {
            return Err(Error::CudaUnavailable(
                "nvCOMP Deflate reader requires a current CUDA context".into(),
            ));
        }
        let mut input_alignment = 0;
        let status =
            unsafe { cugeo_raster_nvcomp_deflate_input_alignment_impl(&mut input_alignment) };
        if status != 0 {
            return Err(Error::Unsupported(format!(
                "nvCOMP Deflate alignment query failed with status {status}"
            )));
        }
        if input_alignment == 0 || INPUT_SLOT_ALIGNMENT % input_alignment != 0 {
            return Err(Error::Unsupported(format!(
                "nvCOMP Deflate input alignment {input_alignment} is unsupported"
            )));
        }
        validate_resources(&options, context as usize)?;
        let mut started = ptr::null_mut();
        let mut finished = ptr::null_mut();
        let status = unsafe { cudaEventCreate(&mut started) };
        if status != 0 {
            return Err(Error::Cuda(format!("cudaEventCreate failed with {status}")));
        }
        let status = unsafe { cudaEventCreate(&mut finished) };
        if status != 0 {
            unsafe { cudaEventDestroy(started) };
            return Err(Error::Cuda(format!("cudaEventCreate failed with {status}")));
        }
        Ok(Self {
            _binding: binding,
            context: context as usize,
            stream: options.stream,
            options,
            input_alignment,
            pinned_upload: ScratchBuffer::empty(Residency::PinnedHost),
            pinned_results: ScratchBuffer::empty(Residency::PinnedHost),
            device_upload: ScratchBuffer::empty(Residency::CudaDevice),
            device_results: ScratchBuffer::empty(Residency::CudaDevice),
            device_arena: ScratchBuffer::empty(Residency::CudaDevice),
            device_temp: ScratchBuffer::empty(Residency::CudaDevice),
            started,
            finished,
            submissions: 0,
            in_flight: false,
        })
    }

    fn buffers_mut(&mut self) -> ([&mut ScratchBuffer; 6], &DeflateTiffReaderOptions) {
        (
            [
                &mut self.pinned_upload,
                &mut self.pinned_results,
                &mut self.device_upload,
                &mut self.device_results,
                &mut self.device_arena,
                &mut self.device_temp,
            ],
            &self.options,
        )
    }

    /// Grow each buffer to at least its size in `buffers_mut` order.
    ///
    /// Buffers that grow are freed first. When any of them belongs to a
    /// resource, the stream is drained so those stream-ordered frees complete
    /// and leave the resource's ledger before the replacement is allocated.
    /// Pinned resource allocation returns host-ready staging.
    fn reserve(&mut self, sizes: [usize; 6], labels: [&str; 6]) -> Result<()> {
        let (mut buffers, options) = self.buffers_mut();
        let stream = options.stream;
        let grow: [bool; 6] = std::array::from_fn(|index| sizes[index] > buffers[index].bytes);
        let mut drain_frees = false;
        for (buffer, grow) in buffers.iter_mut().zip(grow) {
            let resource = resource_for(options, buffer);
            if grow && resource.is_some() {
                drain_frees |= !buffer.pointer.is_null();
            }
            if grow {
                buffer.release(resource, stream)?;
            }
        }
        if drain_frees {
            synchronize(stream, "drain Deflate scratch frees")?;
        }
        for (index, buffer) in buffers.iter_mut().enumerate() {
            if grow[index] {
                let resource = resource_for(options, buffer);
                buffer.allocate(sizes[index], resource, stream, labels[index])?;
            }
        }
        Ok(())
    }

    fn pinned_capacity_bytes(&self) -> usize {
        self.pinned_upload.bytes + self.pinned_results.bytes
    }

    fn device_capacity_bytes(&self) -> usize {
        self.device_upload.bytes
            + self.device_results.bytes
            + self.device_arena.bytes
            + self.device_temp.bytes
    }

    fn submit_current(
        &mut self,
        requests: &mut [DeflateTiffRequest<'_, '_>],
    ) -> Result<PendingData> {
        let total_start = Instant::now();
        let plan = plan(requests, self.context)?;
        let tile_count = plan.tiles.len();
        let request_count = plan.requests.len();
        let piece_count = plan.pieces.len();

        let mut compressed_bytes = 0_usize;
        let mut slots = Vec::with_capacity(tile_count);
        for tile in &plan.tiles {
            let slot = checked_add(compressed_bytes, ZLIB_HEADER_BYTES)?;
            let slot = align_up(slot, INPUT_SLOT_ALIGNMENT, SIZE_OVERFLOW)? - ZLIB_HEADER_BYTES;
            slots.push(slot);
            compressed_bytes = checked_add(slot, tile.byte_count)?;
        }
        let compressed_region = checked_add(compressed_bytes, STAGING_SLACK_BYTES)?;
        let mut upload = RegionLayout::new(compressed_region);
        let input_pointers = upload.array::<u64>(tile_count)?;
        let input_bytes = upload.array::<u64>(tile_count)?;
        let output_capacities = upload.array::<u64>(tile_count)?;
        let output_pointers = upload.array::<u64>(tile_count)?;
        let tiles_offset = upload.array::<TileDescriptor>(tile_count)?;
        let pieces_offset = upload.array::<PieceDescriptor>(piece_count)?;
        let requests_offset = upload.array::<RequestDescriptor>(request_count)?;
        let upload_bytes = upload.end;

        let mut results = RegionLayout::new(0);
        let actual_offset = results.array::<u64>(tile_count)?;
        let status_offset = results.array::<i32>(tile_count)?;
        let tile_results_offset = results.array::<TileResult>(tile_count)?;
        let request_results_offset = results.array::<RequestResult>(request_count)?;
        let device_results_bytes = results.end;
        let mut host_results = RegionLayout::new(0);
        let host_tile_results = host_results.array::<TileResult>(tile_count)?;
        let host_request_results = host_results.array::<RequestResult>(request_count)?;
        let pinned_results_bytes = host_results.end;

        let mut arena_bytes = 0_usize;
        let mut arena_offsets = Vec::with_capacity(tile_count);
        let mut max_tile_bytes = 0;
        for tile in &plan.tiles {
            arena_offsets.push(arena_bytes);
            arena_bytes = checked_add(
                arena_bytes,
                align_up(tile.expected_bytes, TILE_ARENA_ALIGNMENT, SIZE_OVERFLOW)?,
            )?;
            max_tile_bytes = max_tile_bytes.max(tile.expected_bytes);
        }
        // nvCOMP bounds writes by each output capacity; the tail slack keeps a
        // capacity overrun on corrupt input inside this reader's allocation.
        let arena_capacity = checked_add(arena_bytes, ARENA_SLACK_BYTES)?;
        let mut temp_bytes = 0;
        let status = unsafe {
            cugeo_raster_nvcomp_deflate_temp_bytes_impl(
                tile_count,
                max_tile_bytes,
                arena_bytes,
                &mut temp_bytes,
                self.options.stream,
            )
        };
        if status != 0 {
            return Err(Error::Unsupported(format!(
                "nvCOMP Deflate temp-size query failed with status {status}"
            )));
        }

        let pinned_needed = align_up(upload_bytes, ALLOCATION_GRANULE, SIZE_OVERFLOW)?
            .max(self.pinned_upload.bytes)
            + align_up(pinned_results_bytes, ALLOCATION_GRANULE, SIZE_OVERFLOW)?
                .max(self.pinned_results.bytes);
        let device_needed = [
            (upload_bytes, self.device_upload.bytes),
            (device_results_bytes, self.device_results.bytes),
            (arena_capacity, self.device_arena.bytes),
            (temp_bytes, self.device_temp.bytes),
        ]
        .into_iter()
        .try_fold(0_usize, |sum, (needed, current)| {
            checked_add(
                sum,
                align_up(needed, ALLOCATION_GRANULE, SIZE_OVERFLOW)?.max(current),
            )
        })?;
        if let Some(limit) = self.options.max_pinned_bytes {
            if pinned_needed > limit {
                return Err(Error::ResourceLimit(format!(
                    "nvCOMP Deflate batch needs {pinned_needed} pinned bytes; limit is {limit}"
                )));
            }
        }
        if let Some(limit) = self.options.max_device_bytes {
            if device_needed > limit {
                return Err(Error::ResourceLimit(format!(
                    "nvCOMP Deflate batch needs {device_needed} device scratch bytes; limit is {limit}"
                )));
            }
        }
        self.reserve(
            [
                upload_bytes,
                pinned_results_bytes,
                upload_bytes,
                device_results_bytes,
                arena_capacity,
                temp_bytes,
            ],
            [
                "compressed staging",
                "result staging",
                "compressed upload",
                "decode results",
                "decompressed tiles",
                "nvCOMP temp",
            ],
        )?;

        let read_start = Instant::now();
        let host = self.pinned_upload.pointer;
        let codes = read_tiles(&plan, &slots, host, self.options.host_threads.max(1))?;
        let host_read_ns = elapsed_ns(read_start);

        let prepare_start = Instant::now();
        unsafe { ptr::write_bytes(host.add(compressed_bytes), 0, STAGING_SLACK_BYTES) };
        let device = self.device_upload.pointer as u64;
        let arena = self.device_arena.pointer as u64;
        let mut decode_count = 0_usize;
        for (index, tile) in plan.tiles.iter().enumerate() {
            let (code, adler) = codes[index];
            let mut descriptor = TileDescriptor {
                output_offset: arena_offsets[index] as u64,
                decode_index: u32::MAX,
                host_code: code,
                expected_bytes: tile.expected_bytes as u32,
                expected_adler: adler,
                row_samples: tile.row_samples,
                rows: tile.rows,
                predictor: tile.predictor,
                reserved: 0,
            };
            if code == CODE_OK {
                let raw_offset = slots[index] + ZLIB_HEADER_BYTES;
                let raw_bytes = tile.byte_count - ZLIB_HEADER_BYTES - ZLIB_TRAILER_BYTES;
                unsafe {
                    write_at(
                        host,
                        input_pointers,
                        decode_count,
                        device + raw_offset as u64,
                    );
                    write_at(host, input_bytes, decode_count, raw_bytes as u64);
                    write_at(
                        host,
                        output_capacities,
                        decode_count,
                        tile.expected_bytes as u64,
                    );
                    write_at(
                        host,
                        output_pointers,
                        decode_count,
                        arena + arena_offsets[index] as u64,
                    );
                }
                descriptor.decode_index = decode_count as u32;
                decode_count += 1;
            }
            unsafe { write_at(host, tiles_offset, index, descriptor) };
        }
        for (index, piece) in plan.pieces.iter().enumerate() {
            unsafe { write_at(host, pieces_offset, index, *piece) };
        }
        for (index, request) in plan.requests.iter().enumerate() {
            unsafe { write_at(host, requests_offset, index, *request) };
        }
        let device_results = self.device_results.pointer;
        let pinned_results = self.pinned_results.pointer;
        let launch = NativeLaunch {
            host_upload: host.cast(),
            device_upload: self.device_upload.pointer.cast(),
            upload_bytes,
            device_input_pointers: offset_ptr(self.device_upload.pointer, input_pointers),
            device_input_bytes: offset_ptr(self.device_upload.pointer, input_bytes),
            device_output_capacities: offset_ptr(self.device_upload.pointer, output_capacities),
            device_output_pointers: offset_ptr(self.device_upload.pointer, output_pointers),
            decode_count,
            device_tiles: offset_ptr(self.device_upload.pointer, tiles_offset),
            tile_count,
            device_pieces: offset_ptr(self.device_upload.pointer, pieces_offset),
            piece_count,
            device_requests: offset_ptr(self.device_upload.pointer, requests_offset),
            request_count,
            device_tile_arena: self.device_arena.pointer.cast(),
            device_actual_bytes: offset_ptr(device_results, actual_offset).cast_mut(),
            device_statuses: offset_ptr(device_results, status_offset).cast_mut(),
            device_tile_results: offset_ptr(device_results, tile_results_offset).cast_mut(),
            device_request_results: offset_ptr(device_results, request_results_offset).cast_mut(),
            host_tile_results: offset_ptr(pinned_results, host_tile_results).cast_mut(),
            host_request_results: offset_ptr(pinned_results, host_request_results).cast_mut(),
            started: self.started,
            finished: self.finished,
        };
        let host_prepare_ns = elapsed_ns(prepare_start);
        self.in_flight = true;
        let status = unsafe {
            cugeo_raster_nvcomp_deflate_enqueue_impl(
                &launch,
                self.device_temp.pointer.cast(),
                temp_bytes,
                self.stream,
            )
        };
        if status != 0 {
            let wait = unsafe { crate::cuda::synchronize(self.stream as *mut c_void) };
            crate::cuda::require_submission_postcondition_or_abort(wait == 0);
            self.in_flight = false;
            return Err(Error::Cuda(format!(
                "nvCOMP Deflate enqueue failed with status {status}"
            )));
        }
        self.submissions += 1;
        Ok(PendingData {
            plan,
            host_tile_results,
            host_request_results,
            host_read_ns,
            host_prepare_ns,
            upload_bytes,
            pinned_results_bytes,
            temp_bytes,
            total_start,
        })
    }

    fn receipt(&self, pending: &PendingData) -> Result<DeflateTiffReceipt> {
        let PendingData {
            plan,
            host_tile_results,
            host_request_results,
            host_read_ns,
            host_prepare_ns,
            upload_bytes,
            pinned_results_bytes,
            temp_bytes,
            total_start,
        } = pending;
        let tile_count = plan.tiles.len();
        let request_count = plan.requests.len();
        let piece_count = plan.pieces.len();
        let pinned_results = self.pinned_results.pointer;
        let mut milliseconds = 0.0_f32;
        let status =
            unsafe { cudaEventElapsedTime(&mut milliseconds, self.started, self.finished) };
        if status != 0 {
            return Err(Error::Cuda(format!(
                "Deflate timing event query failed with {status}"
            )));
        }
        let device_ns = (f64::from(milliseconds) * 1e6) as u64;

        let tile_results = unsafe {
            std::slice::from_raw_parts(
                pinned_results.add(*host_tile_results).cast::<TileResult>(),
                tile_count,
            )
        };
        let request_results = unsafe {
            std::slice::from_raw_parts(
                pinned_results
                    .add(*host_request_results)
                    .cast::<RequestResult>(),
                request_count,
            )
        };
        let mut results_out = Vec::with_capacity(request_count);
        for result in request_results {
            let status = DeflateTiffStatus::from_code(result.code)?;
            let first = (result.failed_tile_count != 0)
                .then_some(result.first_failed_tile as usize)
                .filter(|tile| *tile < tile_count);
            results_out.push(DeflateTiffRequestResult {
                status,
                failed_tile_count: result.failed_tile_count,
                first_failed_tile: first.map(|tile| plan.tiles[tile].image_tile),
                nvcomp_status: first
                    .filter(|tile| tile_results[*tile].code == CODE_NVCOMP_STATUS)
                    .map(|tile| tile_results[tile].nvcomp_status),
            });
        }
        let failed_request_count = results_out
            .iter()
            .filter(|result| result.status != DeflateTiffStatus::Completed)
            .count();
        let failed_tile_count = tile_results
            .iter()
            .filter(|tile| tile.code != CODE_OK)
            .count();
        let storage_read_bytes = plan.tiles.iter().map(|tile| tile.byte_count as u64).sum();
        let decompressed_bytes = plan
            .tiles
            .iter()
            .map(|tile| tile.expected_bytes as u64)
            .sum();
        Ok(DeflateTiffReceipt {
            results: results_out,
            request_count,
            failed_request_count,
            tile_count,
            failed_tile_count,
            piece_count,
            storage_read_bytes,
            host_to_device_bytes: *upload_bytes as u64,
            device_to_host_bytes: *pinned_results_bytes as u64,
            decompressed_bytes,
            output_bytes: plan.output_bytes,
            conversion_bytes: plan.conversion_bytes,
            pinned_capacity_bytes: self.pinned_capacity_bytes(),
            device_capacity_bytes: self.device_capacity_bytes(),
            nvcomp_temp_bytes: *temp_bytes,
            host_read_ns: *host_read_ns,
            host_prepare_ns: *host_prepare_ns,
            device_ns,
            total_ns: elapsed_ns(*total_start),
            bank_index: 0,
            bank_reused: self.submissions > 1,
            device_allocation_calls: self.device_upload.allocations
                + self.device_results.allocations
                + self.device_arena.allocations
                + self.device_temp.allocations,
            pinned_allocation_calls: self.pinned_upload.allocations
                + self.pinned_results.allocations,
            device_resource: self
                .options
                .device_resource
                .as_ref()
                .map(MemoryResource::info)
                .transpose()?,
            pinned_resource: self
                .options
                .pinned_resource
                .as_ref()
                .map(MemoryResource::info)
                .transpose()?,
        })
    }
}
