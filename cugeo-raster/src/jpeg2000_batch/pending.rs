// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct GatherExecution {
    handle: *mut c_void,
    retirement_ordered: bool,
    completion_observed: bool,
}

impl GatherExecution {
    fn empty() -> Self {
        Self {
            handle: ptr::null_mut(),
            retirement_ordered: false,
            completion_observed: false,
        }
    }

    fn close(&mut self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
        if !self.retirement_ordered || !self.completion_observed {
            return Err(Error::Internal(
                "JPEG2000 gather retirement dependencies are not ordered".into(),
            ));
        }
        crate::cuda::check(
            unsafe { cugeo_raster_jpeg2000_batch_gather_execution_release_impl(self.handle) },
            "release JPEG2000 batch gather",
        )?;
        self.handle = ptr::null_mut();
        self.retirement_ordered = false;
        self.completion_observed = false;
        Ok(())
    }
}

impl Drop for GatherExecution {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && (!self.retirement_ordered
                || !self.completion_observed
                || unsafe {
                    cugeo_raster_jpeg2000_batch_gather_execution_release_impl(self.handle)
                } != 0)
        {
            std::process::abort();
        }
    }
}

#[derive(Default)]
struct BatchProgress {
    route: Option<Jpeg2000BatchRoute>,
    decode_count: usize,
    decoded_bytes: usize,
    incomplete_decode: bool,
    decoder_lanes: usize,
    wave_count: usize,
    blocking_wait_count: usize,
    device_to_device_bytes: usize,
    host_to_device_bytes: usize,
    conversion_bytes: usize,
    storage_read_bytes: usize,
    decoder_reused: bool,
    lanes_reused: bool,
}

impl BatchProgress {
    fn record_storage_read(&mut self, bytes: usize) -> Result<()> {
        self.storage_read_bytes =
            checked_add(self.storage_read_bytes, bytes, "batch storage reads")?;
        Ok(())
    }

    fn begin_wave(&mut self, route: Jpeg2000BatchRoute) -> Result<()> {
        self.route = Some(match self.route {
            Some(previous) if previous != route => Jpeg2000BatchRoute::Mixed,
            _ => route,
        });
        self.wave_count = checked_add(self.wave_count, 1, "batch wave count")?;
        Ok(())
    }

    fn record_decode(&mut self, window: Window, pixel_stride: usize) -> Result<()> {
        let pixels = checked_mul(window.width(), window.height(), "decoded pixels")?;
        let bytes = checked_mul(pixels, pixel_stride, "decoded bytes")?;
        self.decoded_bytes = checked_add(self.decoded_bytes, bytes, "operation decoded bytes")?;
        self.decode_count = checked_add(self.decode_count, 1, "batch decode count")?;
        Ok(())
    }

    fn record_gather(
        &mut self,
        output: Jpeg2000BatchOutputSpec,
        requests: usize,
        converted: bool,
    ) -> Result<()> {
        let bytes = checked_mul(
            output.logical_bytes()? / output.request_count,
            requests,
            "gather output bytes",
        )?;
        self.device_to_device_bytes = checked_add(
            self.device_to_device_bytes,
            bytes,
            "batch gather output bytes",
        )?;
        self.host_to_device_bytes = checked_add(
            self.host_to_device_bytes,
            checked_mul(requests, 16, "mapping transfer bytes")?,
            "batch mapping transfer bytes",
        )?;
        if converted {
            self.conversion_bytes =
                checked_add(self.conversion_bytes, bytes, "batch conversion bytes")?;
        }
        Ok(())
    }

    fn write(&self, receipt: &mut Jpeg2000BatchReceipt) {
        receipt.route = self.route.unwrap();
        receipt.decode_count = self.decode_count;
        receipt.decoded_bytes = (!self.incomplete_decode).then_some(self.decoded_bytes);
        receipt.decoder_lanes = self.decoder_lanes;
        receipt.wave_count = self.wave_count;
        receipt.blocking_wait_count = self.blocking_wait_count;
        receipt.device_to_device_bytes = self.device_to_device_bytes;
        receipt.host_to_device_bytes = self.host_to_device_bytes;
        receipt.conversion_bytes = self.conversion_bytes;
        receipt.storage_read_bytes = self.storage_read_bytes;
        receipt.decoder_reused = self.decoder_reused;
        receipt.lanes_reused = self.lanes_reused;
    }
}

/// One reserved bank, source binding, pool/resources and internal streams retained
/// through host-observed completion. The caller retains writable output, its
/// context and caller stream until successful completion. Query observes gather
/// readiness without releasing claims; complete blocks only for this work and
/// preserves ownership on error for retry. Drop completes in the captured context
/// and aborts on inherited ownership or unsafe cleanup failure.
pub struct PendingBatch {
    pool: Option<Arc<Mutex<Jpeg2000LanePool>>>,
    bank: usize,
    lanes: Vec<Arc<BatchLane>>,
    progress: BatchProgress,
    gather: GatherExecution,
    wave_in_flight: bool,
    earlier_gathers: Vec<GatherExecution>,
    snapshots: Vec<Arc<Vec<u8>>>,
    context: usize,
    creator_pid: u32,
    started: Instant,
    receipt: Jpeg2000BatchReceipt,
    completed: bool,
    fitting_ceiling: Option<(ScheduleInput, usize)>,
    #[cfg(test)]
    observing: Option<std::sync::mpsc::Sender<()>>,
    #[cfg(test)]
    observation_resume: Option<std::sync::mpsc::Receiver<()>>,
    #[cfg(test)]
    observing_lanes: Option<std::sync::mpsc::Sender<()>>,
}

impl PendingBatch {
    fn require_process(&self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "JPEG2000 pending batch")
    }

    pub fn query(&mut self) -> Result<bool> {
        self.require_process()?;
        PoolConfig::require_context(self.context)?;
        if self.gather.completion_observed {
            return Ok(true);
        }
        if self.completed || self.gather.handle.is_null() {
            return Ok(self.completed);
        }
        let mut complete = 0;
        crate::cuda::check(
            unsafe {
                cugeo_raster_jpeg2000_batch_gather_execution_query_impl(
                    self.gather.handle,
                    &mut complete,
                )
            },
            "query JPEG2000 batch gather",
        )?;
        Ok(complete != 0)
    }

    fn observe_gather(&mut self) -> Result<()> {
        if !self.gather.handle.is_null() && !self.gather.completion_observed {
            #[cfg(test)]
            if let Some(observing) = self.observing.take() {
                observing.send(()).unwrap();
            }
            #[cfg(test)]
            if let Some(resume) = self.observation_resume.take() {
                resume.recv().map_err(|_| {
                    Error::Internal("completion observation controller closed".into())
                })?;
            }
            if !self.query()? {
                crate::cuda::check(
                    unsafe {
                        cugeo_raster_jpeg2000_batch_gather_execution_wait_impl(self.gather.handle)
                    },
                    "wait for JPEG2000 batch gather",
                )?;
            }
            self.gather.completion_observed = true;
        }
        for gather in &mut self.earlier_gathers {
            if gather.completion_observed {
                continue;
            }
            // The last event covers all earlier gathers on the caller stream.
            // Query lets the native owner retire each handle without waiting.
            let mut complete = 0;
            crate::cuda::check(
                unsafe {
                    cugeo_raster_jpeg2000_batch_gather_execution_query_impl(
                        gather.handle,
                        &mut complete,
                    )
                },
                "observe earlier JPEG2000 gather",
            )?;
            if complete == 0 {
                return Err(Error::Internal(
                    "JPEG2000 gather events completed out of order".into(),
                ));
            }
            gather.completion_observed = true;
        }
        Ok(())
    }

    fn order_gather_retirement(&mut self, pool: &Jpeg2000LanePool) -> Result<()> {
        if self.gather.handle.is_null() {
            return Ok(());
        }
        if !self.gather.completion_observed {
            return Err(Error::Internal(
                "JPEG2000 gather completion has not been observed".into(),
            ));
        }
        if !self.gather.retirement_ordered {
            if let Some(arena) = &pool.arena {
                arena.order_retirement_after(&self.gather)?;
            }
            let bank = &pool.banks[self.bank];
            if let Some(mapping) = &bank.mapping {
                mapping.device.order_retirement_after(&self.gather)?;
            }
            if let Some(binding) = &bank.band_map {
                binding
                    .allocation
                    .device
                    .order_retirement_after(&self.gather)?;
            }
            // Worker reuse precedes the next gather's existing lane joins,
            // including mapping copies on a different caller stream.
            for lane in &bank.lanes {
                unsafe {
                    crate::layout_cuda::order_execution_on(self.gather.handle, lane.stream()?)
                }?;
            }
            // Close may destroy only one event before returning an error.
            // Retrying close must not query or enqueue against that event.
            self.gather.retirement_ordered = true;
            for gather in &mut self.earlier_gathers {
                gather.retirement_ordered = true;
            }
        }
        Ok(())
    }

    fn observe_lanes(&mut self) -> Result<()> {
        #[cfg(test)]
        if let Some(observing) = self.observing_lanes.take() {
            observing.send(()).unwrap();
        }
        for lane in &self.lanes {
            lane.wait()?;
        }
        Ok(())
    }

    fn finish_wave(&mut self) -> Result<()> {
        self.observe_gather()?;
        let shared = Arc::clone(self.pool.as_ref().unwrap());
        {
            let pool = shared
                .lock()
                .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
            self.order_gather_retirement(&pool)?;
        }
        self.observe_lanes()?;
        let _pool = shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
        for gather in &mut self.earlier_gathers {
            gather.close()?;
        }
        self.earlier_gathers.clear();
        self.gather.close()?;
        self.progress.blocking_wait_count += usize::from(self.wave_in_flight);
        self.wave_in_flight = false;
        Ok(())
    }

    fn release(&mut self, pool: &mut Jpeg2000LanePool) -> Result<()> {
        for lane in &pool.banks[self.bank].lanes[..self.lanes.len()] {
            lane.release()?;
        }
        pool.banks[self.bank].leased = false;
        // Native lane references retire before the shared owner can release admission.
        self.lanes.clear();
        self.snapshots.clear();
        self.pool = None;
        self.completed = true;
        let mut generation = pool
            .available
            .0
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 availability mutex poisoned".into()))?;
        *generation = generation.wrapping_add(1);
        pool.available.1.notify_all();
        Ok(())
    }

    pub fn complete(&mut self) -> Result<Jpeg2000BatchReceipt> {
        self.require_process()?;
        PoolConfig::require_context(self.context)?;
        if self.completed {
            return Ok(self.receipt);
        }
        self.finish_wave()?;
        let shared = Arc::clone(self.pool.as_ref().unwrap());
        let mut pool = shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 lane pool mutex poisoned".into()))?;
        let memory = pool.decoder.as_ref().unwrap().memory()?;
        self.receipt.device_scratch_high_water_bytes = memory.device_peak;
        self.receipt.pinned_scratch_high_water_bytes = memory.pinned_peak;
        self.receipt.device_allocation_calls = memory.device_allocations;
        self.receipt.pinned_allocation_calls = memory.pinned_allocations;
        self.receipt.arena_bytes = pool.arena.as_ref().map_or(0, |arena| arena.bytes);
        (
            self.receipt.native_retained_bytes,
            self.receipt.native_peak_bytes,
        ) = pool.snapshot()?;
        self.receipt.mapping_bytes = pool
            .banks
            .iter()
            .filter_map(|bank| bank.mapping.as_ref())
            .map(|mapping| mapping.capacity as u64 * 16)
            .sum();
        let first = pool.banks[0].band_map.as_ref();
        let second = pool.banks[1].band_map.as_ref();
        for map in first
            .into_iter()
            .chain(second.filter(|second| first.is_none_or(|first| !Arc::ptr_eq(first, second))))
        {
            self.receipt.mapping_bytes += map.allocation.device.bytes as u64;
        }
        self.progress.write(&mut self.receipt);
        self.release(&mut pool)?;
        if let Some((input, lanes)) = self.fitting_ceiling.take() {
            pool.fitting_schedule = Some(FittingSchedule {
                input,
                lanes,
                retained: pool.retained_facts(memory)?,
            });
        }
        drop(pool);
        self.receipt.duration_ns = self
            .started
            .elapsed()
            .as_nanos()
            .try_into()
            .unwrap_or(u64::MAX);
        Ok(self.receipt)
    }
}

struct ProvisionalLanes {
    lanes: Vec<Arc<BatchLane>>,
    _owner: Arc<Mutex<Jpeg2000LanePool>>,
    context: usize,
    armed: bool,
}

impl Drop for ProvisionalLanes {
    fn drop(&mut self) {
        if self.armed
            && crate::cuda::with_context(self.context, || {
                for lane in &self.lanes {
                    lane.release()?;
                }
                Ok(())
            })
            .is_err()
        {
            std::process::abort();
        }
    }
}

struct Submission<'a> {
    pending: Option<PendingBatch>,
    retry_progress: &'a mut BatchProgress,
}

impl Submission<'_> {
    fn publish(mut self) -> Result<PendingBatch> {
        let pending = self.pending.as_ref().unwrap();
        let shared = Arc::clone(pending.pool.as_ref().unwrap());
        let mut pool = shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
        pool.banks[pending.bank].used = true;
        Ok(self.pending.take().unwrap())
    }
}

impl Drop for Submission<'_> {
    fn drop(&mut self) {
        if let Some(pending) = self.pending.as_mut() {
            if crate::cuda::with_context(pending.context, || {
                pending.finish_wave()?;
                let shared = Arc::clone(pending.pool.as_ref().unwrap());
                let mut pool = shared
                    .lock()
                    .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
                pending.release(&mut pool)
            })
            .is_err()
            {
                std::process::abort();
            }
            *self.retry_progress = std::mem::take(&mut pending.progress);
        }
    }
}
impl Drop for PendingBatch {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        if !self.completed
            && crate::cuda::with_context(self.context, || self.complete().map(|_| ())).is_err()
        {
            std::process::abort();
        }
    }
}
