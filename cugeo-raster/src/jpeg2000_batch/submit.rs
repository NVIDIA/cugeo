// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
pub(crate) fn fail_gather_after(accepted: usize, retryable: bool) {
    GATHER_FAILURE_COUNTDOWN.set(Some((accepted, retryable)));
}

#[cfg(test)]
thread_local! {
    static GATHER_FAILURE_COUNTDOWN: std::cell::Cell<Option<(usize, bool)>> = const { std::cell::Cell::new(None) };
    static AFTER_CAPACITY_REFUSAL: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn run_capacity_retry_hook() {
    if let Some(hook) = AFTER_CAPACITY_REFUSAL.take() {
        hook();
    }
}

/// Owned observation of a busy acquisition generation. Retains the shared pool
/// after public/source close; reserves no bank or additional admission. Wait
/// blocks on the Condvar until release or shutdown changes the generation, then
/// the caller retries acquisition. It holds no executor lock while waiting.
/// Inherited use returns InvalidArgument before locks; inherited drop aborts.
pub struct BatchAvailability {
    kind: AvailabilityKind,
    creator_pid: u32,
}

enum AvailabilityKind {
    Slots {
        _owner: Arc<Mutex<Jpeg2000LanePool>>,
        available: Arc<(Mutex<u64>, Condvar)>,
        generation: u64,
    },
    Initialization {
        _config: PoolConfig,
        admission: crate::memory_resource::AdmissionAvailability,
    },
}

impl BatchAvailability {
    fn capture(pool: &Jpeg2000LanePool, owner: &Arc<Mutex<Jpeg2000LanePool>>) -> Result<Self> {
        let generation = *pool
            .available
            .0
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 availability mutex poisoned".into()))?;
        Ok(Self {
            kind: AvailabilityKind::Slots {
                _owner: Arc::clone(owner),
                available: Arc::clone(&pool.available),
                generation,
            },
            creator_pid: std::process::id(),
        })
    }

    pub(crate) fn initialization(config: PoolConfig) -> Result<Option<Self>> {
        let Some(admission) = config.admission() else {
            return Ok(None);
        };
        let admission = admission.availability(config.device_bytes())?;
        Ok(Some(Self {
            kind: AvailabilityKind::Initialization {
                _config: config,
                admission,
            },
            creator_pid: std::process::id(),
        }))
    }

    pub(crate) fn require_process(&self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "JPEG2000 availability")
    }

    pub fn wait(&self) -> Result<()> {
        self.require_process()?;
        match &self.kind {
            AvailabilityKind::Initialization { admission, .. } => admission.wait()?,
            AvailabilityKind::Slots {
                available,
                generation,
                ..
            } => {
                let guard = available
                    .0
                    .lock()
                    .map_err(|_| Error::Internal("JPEG2000 availability mutex poisoned".into()))?;
                drop(
                    available
                        .1
                        .wait_while(guard, |g| *g == *generation)
                        .map_err(|_| {
                            Error::Internal("JPEG2000 availability mutex poisoned".into())
                        })?,
                );
            }
        }
        Ok(())
    }
}

impl Drop for BatchAvailability {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
    }
}

// Boxing the existing pending owner would add a heap allocation per submission.
#[allow(clippy::large_enum_variant)]
/// Successful submission or successful no-work busy control result. A submitted
/// pending owner retains all native dependencies; Busy owns only availability.
/// Resource exhaustion is a typed error, distinct from a busy bank.
pub enum BatchSubmission {
    Submitted(PendingBatch),
    Busy(BatchAvailability),
}

#[cfg(test)]
impl BatchSubmission {
    pub(crate) fn pending(self) -> Option<PendingBatch> {
        match self {
            Self::Submitted(pending) => Some(pending),
            Self::Busy(_) => None,
        }
    }
}

/// Submit a batch, retaining its pool bank until completion.
///
/// # Safety
/// The destination and consumer stream must remain valid in the declared
/// context until the pending owner completes or closes successfully.
pub(crate) unsafe fn submit_batch(
    source: &Jpeg2000Source,
    windows: &[Window],
    output: Jpeg2000BatchOutputSpec,
    options: Jpeg2000BatchOptions,
    resources: Option<(MemoryResource, MemoryResource)>,
    indexes: Option<&[u32]>,
) -> Result<BatchSubmission> {
    source.require_process()?;
    let pool = match Pool::try_resolve(None, options.context)? {
        Ok(pool) => pool,
        Err(availability) => return Ok(BatchSubmission::Busy(availability)),
    };
    pool.submit_source(
        source,
        windows,
        output,
        options,
        resources.as_ref(),
        indexes,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn submit_shared(
    sources: &[&Jpeg2000Source],
    selection: BatchSelection<'_>,
    windows: &[Window],
    output: Jpeg2000BatchOutputSpec,
    options: Jpeg2000BatchOptions,
    shared: &Arc<Mutex<Jpeg2000LanePool>>,
    acquisition: &Mutex<()>,
) -> Result<BatchSubmission> {
    for source in sources {
        source.require_process()?;
    }
    let started = Instant::now();
    crate::cuda::require_context(options.context)?;
    if windows.len() != output.request_count {
        return Err(Error::InvalidArgument(
            "JPEG2000 batch window and destination counts differ".into(),
        ));
    }
    if windows
        .iter()
        .any(|window| window.width() != output.width || window.height() != output.height)
    {
        return Err(Error::InvalidArgument(
            "JPEG2000 batch requires uniformly sized windows matching the stacked output".into(),
        ));
    }
    if output.request_count > u32::MAX as usize {
        return Err(Error::Unsupported(
            "JPEG2000 batch request count exceeds the native mapping limit".into(),
        ));
    }
    let mut batch = BoundBatch::build(sources, selection, windows, output)?;
    crate::layout_cuda::validate_device_span(
        output.pointer,
        output.extent,
        options.context,
        "JPEG2000 batch destination",
    )?;

    if options.decoder_lanes > MAX_AUTO_LANES {
        return Err(Error::InvalidArgument(format!(
            "JPEG2000 batch decoder lanes cannot exceed {MAX_AUTO_LANES}"
        )));
    }
    let mut failure = None;
    let mut fresh = false;
    let mut progress = BatchProgress::default();
    loop {
        let slot = checked_mul(
            checked_mul(batch.slot_width, batch.slot_height, "batch slot pixels")?,
            batch.pixel_stride,
            "batch slot bytes",
        )?;
        let mut maximum = accounting::useful_lanes(options.decoder_lanes, batch.unit_count()?);
        if options.arena_capacity_bytes != 0 {
            maximum = maximum.min(options.arena_capacity_bytes / slot / 2);
        }
        if options.native_capacity_bytes != 0 && batch.sources.len() == 1 {
            let pool = shared
                .lock()
                .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
            if pool.matches(options) && !pool.busy() && pool.decoder.is_some() {
                if let Some(fitting) = pool.fitting_schedule.as_ref() {
                    if fitting
                        .input
                        .matches(options, &batch.sources[0].plan, windows.len())
                        && fitting.retained
                            == pool.retained_facts(pool.decoder.as_ref().unwrap().memory()?)?
                    {
                        maximum = maximum.min(fitting.lanes);
                    }
                }
            }
        }
        for lanes in (1..=maximum).rev() {
            let mut reused_idle = false;
            let mut result = submit_scheduled(
                windows,
                output,
                options,
                &batch,
                lanes,
                fresh,
                started,
                &mut reused_idle,
                &mut progress,
                shared,
                acquisition,
            );
            if reused_idle && options.native_capacity_bytes != 0 {
                if let Err(error @ Error::ResourceLimit(_)) = result {
                    failure = Some(error);
                    #[cfg(test)]
                    run_capacity_retry_hook();
                    result = submit_scheduled(
                        windows,
                        output,
                        options,
                        &batch,
                        lanes,
                        true,
                        started,
                        &mut reused_idle,
                        &mut progress,
                        shared,
                        acquisition,
                    );
                }
            }
            match result {
                Ok(submitted @ BatchSubmission::Submitted(_)) => return Ok(submitted),
                Ok(BatchSubmission::Busy(wake)) => {
                    return match failure {
                        Some(error)
                            if progress.wave_count != 0 || progress.storage_read_bytes != 0 =>
                        {
                            Err(error)
                        }
                        _ => Ok(BatchSubmission::Busy(wake)),
                    };
                }
                Err(error @ Error::ResourceLimit(_)) if options.native_capacity_bytes != 0 => {
                    failure = Some(error);
                    #[cfg(test)]
                    run_capacity_retry_hook();
                    fresh = true;
                }
                Err(error) => return Err(error),
            }
        }
        if options.native_capacity_bytes == 0
            || batch
                .sources
                .iter()
                .all(|binding| binding.plan.route != Jpeg2000BatchRoute::TileReuse)
        {
            return Err(failure.unwrap_or_else(|| {
                Error::ResourceLimit("resource limit: no JPEG2000 native schedule fits".into())
            }));
        }
        batch = batch.independent(windows);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn submit_scheduled(
    windows: &[Window],
    output: Jpeg2000BatchOutputSpec,
    options: Jpeg2000BatchOptions,
    batch: &BoundBatch<'_>,
    lanes: usize,
    fresh: bool,
    started: Instant,
    reused_idle: &mut bool,
    progress: &mut BatchProgress,
    shared: &Arc<Mutex<Jpeg2000LanePool>>,
    acquisition: &Mutex<()>,
) -> Result<BatchSubmission> {
    *reused_idle = false;
    let source = batch.sources[0].source;
    let plan = &batch.sources[0].plan;
    let dimensions = (batch.slot_width, batch.slot_height);
    let tile_row_stride = checked_mul(batch.slot_width, batch.pixel_stride, "tile row stride")?;
    let slot_stride = checked_mul(batch.slot_height, tile_row_stride, "tile slot stride")?;
    let arena_bytes = checked_mul(slot_stride, lanes * 2, "two-bank batch arena")?;
    if options.arena_capacity_bytes != 0 && arena_bytes > options.arena_capacity_bytes {
        return Err(Error::ResourceLimit(
            "resource limit: JPEG2000 arena capacity exhausted".into(),
        ));
    }
    let acquisition_guard = acquisition
        .lock()
        .map_err(|_| Error::Internal("JPEG2000 acquisition mutex poisoned".into()))?;
    let mut pool = shared
        .lock()
        .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
    pool.require_acquisitions()?;
    let available = BatchAvailability::capture(&pool, shared)?;
    let bank = if !pool.banks[pool.next_bank].leased {
        pool.next_bank
    } else {
        1 - pool.next_bank
    };
    if pool.banks[bank].leased {
        return Ok(BatchSubmission::Busy(available));
    }
    checked_add(
        output.pointer as usize,
        output.extent,
        "batch destination address",
    )?;
    let lanes = if pool.busy() {
        if !pool.covers(options, dimensions, batch.pixel_stride) {
            return Ok(BatchSubmission::Busy(available));
        }
        lanes.min(pool.lanes)
    } else {
        lanes
    };
    if let Some(decoder) = &pool.decoder {
        if decoder.facts()?.3 < lanes {
            return Ok(BatchSubmission::Busy(available));
        }
    }
    let (snapshot, snapshot_loaded) =
        source.shared_retained_snapshot(options.max_compressed_bytes)?;
    if snapshot_loaded {
        progress.record_storage_read(snapshot.len())?;
    }
    pool.bind_decoder(source, &snapshot)?;
    let mut selected: Vec<_> = pool.banks[bank].lanes.iter().take(lanes).cloned().collect();
    while selected.len() < lanes {
        selected.push(Arc::new(pool.decoder.as_mut().unwrap().lane()?));
    }
    if batch.sources.len() == 1 {
        for lane in &selected {
            lane.bind(pool.decoder.as_ref().unwrap())?;
        }
    }
    if !BatchLane::try_acquire(&selected)? {
        return Ok(BatchSubmission::Busy(available));
    }
    let mut claims = ProvisionalLanes {
        lanes: selected,
        _owner: Arc::clone(shared),
        context: options.context,
        armed: true,
    };
    let retained_compressed_bytes = snapshot.len();
    let mapping_capacity = checked_mul(
        windows.len(),
        batch.sources.len().min(lanes),
        "batch mapping capacity",
    )?;
    let mut decoder_reused = pool.busy();
    for (index, lane) in claims.lanes.iter().enumerate() {
        if index < pool.banks[bank].lanes.len() {
            pool.banks[bank].lanes[index] = Arc::clone(lane);
        } else {
            pool.banks[bank].lanes.push(Arc::clone(lane));
        }
    }
    if !pool.busy() {
        if !fresh && pool.arena.is_some() {
            *reused_idle = true;
            if !pool.covers(options, dimensions, batch.pixel_stride) || pool.lanes < lanes {
                pool.grow(options, dimensions, lanes, batch.pixel_stride)?;
            }
            decoder_reused = true;
        } else {
            pool.retire_idle()?;
            for lane in &claims.lanes {
                lane.retire()?;
            }
            pool.banks[bank].lanes = claims.lanes.clone();
            pool.initialize(
                source,
                dimensions,
                lanes,
                slot_stride,
                mapping_capacity,
                options.max_compressed_bytes,
            )?;
        }
    }
    if pool.banks[bank]
        .mapping
        .as_ref()
        .is_none_or(|m| m.capacity < mapping_capacity)
    {
        pool.banks[bank].mapping = None;
        pool.banks[bank].mapping = Some(Arc::new(MappingAllocation::new(
            mapping_capacity,
            4,
            options.context,
            claims.lanes[0].stream()?,
            pool.resources.as_ref(),
            None,
        )?));
    }
    let band_map = if let Some(indexes) = batch.band_selection.as_ref().and_then(BandSelection::map)
    {
        let found = pool
            .banks
            .iter()
            .filter_map(|bank| bank.band_map.as_ref())
            .find(|binding| binding.indexes.as_ref() == indexes)
            .cloned();
        let binding = if let Some(found) = found {
            found
        } else {
            pool.banks[bank].band_map = None;
            let binding = Arc::new(BandMap::upload(
                indexes,
                options,
                Arc::clone(&claims.lanes[0]),
                pool.resources.as_ref(),
            )?);
            progress.host_to_device_bytes = checked_add(
                progress.host_to_device_bytes,
                binding.allocation.device.bytes,
                "JPEG2000 band map transfer bytes",
            )?;
            binding
        };
        binding
            .ready
            .order_on(options.stream, "order JPEG2000 band map")?;
        let pointer = binding.allocation.device.pointer as *const u32;
        pool.banks[bank].band_map = Some(binding);
        pointer
    } else {
        pool.banks[bank].band_map = None;
        ptr::null()
    };
    // Cross-bank waits capture only published event generations before reuse can record another.
    if pool.banks[1 - bank].used {
        for (lane, before) in claims.lanes.iter().zip(&pool.banks[1 - bank].lanes) {
            lane.follow(before)?;
        }
    }
    let arena = Arc::clone(pool.arena.as_ref().unwrap());
    let mapping = Arc::clone(pool.banks[bank].mapping.as_ref().unwrap());
    let (retained_lanes, retained_stride, retained_width, retained_height) = (
        pool.lanes,
        pool.slot_stride,
        pool.slot_width,
        pool.slot_height,
    );
    let lanes_reused = pool.banks[bank].used;
    let wave_count = batch.unit_count()?.div_ceil(lanes);
    let copies = batch
        .sources
        .iter()
        .map(|binding| binding.outputs.len())
        .sum::<usize>();
    let mut earlier_gathers = Vec::new();
    earlier_gathers
        .try_reserve_exact(copies - 1)
        .map_err(|_| Error::ResourceLimit("JPEG2000 gather owner allocation failed".into()))?;
    let output_bytes = output.logical_bytes()?;
    let mut snapshots = Vec::new();
    snapshots
        .try_reserve_exact(batch.sources.len())
        .map_err(|_| {
            Error::ResourceLimit("JPEG2000 operation snapshot allocation failed".into())
        })?;
    snapshots.push(snapshot);
    let fitting_ceiling =
        (batch.sources.len() == 1 && fresh && options.native_capacity_bytes != 0 && !pool.busy())
            .then(|| {
                (
                    ScheduleInput {
                        route: plan.route,
                        units: plan.units.iter().map(|unit| unit.window).collect(),
                        width: plan.slot_width,
                        height: plan.slot_height,
                        requests: windows.len(),
                        arena_capacity: options.arena_capacity_bytes,
                    },
                    lanes,
                )
            });
    progress.decoder_lanes = progress.decoder_lanes.max(lanes);
    progress.decoder_reused |= decoder_reused;
    progress.lanes_reused |= lanes_reused;
    let pending = PendingBatch {
        pool: Some(Arc::clone(shared)),
        bank,
        lanes: claims.lanes.clone(),
        progress: std::mem::take(progress),
        context: options.context,
        creator_pid: std::process::id(),
        started,
        gather: GatherExecution::empty(),
        wave_in_flight: false,
        earlier_gathers,
        snapshots,
        completed: false,
        fitting_ceiling,
        #[cfg(test)]
        observing: None,
        #[cfg(test)]
        observation_resume: None,
        #[cfg(test)]
        observing_lanes: None,
        receipt: Jpeg2000BatchReceipt {
            route: plan.route,
            request_count: windows.len(),
            decode_count: 0,
            reused_request_count: batch
                .band_selection
                .is_some()
                .then(|| windows.len() - plan.units.len().min(windows.len())),
            decoder_lanes: 0,
            wave_count: 0,
            blocking_wait_count: 0,
            arena_bytes: 0,
            requested_bytes: output_bytes,
            decoded_bytes: None,
            output_bytes,
            conversion_bytes: 0,
            device_to_device_bytes: 0,
            host_to_device_bytes: 0,
            retained_compressed_bytes,
            storage_read_bytes: 0,
            device_scratch_high_water_bytes: 0,
            pinned_scratch_high_water_bytes: 0,
            duration_ns: 0,
            decoder_reused: false,
            lanes_reused: false,
            device_allocation_calls: 0,
            pinned_allocation_calls: 0,
            native_capacity_bytes: pool.capacity(),
            native_retained_bytes: 0,
            native_peak_bytes: 0,
            mapping_bytes: 0,
        },
    };

    pool.banks[bank].leased = true;
    pool.banks[bank].used = false;
    pool.next_bank = 1 - bank;
    claims.armed = false;
    let mut submission = Submission {
        pending: Some(pending),
        retry_progress: progress,
    };
    drop(pool);
    drop(acquisition_guard);
    {
        let pending = submission.pending.as_mut().unwrap();
        for lane in &pending.lanes {
            arena.order_on(lane.stream()?)?;
        }
        mapping.device.order_on(options.stream)?;
        let mut units = batch
            .sources
            .iter()
            .enumerate()
            .flat_map(|(source, binding)| {
                (0..binding.plan.units.len()).map(move |unit| (source, unit))
            });
        let mut last_source = 0;
        let slot_base = arena.pointer + bank * retained_lanes * retained_stride;
        for wave in 0..wave_count {
            let mut wave_units = [(0, 0); MAX_AUTO_LANES];
            let mut active = 0;
            for (slot, unit) in wave_units.iter_mut().zip(units.by_ref().take(lanes)) {
                *slot = unit;
                active += 1;
            }
            let wave_units = &wave_units[..active];
            let by_source = |left: &(usize, usize), right: &(usize, usize)| left.0 == right.0;
            if batch.sources.len() != 1 {
                let _acquisition = acquisition
                    .lock()
                    .map_err(|_| Error::Internal("JPEG2000 acquisition mutex poisoned".into()))?;
                let mut pool = shared
                    .lock()
                    .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
                let decoder = pool.decoder.as_mut().unwrap();
                let mut slot = 0;
                for group in wave_units.chunk_by(by_source) {
                    let source_index = group[0].0;
                    let source = batch.sources[source_index].source;
                    let (snapshot, loaded) =
                        source.shared_retained_snapshot(options.max_compressed_bytes)?;
                    if loaded {
                        pending.progress.record_storage_read(snapshot.len())?;
                    }
                    decoder.bind(source.info(), &snapshot)?;
                    for lane in &pending.lanes[slot..slot + group.len()] {
                        lane.bind(decoder)?;
                    }
                    slot += group.len();
                    if source_index != last_source {
                        pending.receipt.retained_compressed_bytes = checked_add(
                            pending.receipt.retained_compressed_bytes,
                            snapshot.len(),
                            "retained JPEG2000 batch snapshots",
                        )?;
                        pending.snapshots.push(snapshot);
                        last_source = source_index;
                    }
                }
            }
            let mut results = Vec::with_capacity(active);
            std::thread::scope(|scope| {
                let mut threads = Vec::with_capacity(active);
                for (slot, &(source_index, unit_index)) in wave_units.iter().enumerate() {
                    let owner = &pending.lanes[slot];
                    let binding = &batch.sources[source_index];
                    let info = binding.source.info();
                    let unit = binding.plan.units[unit_index];
                    let tile = (binding.plan.route == Jpeg2000BatchRoute::TileReuse).then(|| {
                        (unit.window.y() / info.tile_height * info.tiles_x
                            + unit.window.x() / info.tile_width) as u32
                    });
                    let destination = slot_base + slot * retained_stride;
                    threads.push(scope.spawn(move || {
                        let mut invoked = 0;
                        let result = crate::cuda::with_context(options.context, || unsafe {
                            owner.decode(
                                tile,
                                unit.window,
                                destination,
                                retained_stride,
                                retained_width * info.components * info.dtype.size(),
                                &mut invoked,
                            )
                        });
                        (invoked != 0, result)
                    }));
                }
                for thread in threads {
                    results.push(thread.join().unwrap_or_else(|_| {
                        (
                            false,
                            Err(Error::Internal("JPEG2000 lane worker panicked".into())),
                        )
                    }));
                }
            });
            let mut wave_route = None;
            for ((invoked, result), &(source_index, unit_index)) in results.iter().zip(wave_units) {
                if *invoked {
                    pending.wave_in_flight = true;
                    let binding = &batch.sources[source_index];
                    let route = binding.plan.route;
                    wave_route = Some(match wave_route {
                        Some(previous) if previous != route => Jpeg2000BatchRoute::Mixed,
                        _ => route,
                    });
                    let info = binding.source.info();
                    pending.progress.record_decode(
                        binding.plan.units[unit_index].window,
                        info.components * info.dtype.size(),
                    )?;
                    pending.progress.incomplete_decode |= result.is_err();
                }
            }
            if let Some(route) = wave_route {
                pending.progress.begin_wave(route)?;
            }
            for (_, result) in results {
                result?;
            }
            for lane in &pending.lanes[..active] {
                lane.join(options.stream)?;
            }
            let mut slot = 0;
            for (group_index, group) in wave_units.chunk_by(by_source).enumerate() {
                let (source_index, unit_start) = group[0];
                let binding = &batch.sources[source_index];
                let info = binding.source.info();
                let item = info.dtype.size();
                let tile_pixel_stride = info.components * item;
                let row_stride = retained_width * tile_pixel_stride;
                let unit_end = unit_start + group.len();
                let base = slot_base + slot * retained_stride;
                let mapping_start = checked_mul(group_index, windows.len(), "batch mapping start")?;
                slot += group.len();
                let mut tile_slots = Vec::new();
                let mut source_x = Vec::new();
                let mut source_y = Vec::new();
                let mut destination_requests = Vec::new();
                for (index, mapping) in binding.plan.requests.iter().enumerate() {
                    if (unit_start..unit_end).contains(&mapping.unit) {
                        tile_slots.push((mapping.unit - unit_start) as u32);
                        source_x.push(mapping.x as u32);
                        source_y.push(mapping.y as u32);
                        destination_requests.push(index as u32);
                    }
                }
                let count = tile_slots.len();
                if count > windows.len()
                    || checked_add(mapping_start, count, "batch mapping end")? > mapping.capacity
                {
                    return Err(Error::Internal(
                        "JPEG2000 gather exceeds its mapping slice".into(),
                    ));
                }
                let offset = mapping_start * 16;
                let host = unsafe {
                    std::slice::from_raw_parts_mut((mapping.host + offset) as *mut u32, count * 4)
                };
                for (index, values) in [&tile_slots, &source_x, &source_y, &destination_requests]
                    .iter()
                    .enumerate()
                {
                    host[index * count..(index + 1) * count].copy_from_slice(values);
                }
                for &output in &binding.outputs {
                    let params = NativeGatherParams {
                        tile_arena: base as *const c_void,
                        destination: output.pointer.cast(),
                        tile_slots: tile_slots.as_ptr(),
                        source_x: source_x.as_ptr(),
                        source_y: source_y.as_ptr(),
                        destination_requests: destination_requests.as_ptr(),
                        request_count: count,
                        total_destination_requests: output.request_count,
                        chip_width: output.width,
                        chip_height: output.height,
                        source_bands: info.components,
                        output_bands: output.bands,
                        band_map,
                        tile_width: retained_width,
                        tile_height: retained_height,
                        tile_slot_count: group.len(),
                        tile_slot_stride: retained_stride,
                        tile_row_stride: row_stride,
                        tile_pixel_stride,
                        tile_band_stride: item,
                        tile_arena_extent: retained_stride * group.len(),
                        destination_batch_stride: output.batch_stride,
                        destination_row_stride: output.row_stride,
                        destination_pixel_stride: output.pixel_stride,
                        destination_band_stride: output.band_stride,
                        destination_extent: output.extent,
                        dtype: info.dtype as u32,
                        destination_dtype: match output.dtype {
                            crate::tiff::NativeSampleType::U8 => 1,
                            crate::tiff::NativeSampleType::U16 => 2,
                            crate::tiff::NativeSampleType::I16 => 3,
                            crate::tiff::NativeSampleType::I32 => 4,
                            crate::tiff::NativeSampleType::F32 => 5,
                            crate::tiff::NativeSampleType::F64 => 6,
                        },
                        destination_layout: output.layout as u32,
                        reserved: [0; 2],
                    };
                    #[cfg(test)]
                    GATHER_FAILURE_COUNTDOWN.with(|countdown| match countdown.get() {
                        Some((0, retryable)) => {
                            countdown.set(None);
                            let detail = "injected JPEG2000 gather failure".into();
                            Err(if retryable {
                                Error::ResourceLimit(detail)
                            } else {
                                Error::Cuda(detail)
                            })
                        }
                        Some((remaining, retryable)) => {
                            countdown.set(Some((remaining - 1, retryable)));
                            Ok(())
                        }
                        None => Ok(()),
                    })?;
                    let mut gather = GatherExecution::empty();
                    crate::cuda::check(
                        unsafe {
                            cugeo_raster_jpeg2000_batch_gather_enqueue_impl(
                                &params,
                                options.stream,
                                (mapping.host + offset) as *const u32,
                                (mapping.device.pointer + offset) as *mut c_void,
                                &mut gather.handle,
                            )
                        },
                        "enqueue JPEG2000 batch gather",
                    )?;
                    crate::cuda::require_submission_postcondition_or_abort(
                        !gather.handle.is_null(),
                    );
                    if !pending.gather.handle.is_null() {
                        pending
                            .earlier_gathers
                            .push(std::mem::replace(&mut pending.gather, gather));
                    } else {
                        pending.gather = gather;
                    }
                    pending.progress.record_gather(
                        output,
                        count,
                        output.dtype != info.dtype.into(),
                    )?;
                }
            }
            if wave + 1 < wave_count {
                pending.finish_wave()?;
            }
        }
    }
    Ok(BatchSubmission::Submitted(submission.publish()?))
}

pub(crate) unsafe fn read_many_device(
    source: &Jpeg2000Source,
    windows: &[Window],
    output: Jpeg2000BatchOutputSpec,
    options: Jpeg2000BatchOptions,
    resources: Option<(MemoryResource, MemoryResource)>,
    indexes: Option<&[u32]>,
) -> Result<Jpeg2000BatchReceipt> {
    if let Some((device, pinned)) = &resources {
        device.require_process()?;
        pinned.require_process()?;
    }
    loop {
        match submit_batch(source, windows, output, options, resources.clone(), indexes)? {
            BatchSubmission::Submitted(mut pending) => return pending.complete(),
            BatchSubmission::Busy(wake) => wake.wait()?,
        }
    }
}

fn checked_mul(left: usize, right: usize, name: &str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| Error::ResourceLimit(format!("{name} overflows size_t")))
}

fn checked_add(left: usize, right: usize, name: &str) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| Error::ResourceLimit(format!("{name} overflows size_t")))
}
