// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct Bank {
    lanes: Vec<Arc<BatchLane>>,
    mapping: Option<Arc<MappingAllocation>>,
    band_map: Option<Arc<BandMap>>,
    leased: bool,
    used: bool,
}

struct ScheduleInput {
    route: Jpeg2000BatchRoute,
    units: Vec<Window>,
    width: usize,
    height: usize,
    requests: usize,
    arena_capacity: usize,
}

impl ScheduleInput {
    fn matches(&self, options: Jpeg2000BatchOptions, plan: &BatchPlan, requests: usize) -> bool {
        self.route == plan.route
            && self.width == plan.slot_width
            && self.height == plan.slot_height
            && self.requests == requests
            && self.arena_capacity == options.arena_capacity_bytes
            && self
                .units
                .iter()
                .copied()
                .eq(plan.units.iter().map(|unit| unit.window))
    }
}

#[derive(PartialEq, Eq)]
struct RetainedScheduleFacts {
    width: usize,
    height: usize,
    lanes: usize,
    device: u64,
    pinned: u64,
    device_allocations: u64,
    pinned_allocations: u64,
}

struct FittingSchedule {
    input: ScheduleInput,
    retained: RetainedScheduleFacts,
    lanes: usize,
}

pub(crate) struct Jpeg2000LanePool {
    creator_pid: u32,
    banks: [Bank; 2],
    arena: Option<Arc<DeviceAllocation>>,
    decoder: Option<BatchDecoder>,
    resources: Option<(MemoryResource, MemoryResource)>,
    slot_stride: usize,
    slot_width: usize,
    slot_height: usize,
    lanes: usize,
    options: Jpeg2000BatchOptions,
    next_bank: usize,
    fitting_schedule: Option<FittingSchedule>,
    available: Arc<(Mutex<u64>, Condvar)>,
    config: Option<PoolConfig>,
    shutdown: bool,
    _admission: Option<MemoryAdmissionLease>,
}

impl Jpeg2000LanePool {
    pub(crate) fn from_config(
        config: PoolConfig,
        lease: Option<MemoryAdmissionLease>,
    ) -> Result<Self> {
        let mut pool = Self::empty(config.options()?, Some(config.resources().clone()));
        pool.config = Some(config);
        pool._admission = lease;
        Ok(pool)
    }

    pub(crate) fn info(&self) -> Result<PoolInfo> {
        let config = self
            .config
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("pool has no resource pair".into()))?;
        let (_, warmed_states, leased_states, _) = self
            .decoder
            .as_ref()
            .map(|decoder| decoder.facts())
            .transpose()?
            .unwrap_or_default();
        Ok(PoolInfo {
            device: config.resources().0.info()?,
            pinned: config.resources().1.info()?,
            decoder_lanes: config.decoder_lanes(),
            lane_ceiling: config.lane_ceiling(),
            warmed_lanes: self.lanes,
            state_capacity: config
                .lane_ceiling()
                .checked_mul(2)
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 state ceiling overflow".into()))?,
            warmed_states,
            leased_states,
            admission_capacity_bytes: config
                .admission()
                .map(|owner| owner.info().map(|info| info.capacity_bytes))
                .transpose()?,
            pending_banks: self.banks.iter().filter(|bank| bank.leased).count(),
            shutdown: self.shutdown,
        })
    }

    fn require_acquisitions(&self) -> Result<()> {
        if self.creator_pid != std::process::id() || self.shutdown {
            return Err(Error::InvalidArgument(
                "JPEG2000 pool acquisitions are closed or belong to another process".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn begin_shutdown(&mut self) -> Result<()> {
        self.shutdown = true;
        let mut generation = self
            .available
            .0
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 availability mutex poisoned".into()))?;
        *generation = generation.wrapping_add(1);
        self.available.1.notify_all();
        Ok(())
    }

    pub(crate) fn trim(&mut self) -> Result<()> {
        self.retire_idle()
    }

    fn busy(&self) -> bool {
        self.banks.iter().any(|bank| bank.leased)
    }
    fn matches(&self, options: Jpeg2000BatchOptions) -> bool {
        self.options.context == options.context
            && self.options.device_scratch == options.device_scratch
            && self.options.pinned_scratch == options.pinned_scratch
            && self.options.decoder_lanes == options.decoder_lanes
            && self.options.native_capacity_bytes == options.native_capacity_bytes
    }

    fn covers(
        &self,
        options: Jpeg2000BatchOptions,
        dimensions: (usize, usize),
        pixel: usize,
    ) -> bool {
        self.slot_stride
            >= self
                .slot_width
                .saturating_mul(self.slot_height)
                .saturating_mul(pixel)
            && self.slot_width >= dimensions.0
            && self.slot_height >= dimensions.1
            && self.arena.as_ref().is_some_and(|arena| {
                options.arena_capacity_bytes == 0 || arena.bytes <= options.arena_capacity_bytes
            })
    }

    fn retained_facts(&self, memory: BatchMemory) -> Result<RetainedScheduleFacts> {
        Ok(RetainedScheduleFacts {
            width: self.slot_width,
            height: self.slot_height,
            lanes: self.lanes,
            device: self.snapshot()?.0,
            pinned: memory.pinned_current,
            device_allocations: memory.device_allocations,
            pinned_allocations: memory.pinned_allocations,
        })
    }

    fn grow(
        &mut self,
        options: Jpeg2000BatchOptions,
        dimensions: (usize, usize),
        lanes: usize,
        pixel: usize,
    ) -> Result<()> {
        let old_bytes = self.arena.as_ref().unwrap().bytes;
        let (current, _) = self.snapshot()?;
        let (retained_lanes, (width, height, stride, bytes)) = [self.lanes.max(lanes), lanes]
            .into_iter()
            .find_map(|count| {
                accounting::grown_geometry(
                    current,
                    self.capacity(),
                    (self.slot_width, self.slot_height),
                    dimensions,
                    pixel,
                    count,
                    options.arena_capacity_bytes,
                    old_bytes,
                )
                .map(|geometry| (count, geometry))
            })
            .ok_or_else(|| {
                Error::ResourceLimit(
                    "resource limit: JPEG2000 grown arena cannot fit retained resources".into(),
                )
            })?;
        if width != self.slot_width
            || height != self.slot_height
            || retained_lanes != self.lanes
            || stride != self.slot_stride
        {
            let arena = match DeviceAllocation::new(
                bytes,
                options.context,
                self.banks[0].lanes[0].stream()?,
                self.resources.as_ref().map(|r| &r.0),
                None,
            ) {
                Ok(arena) => arena,
                Err(Error::ResourceLimit(_)) => {
                    drop(self.arena.take());
                    DeviceAllocation::new(
                        bytes,
                        options.context,
                        self.banks[0].lanes[0].stream()?,
                        self.resources.as_ref().map(|r| &r.0),
                        None,
                    )?
                }
                Err(error) => return Err(error),
            };
            self.arena = Some(Arc::new(arena));
            self.slot_width = width;
            self.slot_height = height;
            self.slot_stride = stride;
            for bank in &mut self.banks {
                bank.lanes.truncate(retained_lanes);
                if bank.lanes.len() < retained_lanes {
                    bank.used = false;
                }
                while bank.lanes.len() < retained_lanes {
                    bank.lanes
                        .push(Arc::new(self.decoder.as_mut().unwrap().lane()?));
                }
            }
            self.lanes = retained_lanes;
            self.fitting_schedule = None;
        }
        Ok(())
    }
    fn capacity(&self) -> u64 {
        self.options.native_capacity_bytes as u64
    }

    fn snapshot(&self) -> Result<(u64, u64)> {
        let info = self.resources.as_ref().unwrap().0.info()?;
        Ok((info.current_bytes, info.peak_bytes))
    }

    fn retire_idle(&mut self) -> Result<()> {
        if self.busy() {
            return Err(Error::InvalidArgument(
                "JPEG2000 pending banks cannot retire".into(),
            ));
        }
        if let Some(decoder) = &self.decoder {
            decoder.retire()?;
        }
        // State retains worker streams until the allocations' final frees complete.
        for bank in &mut self.banks {
            bank.mapping = None;
            bank.band_map = None;
            bank.lanes.clear();
            bank.used = false;
        }
        self.arena = None;
        self.lanes = 0;
        self.fitting_schedule = None;
        Ok(())
    }

    fn empty(
        options: Jpeg2000BatchOptions,
        resources: Option<(MemoryResource, MemoryResource)>,
    ) -> Self {
        Self {
            creator_pid: std::process::id(),
            banks: std::array::from_fn(|_| Bank {
                lanes: Vec::new(),
                mapping: None,
                band_map: None,
                leased: false,
                used: false,
            }),
            arena: None,
            decoder: None,
            resources,
            slot_stride: 0,
            slot_width: 0,
            slot_height: 0,
            lanes: 0,
            options,
            next_bank: 0,
            fitting_schedule: None,
            available: Arc::new((Mutex::new(0), Condvar::new())),
            config: None,
            shutdown: false,
            _admission: None,
        }
    }

    fn initialize(
        &mut self,
        source: &Jpeg2000Source,
        dimensions: (usize, usize),
        lanes: usize,
        slot_stride: usize,
        requests: usize,
        max_compressed_bytes: usize,
    ) -> Result<()> {
        let options = self.options;
        self.ensure_decoder(source, max_compressed_bytes)?;
        for bank in &mut self.banks {
            while bank.lanes.len() < lanes {
                bank.lanes
                    .push(Arc::new(self.decoder.as_mut().unwrap().lane()?));
            }
        }
        self.arena = Some(Arc::new(DeviceAllocation::new(
            checked_mul(slot_stride, lanes * 2, "two-bank batch arena")?,
            options.context,
            self.banks[0].lanes[0].stream()?,
            self.resources.as_ref().map(|r| &r.0),
            None,
        )?));
        for bank in &mut self.banks {
            bank.mapping = Some(Arc::new(MappingAllocation::new(
                requests,
                4,
                options.context,
                bank.lanes[0].stream()?,
                self.resources.as_ref(),
                None,
            )?));
        }
        self.slot_stride = slot_stride;
        (self.slot_width, self.slot_height) = dimensions;
        self.lanes = lanes;
        Ok(())
    }

    pub(crate) fn scalar_decoder(&self) -> &BatchDecoder {
        self.decoder.as_ref().unwrap()
    }

    pub(crate) fn capture_availability(
        &self,
        owner: &Arc<Mutex<Self>>,
    ) -> Result<BatchAvailability> {
        self.require_acquisitions()?;
        BatchAvailability::capture(self, owner)
    }

    pub(crate) fn ensure_decoder(
        &mut self,
        source: &Jpeg2000Source,
        max_compressed_bytes: usize,
    ) -> Result<()> {
        self.require_acquisitions()?;
        let (snapshot, _) = source.shared_retained_snapshot(max_compressed_bytes)?;
        self.bind_decoder(source, &snapshot)
    }

    fn bind_decoder(&mut self, source: &Jpeg2000Source, snapshot: &Arc<Vec<u8>>) -> Result<()> {
        if let Some(decoder) = &mut self.decoder {
            return decoder.bind(source.info(), snapshot);
        }
        let options = self.options;
        let total_limit = |limit: Jpeg2000ScratchLimit| -> Result<u64> {
            u64::try_from(limit.capacity_bytes().unwrap_or(0))
                .map_err(|_| Error::ResourceLimit("pool scratch limit exceeds uint64".into()))
        };
        self.decoder = Some(BatchDecoder::new(
            source.info(),
            options.context,
            Arc::clone(snapshot),
            total_limit(options.device_scratch)?,
            total_limit(options.pinned_scratch)?,
            accounting::useful_lanes(options.decoder_lanes, usize::MAX)
                .checked_mul(2)
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 state ceiling overflow".into()))?,
            &self.available,
            1024 * 1024,
            None,
            self.resources.as_ref(),
        )?);
        Ok(())
    }
}

impl Drop for Jpeg2000LanePool {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        if crate::cuda::with_context(self.options.context, || self.retire_idle()).is_err() {
            std::process::abort();
        }
    }
}
