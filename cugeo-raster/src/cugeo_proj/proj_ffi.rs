// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct SelectedCoordinates {
    _owner_lease: Option<crate::MemoryAdmissionLease>,
    resolution: *mut c_void,
    projection: *mut c_void,
    host: *mut c_void,
    resolution_lease: Option<crate::MemoryAdmissionLease>,
    query_lease: Option<crate::MemoryAdmissionLease>,
    retained_working: std::sync::atomic::AtomicUsize,
    projection_lease: Option<crate::MemoryAdmissionLease>,
    host_lease: Option<crate::MemoryAdmissionLease>,
}

// SAFETY: native resolution/plan configuration is immutable and host executors
// synchronize their workers. Drop releases handles after the last Arc borrow.
unsafe impl Send for SelectedCoordinates {}
unsafe impl Sync for SelectedCoordinates {}

impl SelectedCoordinates {
    fn new(source: &str, target: &str) -> Result<Arc<Self>> {
        let owner_lease = crate::tiff::writer_session::writer_workspace(
            std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>(),
        )?;
        let source_crs = crate::crs::NativeCrs::new(source)?;
        let target_crs = crate::crs::NativeCrs::new(target)?;
        source_crs.require_horizontal()?;
        target_crs.require_horizontal()?;
        let mut owner = Self {
            _owner_lease: owner_lease,
            resolution: ptr::null_mut(),
            projection: ptr::null_mut(),
            host: ptr::null_mut(),
            resolution_lease: None,
            query_lease: None,
            retained_working: std::sync::atomic::AtomicUsize::new(0),
            projection_lease: None,
            host_lease: None,
        };
        if source_crs.equivalent(&target_crs, true)? {
            (owner.projection, owner.projection_lease) =
                crate::crs::coordinate_plan(source, target)?;
            return Ok(Arc::new(owner));
        }
        let mut request = crate::tiff::writer_session::writer_vec(0)?;
        request.extend_from_slice(b"{\"source\":")?;
        crate::tiff::writer_session::writer_json_into(&mut request, &source)?;
        request.extend_from_slice(b",\"target\":")?;
        crate::tiff::writer_session::writer_json_into(&mut request, &target)?;
        request.extend_from_slice(b"}\0")?;
        let mut error = proj_abi::error_record();
        owner.resolution_lease = crate::crs::prepare(
            "select raster coordinate operation",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_resolution_create(
                            request.as_ptr().cast(),
                            capacity,
                            0,
                            facts,
                            &mut owner.resolution,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?
        .1;
        let mut executor = 0;
        owner.query_lease = crate::crs::prepare(
            "query selected raster coordinate executor",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_resolution_executor(
                            owner.resolution,
                            0,
                            capacity,
                            0,
                            facts,
                            &mut executor,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?
        .1;
        match executor {
            1 => {
                owner.projection_lease = crate::crs::prepare(
                    "prepare selected raster projection plan",
                    |capacity, facts, operation| {
                        proj_abi::check(
                            unsafe {
                                proj_abi::cugeo_proj_plan_create_resolution(
                                    owner.resolution,
                                    capacity,
                                    0,
                                    facts,
                                    &mut owner.projection,
                                    &mut error,
                                )
                            },
                            &error,
                            operation,
                        )
                    },
                )?
                .1;
            }
            2 => {
                for family in [source_crs.family()?, target_crs.family()?] {
                    if !matches!(
                        family,
                        proj_abi::FAMILY_WGS84_GEOGRAPHIC
                            | proj_abi::FAMILY_WGS84_UTM
                            | proj_abi::FAMILY_WEB_MERCATOR
                    ) {
                        return Err(Error::Unsupported("missing capability: ordinary coordinate route is outside admitted horizontal families".into()));
                    }
                }
                owner.host_lease = crate::crs::prepare(
                    "prepare selected raster coordinate route",
                    |capacity, facts, operation| {
                        proj_abi::check(
                            unsafe {
                                proj_abi::cugeo_proj_host_transform_create(
                                    owner.resolution,
                                    0,
                                    capacity,
                                    0,
                                    facts,
                                    &mut owner.host,
                                    &mut error,
                                )
                            },
                            &error,
                            operation,
                        )
                    },
                )?
                .1;
            }
            _ => {
                return Err(Error::Internal(
                    "unknown selected coordinate executor".into(),
                ))
            }
        }
        if owner.is_identity() {
            return Err(Error::Internal(
                "selected coordinate executor returned no handle".into(),
            ));
        }
        Ok(Arc::new(owner))
    }

    fn is_identity(&self) -> bool {
        self.projection.is_null() && self.host.is_null()
    }

    fn retained_working_bytes(&self) -> usize {
        self.retained_working
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn transform(
        &self,
        io: &TransformIo,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
    ) -> Result<()> {
        let operation = "execute selected raster coordinates";
        let transport = crate::error::cugeo_proj_error_bytes(512, operation.len())
            .ok_or_else(|| Error::ResourceLimit("coordinate diagnostic extent overflows".into()))?;
        let capacity = budget
            .checked_sub(transport)
            .filter(|n| *n != 0)
            .ok_or_else(|| {
                Error::ResourceLimit("coordinate host workspace capacity exhausted".into())
            })?;
        let mut facts = crate::crs::preparation_info();
        let mut error = proj_abi::error_record();
        let code = if self.host.is_null() {
            unsafe {
                cugeo_proj_transform_host(self.projection, io, capacity, 0, &mut facts, &mut error)
            }
        } else {
            unsafe {
                proj_abi::cugeo_proj_host_transform_3d(
                    self.host,
                    &proj_abi::TransformIo3d::from_xy(io),
                    capacity,
                    0,
                    &mut facts,
                    &mut error,
                )
            }
        };
        memory.record(facts.peak_bytes.min(capacity) + transport, 0, 0)?;
        proj_abi::check(code, &error, operation)?;
        if facts.admitted != 1 {
            return Err(Error::Internal(
                "coordinate host execution returned no admission facts".into(),
            ));
        }
        self.retained_working
            .fetch_update(
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
                |current| current.checked_add(facts.retained_bytes),
            )
            .map_err(|_| {
                Error::ResourceLimit("coordinate retained working storage overflows".into())
            })?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn prepare_cuda_resource(
        &self,
        context: usize,
        maximum_rows: usize,
        resource: Option<(&crate::MemoryResource, usize)>,
    ) -> Result<Option<coordinates::CoordinateStage>> {
        if self.is_identity() {
            Ok(None)
        } else {
            match resource {
                Some((resource, stream)) => coordinates::CoordinateStage::selected_resource(
                    self.projection,
                    self.resolution,
                    context,
                    maximum_rows,
                    resource,
                    stream,
                ),
                None => coordinates::CoordinateStage::selected(
                    self.projection,
                    self.resolution,
                    context,
                    maximum_rows,
                ),
            }
            .map(Some)
        }
    }
}

impl Drop for SelectedCoordinates {
    fn drop(&mut self) {
        unsafe {
            proj_abi::cugeo_proj_host_transform_release(self.host);
            cugeo_proj_plan_release(self.projection);
            proj_abi::cugeo_proj_resolution_release(self.resolution);
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
static FAIL_AFTER_REPROJECT_GRID: AtomicBool = AtomicBool::new(false);
#[cfg(all(test, feature = "cuda"))]
static FAIL_AFTER_REPROJECT_COORDINATES: AtomicBool = AtomicBool::new(false);
