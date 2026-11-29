// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::interface::{DeviceGrid as Parameters, DeviceLaunch};
use super::storage::{Charge, Storage};
use super::{DirectGrid, GridCrs, GridSpec, Resources};
use crate::geolocation::{
    CoordinateType, CoordinateView, Coordinates, GeolocationGrid, Registration,
    RegistrationConvention,
};
use crate::memory::Residency;
use crate::{cuda, CudaBipAllocation, Error, MemoryAdmission, Result};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

struct Inputs {
    rows: CudaBipAllocation,
    raw: CudaBipAllocation,
    terrain: Arc<crate::terrain::ray::DeviceRayTerrain>,
    _resources: Arc<Resources>,
    raw_count: usize,
    launch: DeviceLaunch,
    _charge: Charge,
}
struct State {
    completion: cuda::CudaEvent,
    submitted: bool,
    recorded: bool,
    failed: bool,
    drained: bool,
    closed: bool,
    inputs: Option<Inputs>,
}
struct Output {
    allocation: CudaBipAllocation,
    crs: Arc<GridCrs>,
    storage: Arc<Storage>,
    spec: GridSpec,
    source_shape: [usize; 2],
    _charge: Charge,
}
struct RetainedOutput {
    _output: Arc<Output>,
    _charge: Charge,
}
pub(super) struct DeviceOwner {
    state: Mutex<State>,
    identity: cuda::ContextIdentity,
    stream: cuda::StreamBinding,
    output: Arc<Output>,
    _charge: Charge,
}
// Submission and retirement are serialized. Core allocations/events retire in
// their captured context; output metadata contains no sensor/input owner.
unsafe impl Send for DeviceOwner {}
unsafe impl Sync for DeviceOwner {}

fn bytes(count: usize, unit: usize) -> Result<usize> {
    count
        .checked_mul(unit)
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("physical CUDA storage extent".into()))
}
fn payload(lengths: &[usize]) -> Result<usize> {
    lengths.iter().try_fold(0usize, |n, v| {
        crate::io::host_memory::add(n, cuda::buffer::capacity(*v)?)
    })
}
impl DirectGrid {
    pub(super) fn prepare(
        resources: Arc<Resources>,
        spec: GridSpec,
        context: usize,
        stream: usize,
    ) -> Result<Self> {
        let mut request = spec.request()?;
        if !resources._native.has_device() {
            return Err(Error::Unsupported(
                "missing-capability: physical artifact has no CUDA producer".into(),
            ));
        }
        let identity = cuda::ContextIdentity::capture()?;
        if identity.context() != context {
            return Err(Error::InvalidArgument(
                "physical preparation context is not current".into(),
            ));
        }
        let launch = resources._native.prepare_device()?;
        let mut binding = cuda::StreamBinding::new(context, stream)?;
        binding.reserve_bridges()?;
        let storage = resources.storage.clone();
        let _preparing = storage.prepare()?;
        let terrain = resources._terrain.cached_device(identity)?;
        request.external_bytes = storage
            .live()?
            .checked_sub(resources.native_bytes)
            .ok_or_else(|| Error::Internal("physical native reservation missing".into()))?;
        let prepared = resources._native.grid(request)?;
        let view = prepared.view;
        if view.rows.is_null()
            || view.raw.is_null()
            || view.raw_count < 2
            || view.source_shape.contains(&0)
        {
            return Err(Error::Internal(
                "invalid physical prepared state descriptor".into(),
            ));
        }
        let native_overlap = resources
            ._native
            .memory()?
            .retained_bytes
            .checked_sub(resources.native_bytes)
            .ok_or_else(|| Error::Internal("physical native retained facts regressed".into()))?;
        let native_charge = storage.reserve(native_overlap)?;
        let lengths = [bytes(spec.shape[0], 96)?, bytes(view.raw_count, 24)?];
        let input_payload = payload(&lengths)?;
        let input_charge = storage.reserve(crate::io::host_memory::add(
            input_payload,
            MemoryAdmission::required_control_bytes(2)?,
        )?)?;
        let admission = MemoryAdmission::try_new(input_payload, 2)?;
        let upload = |pointer: *const c_void, n| unsafe {
            cuda::buffer::upload(pointer, n, &binding, &admission)
        };
        let rows = upload(view.rows.cast(), lengths[0])?;
        let raw = upload(view.raw.cast(), lengths[1])?;
        let source_shape = view.source_shape;
        let raw_count = view.raw_count;
        drop(prepared);
        drop(native_charge);
        let output_bytes = bytes(spec.shape[0] * spec.shape[1], 25)?;
        let output_payload = payload(&[output_bytes])?;
        let output_charge = storage.reserve(crate::io::host_memory::add(
            output_payload,
            crate::io::host_memory::add(
                MemoryAdmission::required_control_bytes(1)?,
                std::mem::size_of::<Output>() + 2 * std::mem::size_of::<usize>(),
            )?,
        )?)?;
        let output_admission = MemoryAdmission::try_new(output_payload, 1)?;
        let allocation = cuda::buffer::allocate(context, output_bytes, &output_admission)?;
        let output = Arc::new(Output {
            allocation,
            crs: resources._crs.clone(),
            storage: storage.clone(),
            spec,
            source_shape,
            _charge: output_charge,
        });
        let charge = storage
            .reserve(std::mem::size_of::<DeviceOwner>() + 2 * std::mem::size_of::<usize>())?;
        let completion = cuda::CudaEvent::create(context, "prepare physical completion")?;
        let terrain = if let Some(found) = terrain {
            found
        } else {
            let cache_charge = storage.reserve(crate::io::host_memory::add(
                crate::terrain::ray::RayTerrain::device_cache_bytes(),
                std::mem::size_of::<Charge>() + 2 * std::mem::size_of::<usize>(),
            )?)?;
            let charge = storage.reserve(crate::io::host_memory::add(
                resources._terrain.device_bytes()?,
                std::mem::size_of::<Charge>() + 2 * std::mem::size_of::<usize>(),
            )?)?;
            resources._terrain.prepare_device(
                identity,
                &binding,
                Arc::new(charge),
                Arc::new(cache_charge),
            )?
        };
        Ok(Self {
            owner: Arc::new(DeviceOwner {
                state: Mutex::new(State {
                    completion,
                    submitted: false,
                    recorded: false,
                    failed: false,
                    drained: false,
                    closed: false,
                    inputs: Some(Inputs {
                        rows,
                        raw,
                        terrain,
                        _resources: resources,
                        raw_count,
                        launch,
                        _charge: input_charge,
                    }),
                }),
                identity,
                stream: binding,
                output,
                _charge: charge,
            }),
        })
    }
    pub fn enqueue(&self) -> Result<()> {
        let owner = &self.owner;
        owner.identity.validate()?;
        let mut state = owner
            .state
            .lock()
            .map_err(|_| Error::Internal("physical completion poisoned".into()))?;
        if state.closed || state.submitted {
            return Err(Error::InvalidArgument(
                "physical grid must be open and unsubmitted".into(),
            ));
        }
        let inputs = state
            .inputs
            .as_ref()
            .ok_or_else(|| Error::Internal("physical preparation inputs missing".into()))?;
        let parameters = owner.parameters(inputs);
        let launch = inputs.launch;
        let submission = owner.stream.submission()?;
        state.submitted = true;
        let result = cuda::check(
            unsafe { launch(&parameters, owner.stream.raw()) },
            "produce physical direct grid",
        );
        let recorded = state
            .completion
            .record(owner.stream.raw(), "record physical direct completion");
        state.recorded = recorded.is_ok();
        let published = submission.finish_retained();
        let result = result.and(recorded).and(published);
        state.failed = result.is_err();
        result
    }
    pub fn query(&self) -> Result<bool> {
        self.owner.identity.validate()?;
        let mut state = self
            .owner
            .state
            .lock()
            .map_err(|_| Error::Internal("physical completion poisoned".into()))?;
        if !state.submitted || state.failed {
            return Err(Error::InvalidArgument(
                "physical grid has no successful submission".into(),
            ));
        }
        let done = state.completion.query("query physical grid")?;
        if done {
            state.drained = true;
            drop(state.inputs.take());
        }
        Ok(done)
    }
    pub fn wait(&self) -> Result<()> {
        self.owner.identity.validate()?;
        let mut state = self
            .owner
            .state
            .lock()
            .map_err(|_| Error::Internal("physical completion poisoned".into()))?;
        if !state.submitted || state.failed {
            return Err(Error::InvalidArgument(
                "physical grid has no successful submission".into(),
            ));
        }
        state.completion.wait("wait physical grid")?;
        state.drained = true;
        drop(state.inputs.take());
        Ok(())
    }
    pub fn close(&self) -> Result<()> {
        self.owner.drain()
    }
    pub fn shape(&self) -> [usize; 2] {
        self.owner.output.spec.shape
    }
    pub fn source_shape(&self) -> [usize; 2] {
        self.owner.output.source_shape
    }
    pub fn crs(&self) -> &crate::Crs {
        &self.owner.output.crs._value
    }
    pub(crate) fn retain_output(&self, controls: usize) -> Result<Arc<dyn Send + Sync>> {
        let output = &self.owner.output;
        let _preparing = output.storage.prepare()?;
        let charge = output.storage.reserve(crate::io::host_memory::add(
            controls,
            std::mem::size_of::<RetainedOutput>() + 2 * std::mem::size_of::<usize>(),
        )?)?;
        Ok(Arc::new(RetainedOutput {
            _output: output.clone(),
            _charge: charge,
        }))
    }
    pub fn registration(&self) -> Result<Registration> {
        let spec = self.owner.output.spec;
        Registration::new(
            spec.offsets,
            spec.steps,
            RegistrationConvention::PixelCenter,
        )
    }
    pub fn producer_event(&self) -> Result<usize> {
        let state = self
            .owner
            .state
            .lock()
            .map_err(|_| Error::Internal("physical completion poisoned".into()))?;
        if !state.submitted || state.closed || state.failed {
            return Err(Error::InvalidArgument(
                "physical grid producer is not live".into(),
            ));
        }
        Ok(state.completion.raw() as usize)
    }
    pub fn stream(&self) -> usize {
        self.owner.stream.selected()
    }
    pub fn fields(&self) -> Result<[*const f64; 3]> {
        self.producer_event()?;
        let p = self.owner.output.allocation.as_ptr().cast::<f64>();
        let n = self.shape()[0] * self.shape()[1];
        Ok([p, unsafe { p.add(n) }, unsafe { p.add(2 * n) }])
    }
    pub fn status(&self) -> Result<*const u8> {
        self.producer_event()?;
        Ok(unsafe {
            self.owner
                .output
                .allocation
                .as_ptr()
                .add(self.shape()[0] * self.shape()[1] * 24)
        })
    }
    pub fn geolocation(&self) -> Result<GeolocationGrid<'_>> {
        let [x, y, _] = self.fields()?;
        let [height, width] = self.shape();
        let view = |p: *const f64| unsafe {
            CoordinateView::from_raw(
                p.cast(),
                width * height * 8,
                width,
                height,
                width * 8,
                8,
                CoordinateType::F64,
                Residency::CudaDevice,
            )
        };
        GeolocationGrid::new(
            Coordinates::Dense {
                x: view(x)?,
                y: view(y)?,
            },
            self.source_shape()[1],
            self.source_shape()[0],
            self.crs(),
            self.registration()?,
            Some(-32768.),
        )
    }
}
impl DeviceOwner {
    fn parameters(&self, inputs: &Inputs) -> Parameters {
        let output = &self.output;
        let n = output.spec.shape[0] * output.spec.shape[1];
        Parameters {
            rows: inputs.rows.as_ptr().cast(),
            raw: inputs.raw.as_ptr().cast(),
            heights: inputs.terrain.fields[0].as_ptr().cast(),
            tree: inputs.terrain.fields[1].as_ptr().cast(),
            metadata: inputs.terrain.fields[2].as_ptr().cast(),
            output: output.allocation.as_ptr() as *mut f64,
            status: unsafe { output.allocation.as_ptr().add(n * 24) } as *mut u8,
            width: output.spec.shape[1],
            height: output.spec.shape[0],
            raw_count: inputs.raw_count,
            pixel_offset: output.spec.offsets[0],
            pixel_step: output.spec.steps[0],
            tiles: inputs.terrain.tiles,
        }
    }
    fn drain(&self) -> Result<()> {
        if self.identity.key().0 != std::process::id() {
            return Err(Error::InvalidArgument(
                "physical device owner belongs to another process".into(),
            ));
        }
        let guard = cuda::activate_context(self.identity.context())?;
        let result = (|| {
            self.identity.validate()?;
            let mut state = self
                .state
                .lock()
                .map_err(|_| Error::Internal("physical completion poisoned".into()))?;
            if state.submitted && !state.drained {
                if state.recorded {
                    state.completion.wait("drain physical grid")?;
                } else {
                    cuda::check(
                        unsafe { cuda::synchronize(self.stream.raw() as *mut c_void) },
                        "drain partially submitted physical grid",
                    )?;
                }
                state.drained = true;
            }
            drop(state.inputs.take());
            state.closed = true;
            Ok(())
        })();
        let restored = guard.restore();
        result.and(restored)
    }
}
impl Drop for DeviceOwner {
    fn drop(&mut self) {
        if self.drain().is_err() {
            std::process::abort();
        }
    }
}
