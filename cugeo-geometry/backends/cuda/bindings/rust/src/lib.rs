// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]

//! Stable Rust client of the installed C ABI, independent of the logical
//! compiler and oxide. Loading trusted native code is explicit and unsafe;
//! subsequent operations use checked host slices and owned, thread-local handles.
//! A reported capability or build fingerprint is descriptive, never approval.
mod consumers;
mod filegdb;
pub use consumers::{Consumer, CursorState, PairCursor, PairRows, PreparedQuery};
mod interop;
mod memory;
mod pairing;
mod prepared;
mod proximity;
mod reduction;
mod wkb_host;
pub use pairing::Pairing;
pub use proximity::{LogicalPairing, Radius, ScalarRadius};
pub use reduction::{PointRegionReduction, PointRegionReductions};
pub use wkb_host::{
    HostWkbColumn, HostWkbDecoded, HostWkbFailure, HostWkbOffsets, WkbDecodeOptions,
    WkbDecodeOutputs,
};
pub mod raw;
pub use interop::{
    CudaIdentity, DeviceLease, Job, JobState, OperandOrder, PointRegionOperation, RowDeviceLease,
};

use libloading::Library;
pub use raw::{GeometryIdentity, MemoryInfo, Stats};
use std::{ffi::CStr, fmt, marker::PhantomData, path::Path, ptr::NonNull, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Provider {
    Default = 0,
    CudaCpp = 1,
    CudaOxide = 2,
}

#[derive(Clone, Debug)]
pub struct Error {
    pub status: i32,
    pub message: String,
    pub stats: Option<Box<Stats>>,
}
impl Error {
    fn new(status: i32, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            stats: None,
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.status, self.message)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn load_error(error: libloading::Error) -> Error {
    Error::new(5, error.to_string())
}
fn checked(status: i32, diagnostic: &raw::Diagnostic) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let bytes: Vec<u8> = diagnostic
        .message
        .iter()
        .take_while(|&&v| v != 0)
        .map(|&v| v.to_ne_bytes()[0])
        .collect();
    Err(Error::new(status, String::from_utf8_lossy(&bytes)))
}
fn zeros<T: Default + Clone>(length: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|e| Error::new(2, e.to_string()))?;
    values.resize(length, T::default());
    Ok(values)
}
fn bytes<T>(slice: &[T]) -> Result<u64> {
    let count = slice
        .len()
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| Error::new(2, "slice byte overflow"))?;
    u64::try_from(count).map_err(|_| Error::new(2, "slice extent exceeds ABI width"))
}

#[derive(Clone, Debug)]
pub struct BuildInfo {
    pub provider: u32,
    pub profile: u32,
    pub qualification: u32,
    pub implementation: String,
    pub contract_json: String,
}

/// Immutable provider-validated metadata for an owned geometry resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryInfo {
    pub provider: u32,
    pub profile: u32,
    pub kind: u32,
    pub family_mask: u32,
    pub axes_mask: u32,
    /// The families of the rows that are not NULL; for a geometry of no rows
    /// that a gather selected, those of its sources (`cugeo_geometry_cuda_geometry_info`).
    pub present_family_mask: u32,
    /// The dimensions of the rows that `present_family_mask` covers.
    pub present_axes_mask: u32,
    pub allocation_evidence: u32,
    pub storage_facts: u32,
    pub rows: u64,
    pub parts: u64,
    pub rings: u64,
    pub vertices: u64,
    pub empty_parts: u64,
    pub identity: GeometryIdentity,
    pub owned_device_bytes: u64,
    pub wkb_payload_bytes: u64,
}

impl GeometryInfo {
    /// The identity's uniform SRID, or zero without a uniform-label guarantee.
    pub const fn srid(self) -> i32 {
        self.identity.srid
    }
}

struct Api {
    proximity: proximity::ProximityApi,
    consumers: consumers::ConsumerApi,
    cursor: consumers::CursorApi,
    prepared_submit: raw::PreparedSubmit,
    row_borrow: raw::BorrowRowResult,
    prepared: prepared::PreparedApi,
    reduction: reduction::ReductionApi,
    jobs: interop::JobsApi,
    cuda: interop::CudaApi,
    memory_info: raw::GetMemoryInfo,
    point_region: raw::PointRegion,
    pairing: raw::EvaluatePairing,
    context_create: raw::ContextCreate,
    context_release: raw::Release,
    upload: raw::Upload,
    construct_device: raw::ConstructGeometryDevice,
    gather_device: raw::GatherGeometryDevice,
    geometry_info: raw::GetGeometryInfo,
    import_arrow: raw::ImportArrowDevice,
    decode_wkb_host: raw::DecodeWkbHost,
    decode_filegdb_device: raw::DecodeFilegdbDevice,
    geometry_release: raw::Release,
    prepare: raw::Prepare,
    index_release: raw::Release,
    pairs: raw::Pairs,
    result_release: raw::Release,
    info: raw::GetInfo,
    copy_booleans: raw::CopyBooleans,
    copy_counts: raw::CopyCounts,
    build: BuildInfo,
    capabilities: Vec<raw::Capability>,
    _library: Library,
}
/// Open a native image without unmapping its CUDA kernel registrations on drop.
/// On Linux, reopening the same path reuses the resident image even if the file
/// was replaced. Transient paths such as `/proc/self/fd/N` must remain unique
/// for the process lifetime; see the SDK README's image-residency contract.
///
/// # Safety
/// As [`libloading::Library::new`]: image initializers execute trusted native code.
///
/// # Errors
/// Propagates the platform loader error.
pub unsafe fn open_resident_image(path: &Path) -> std::result::Result<Library, libloading::Error> {
    #[cfg(target_os = "linux")]
    {
        use libloading::os::unix::{Library as Unix, RTLD_LOCAL, RTLD_NOW};
        const RTLD_NODELETE: std::os::raw::c_int = 0x1000;
        // SAFETY: forwarded caller contract.
        unsafe { Unix::open(Some(path), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE) }.map(Library::from)
    }
    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: forwarded caller contract.
        unsafe { Library::new(path) }
    }
}
#[derive(Clone)]
pub struct Client {
    api: Rc<Api>,
}
impl Client {
    /// Load and inspect an installed provider. No CUDA context is constructed.
    ///
    /// All binding symbols are resolved before return.
    ///
    /// # Safety
    /// The path must contain trusted code implementing the complete C ABI,
    /// including immutable NUL-terminated metadata and documented ownership.
    /// Contract identity and capability records do not establish code trust or
    /// numerical qualification. The loaded code may execute during loading.
    ///
    /// # Errors
    /// Returns status 5 for loader/symbol or contract-identity failures; rejects
    /// invalid provider, build or capability metadata with the corresponding status.
    pub unsafe fn load(path: impl AsRef<Path>, provider: Provider) -> Result<Self> {
        // SAFETY: caller guarantees trusted code and the public ABI signatures.
        unsafe {
            let library = open_resident_image(path.as_ref()).map_err(load_error)?;
            let contract: raw::ContractDigestFn = *library
                .get(b"cugeo_geometry_cuda_contract_digest\0")
                .map_err(load_error)?;
            let actual = contract();
            if actual.is_null()
                || CStr::from_ptr(actual).to_bytes_with_nul() != raw::CONTRACT_DIGEST
            {
                return Err(Error::new(
                    raw::UNSUPPORTED,
                    "native public-header contract differs",
                ));
            }
            let build_fn: raw::BuildInfoFn = *library
                .get(b"cugeo_geometry_cuda_build_info\0")
                .map_err(load_error)?;
            let cap_fn: raw::CapabilitiesFn = *library
                .get(b"cugeo_geometry_cuda_capabilities\0")
                .map_err(load_error)?;
            let mut info = raw::BuildInfo::default();
            let mut diagnostic = raw::Diagnostic::default();
            checked(
                build_fn(provider as u32, &mut info, &mut diagnostic),
                &diagnostic,
            )?;
            if !matches!(info.provider, 1 | 2)
                || (provider != Provider::Default && info.provider != provider as u32)
            {
                return Err(Error::new(
                    8,
                    "native build did not resolve the requested provider",
                ));
            }
            if info.implementation.is_null() || info.build_contract_json.is_null() {
                return Err(Error::new(5, "native build metadata is null"));
            }
            let contract = CStr::from_ptr(info.build_contract_json).to_bytes();
            if contract.len() > 4 * 1024 * 1024 {
                return Err(Error::new(5, "native build metadata exceeds 4 MiB"));
            }
            let build = BuildInfo {
                provider: info.provider,
                profile: info.profile,
                qualification: info.qualification,
                implementation: CStr::from_ptr(info.implementation)
                    .to_string_lossy()
                    .into_owned(),
                contract_json: std::str::from_utf8(contract)
                    .map_err(|e| Error::new(5, e.to_string()))?
                    .to_owned(),
            };
            let mut count = 0;
            checked(
                cap_fn(
                    build.provider,
                    std::ptr::null_mut(),
                    0,
                    &mut count,
                    &mut diagnostic,
                ),
                &diagnostic,
            )?;
            if count > 1024 {
                return Err(Error::new(5, "native capability table exceeds limit"));
            }
            let mut capabilities = zeros::<raw::Capability>(count as usize)?;
            checked(
                cap_fn(
                    build.provider,
                    capabilities.as_mut_ptr(),
                    count,
                    &mut count,
                    &mut diagnostic,
                ),
                &diagnostic,
            )?;
            if count as usize > capabilities.len() {
                return Err(Error::new(5, "native capability count grew"));
            }
            capabilities.truncate(count as usize);
            if capabilities
                .iter()
                .any(|c| c.provider != build.provider || c.profile != build.profile)
            {
                return Err(Error::new(
                    5,
                    "capability provider/profile differs from selected build",
                ));
            }
            Ok(Self {
                api: Rc::new(Api {
                    proximity: proximity::ProximityApi::load(&library)?,
                    consumers: consumers::ConsumerApi::load(&library)?,
                    cursor: consumers::CursorApi::load(&library)?,
                    prepared_submit: *library
                        .get::<raw::PreparedSubmit>(
                            b"cugeo_geometry_cuda_execute_prepared_submit\0",
                        )
                        .map_err(load_error)?,
                    row_borrow: *library
                        .get::<raw::BorrowRowResult>(
                            b"cugeo_geometry_cuda_result_borrow_rows_device\0",
                        )
                        .map_err(load_error)?,
                    pairing: *library
                        .get::<raw::EvaluatePairing>(b"cugeo_geometry_cuda_evaluate_pairing\0")
                        .map_err(load_error)?,
                    prepared: prepared::PreparedApi::load(&library)?,
                    reduction: reduction::ReductionApi::load(&library)?,
                    jobs: interop::JobsApi::load(&library)?,
                    cuda: interop::CudaApi::load(&library)?,
                    memory_info: *library
                        .get::<raw::GetMemoryInfo>(b"cugeo_geometry_cuda_context_get_memory_info\0")
                        .map_err(load_error)?,
                    point_region: *library
                        .get::<raw::PointRegion>(b"cugeo_geometry_cuda_evaluate_point_region\0")
                        .map_err(load_error)?,
                    gather_device: *library
                        .get(b"cugeo_geometry_cuda_geometry_gather_device\0")
                        .map_err(load_error)?,
                    construct_device: *library
                        .get(b"cugeo_geometry_cuda_geometry_construct_device\0")
                        .map_err(load_error)?,
                    context_create: *library
                        .get(b"cugeo_geometry_cuda_context_create\0")
                        .map_err(load_error)?,
                    context_release: *library
                        .get(b"cugeo_geometry_cuda_context_release\0")
                        .map_err(load_error)?,
                    upload: *library
                        .get(b"cugeo_geometry_cuda_geometry_upload\0")
                        .map_err(load_error)?,
                    geometry_info: *library
                        .get::<raw::GetGeometryInfo>(b"cugeo_geometry_cuda_geometry_get_info\0")
                        .map_err(load_error)?,
                    import_arrow: *library
                        .get::<raw::ImportArrowDevice>(
                            b"cugeo_geometry_cuda_geometry_import_arrow_device\0",
                        )
                        .map_err(load_error)?,
                    decode_wkb_host: *library
                        .get::<raw::DecodeWkbHost>(
                            b"cugeo_geometry_cuda_geometry_decode_wkb_host\0",
                        )
                        .map_err(load_error)?,
                    decode_filegdb_device: *library
                        .get::<raw::DecodeFilegdbDevice>(
                            b"cugeo_geometry_cuda_geometry_decode_filegdb_device\0",
                        )
                        .map_err(load_error)?,
                    geometry_release: *library
                        .get(b"cugeo_geometry_cuda_geometry_release\0")
                        .map_err(load_error)?,
                    prepare: *library
                        .get(b"cugeo_geometry_cuda_index_prepare\0")
                        .map_err(load_error)?,
                    index_release: *library
                        .get(b"cugeo_geometry_cuda_index_release\0")
                        .map_err(load_error)?,
                    pairs: *library
                        .get(b"cugeo_geometry_cuda_evaluate_pairs\0")
                        .map_err(load_error)?,
                    result_release: *library
                        .get(b"cugeo_geometry_cuda_result_release\0")
                        .map_err(load_error)?,
                    info: *library
                        .get(b"cugeo_geometry_cuda_result_get_info\0")
                        .map_err(load_error)?,
                    copy_booleans: *library
                        .get(b"cugeo_geometry_cuda_result_copy_booleans_host\0")
                        .map_err(load_error)?,
                    copy_counts: *library
                        .get(b"cugeo_geometry_cuda_result_copy_counts_host\0")
                        .map_err(load_error)?,
                    build,
                    capabilities,
                    _library: library,
                }),
            })
        }
    }
    pub fn build_info(&self) -> &BuildInfo {
        &self.api.build
    }
    pub fn capabilities(&self) -> &[raw::Capability] {
        &self.api.capabilities
    }
    /// # Errors
    /// Propagates native descriptor, device, allocation and budget failures;
    /// returns `DEVICE_ERROR` if success supplies a null context handle.
    pub fn context(&self, options: ContextOptions) -> Result<Context> {
        let raw_options = raw::ContextOptions {
            provider: self.api.build.provider,
            profile: self.api.build.profile,
            device_ordinal: options.device_ordinal,
            owned_device_bytes: options.owned_device_bytes,
            host_output_bytes: options.host_output_bytes,
            output_rows: options.output_rows,
            point_tile: options.point_tile,
            work_per_launch: options.work_per_launch,
            ..Default::default()
        };
        let mut diagnostic = raw::Diagnostic::default();
        let mut handle = std::ptr::null_mut();
        // SAFETY: sized, initialized descriptors and exclusive output storage.
        checked(
            unsafe {
                (self.api.context_create)(
                    raw::CONTRACT_DIGEST.as_ptr().cast(),
                    &raw_options,
                    &mut handle,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        Ok(Context {
            inner: Rc::new(ContextInner {
                handle: nonnull(handle)?,
                client: self.clone(),
            }),
        })
    }
}

/// Per-context budgets. The defaults set no device-memory budget: work is
/// refused only when a real allocation fails.
#[derive(Clone, Copy, Debug)]
pub struct ContextOptions {
    pub device_ordinal: i32,
    /// Bounds the device memory this context itself owns (geometry, indices,
    /// outputs and scratch). `u64::MAX` means unbounded.
    pub owned_device_bytes: u64,
    pub host_output_bytes: u64,
    pub output_rows: u64,
    pub point_tile: u64,
    pub work_per_launch: u64,
}
impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            owned_device_bytes: u64::MAX,
            host_output_bytes: 64 << 20,
            output_rows: 1_000_000,
            point_tile: 32768,
            work_per_launch: 16384,
        }
    }
}
fn nonnull(handle: raw::Handle) -> Result<NonNull<std::ffi::c_void>> {
    NonNull::new(handle).ok_or_else(|| Error::new(3, "native success returned a null handle"))
}
struct ContextInner {
    handle: NonNull<std::ffi::c_void>,
    client: Client,
}
impl Drop for ContextInner {
    fn drop(&mut self) {
        unsafe { (self.client.api.context_release)(self.handle.as_ptr()) }
    }
}
#[derive(Clone)]
pub struct Context {
    inner: Rc<ContextInner>,
}

/// Host spans are borrowed only through blocking upload. Topological assurance
/// remains an explicit caller assertion, distinct from memory/layout validation.
pub enum HostGeometry<'a> {
    Points {
        coordinates: &'a [f64],
        states: &'a [u8],
        dimensions: &'a [u8],
        identity: GeometryIdentity,
    },
    Regions {
        coordinates: &'a [f64],
        states: &'a [u8],
        dimensions: &'a [u8],
        families: &'a [u8],
        row_parts: &'a [u64],
        part_rings: &'a [u64],
        ring_coordinates: &'a [u64],
        identity: GeometryIdentity,
    },
}
impl HostGeometry<'_> {
    fn descriptor(&self) -> Result<raw::GeometryDesc> {
        let (coordinates, states, dimensions, identity) = match self {
            Self::Points {
                coordinates,
                states,
                dimensions,
                identity,
            } => (*coordinates, *states, *dimensions, *identity),
            Self::Regions {
                coordinates,
                states,
                dimensions,
                identity,
                ..
            } => (*coordinates, *states, *dimensions, *identity),
        };
        if states.len() != dimensions.len() || coordinates.len() % 4 != 0 {
            return Err(Error::new(
                1,
                "geometry coordinate/state/dimension extents differ",
            ));
        }
        let mut d = raw::GeometryDesc {
            rows: states.len() as u64,
            vertices: (coordinates.len() / 4) as u64,
            coordinate_stride_bytes: 32,
            coordinates_bytes: bytes(coordinates)?,
            states_bytes: bytes(states)?,
            dimensions_bytes: bytes(dimensions)?,
            coordinates: coordinates.as_ptr(),
            states: states.as_ptr(),
            dimensions: dimensions.as_ptr(),
            identity,
            ..Default::default()
        };
        match self {
            Self::Points { .. } => {
                d.kind = 1;
                if d.rows != d.vertices {
                    return Err(Error::new(1, "point row and coordinate extents differ"));
                }
            }
            Self::Regions {
                families,
                row_parts,
                part_rings,
                ring_coordinates,
                ..
            } => {
                if families.len() != states.len()
                    || row_parts.len().checked_sub(1) != Some(states.len())
                    || part_rings.is_empty()
                    || ring_coordinates.is_empty()
                {
                    return Err(Error::new(1, "region offset/family extents differ"));
                }
                d.kind = 2;
                d.parts = (part_rings.len() - 1) as u64;
                d.rings = (ring_coordinates.len() - 1) as u64;
                d.families = families.as_ptr();
                d.row_parts = row_parts.as_ptr();
                d.part_rings = part_rings.as_ptr();
                d.ring_coordinates = ring_coordinates.as_ptr();
                d.families_bytes = bytes(families)?;
                d.row_parts_bytes = bytes(row_parts)?;
                d.part_rings_bytes = bytes(part_rings)?;
                d.ring_coordinates_bytes = bytes(ring_coordinates)?;
            }
        }
        Ok(d)
    }
}

pub struct Geometry {
    identity: raw::GeometryIdentity,
    handle: NonNull<std::ffi::c_void>,
    context: Context,
    rows: u64,
    kind: u32,
}

/// A non-owning geometry handle tied to a live [`Geometry`] borrow.
///
/// This is intended for ABI embedding adapters. Calling native functions with
/// the pointer remains unsafe and must obey the CugeoGeometryCuda ownership contract.
/// The reference does not retain or release the native geometry.
pub struct GeometryRef<'a> {
    handle: NonNull<std::ffi::c_void>,
    _geometry: PhantomData<&'a Geometry>,
}

impl GeometryRef<'_> {
    /// Return the borrowed opaque C handle.
    pub const fn as_ptr(&self) -> raw::Handle {
        self.handle.as_ptr()
    }
}

impl Geometry {
    /// # Errors
    /// Propagates native query failures; returns an error for inconsistent
    /// geometry identity, layout, family, axes or allocation evidence.
    pub fn info(&self) -> Result<GeometryInfo> {
        let geometry_info = self.context.inner.client.api.geometry_info;
        let mut info = raw::GeometryInfo::default();
        let mut diagnostic = raw::Diagnostic::default();
        // SAFETY: `self` owns the geometry reference, and its retained context
        // owns the matching context reference and loaded function pointer for
        // the entire blocking call.
        checked(
            unsafe {
                geometry_info(
                    self.context.inner.handle.as_ptr(),
                    self.handle.as_ptr(),
                    &mut info,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        self.validate_info(&info)?;
        Ok(GeometryInfo {
            provider: info.provider,
            profile: info.profile,
            kind: info.kind,
            family_mask: info.family_mask,
            axes_mask: info.axes_mask,
            present_family_mask: info.present_family_mask,
            present_axes_mask: info.present_axes_mask,
            allocation_evidence: info.allocation_evidence,
            storage_facts: info.storage_facts,
            rows: info.rows,
            parts: info.parts,
            rings: info.rings,
            vertices: info.vertices,
            empty_parts: info.empty_parts,
            identity: info.identity,
            owned_device_bytes: info.owned_device_bytes,
            wkb_payload_bytes: info.wkb_payload_bytes,
        })
    }

    /// Borrow the opaque native handle for an embedding call.
    ///
    /// ```compile_fail
    /// use cugeo_geometry_cuda::{Geometry, GeometryRef};
    /// fn escape(geometry: &Geometry) -> GeometryRef<'static> {
    ///     geometry.as_raw()
    /// }
    /// ```
    pub fn as_raw(&self) -> GeometryRef<'_> {
        GeometryRef {
            handle: self.handle,
            _geometry: PhantomData,
        }
    }

    fn validate_info(&self, info: &raw::GeometryInfo) -> Result<()> {
        let malformed = || {
            Error::new(
                3,
                "native geometry metadata differs from the owned resource",
            )
        };
        if info.struct_size != std::mem::size_of::<raw::GeometryInfo>() as u32
            || info.provider != self.context.inner.client.api.build.provider
            || info.profile != raw::PROFILE_POSTGIS
            || info.profile != self.context.inner.client.api.build.profile
            || info.kind != self.kind
            || info.rows != self.rows
            || info.storage_facts & !raw::GEOMETRY_COLLECTION_ROOTS_EMPTY != 0
            || info.reserved.iter().any(|word| *word != 0)
        {
            return Err(malformed());
        }

        let known_axes =
            raw::AXES_MASK_XY | raw::AXES_MASK_XYZ | raw::AXES_MASK_XYM | raw::AXES_MASK_XYZM;
        if info.axes_mask & !known_axes != 0 || (info.rows != 0 && info.axes_mask == 0) {
            return Err(malformed());
        }
        if info.present_axes_mask & !known_axes != 0
            || (info.present_family_mask == 0) != (info.present_axes_mask == 0)
        {
            return Err(malformed());
        }
        if info.kind == raw::WKB {
            if info.family_mask & !127 != 0
                || info.present_family_mask & !127 != 0
                || info.empty_parts > info.parts
                || info.parts > info.wkb_payload_bytes
                || info.rings > info.wkb_payload_bytes
                || info.vertices > info.wkb_payload_bytes
                || info.wkb_payload_bytes > i64::MAX as u64
            {
                return Err(malformed());
            }
        } else if info.kind == raw::POINT {
            if info.present_family_mask & !raw::FAMILY_POINT != 0 {
                return Err(malformed());
            }
            if info.parts != 0
                || info.rings != 0
                || info.empty_parts != 0
                || info.vertices != info.rows
                || !(info.family_mask == raw::FAMILY_POINT
                    || (info.rows == 0 && info.family_mask == 0))
            {
                return Err(malformed());
            }
        } else if info.kind != raw::REGION
            || info.empty_parts > info.parts
            || info.parts - info.empty_parts > info.rings
            || info.rings > info.vertices
            || info.family_mask
                & !(raw::FAMILY_LINESTRING
                    | raw::FAMILY_POLYGON
                    | raw::FAMILY_MULTIPOINT
                    | raw::FAMILY_MULTILINESTRING
                    | raw::FAMILY_MULTIPOLYGON)
                != 0
            || info.present_family_mask
                & !(raw::FAMILY_POINT
                    | raw::FAMILY_LINESTRING
                    | raw::FAMILY_POLYGON
                    | raw::FAMILY_MULTIPOINT
                    | raw::FAMILY_MULTILINESTRING
                    | raw::FAMILY_MULTIPOLYGON)
                != 0
            || (info.rows != 0 && info.family_mask == 0)
        {
            return Err(malformed());
        }
        if info.kind != raw::WKB && info.wkb_payload_bytes != 0 {
            return Err(malformed());
        }

        if (info.identity.hi == 0 && info.identity.lo == 0)
            || info.identity.srid_mode > raw::SRID_PER_VALUE
            || (info.identity.srid_mode == raw::SRID_PER_VALUE && info.identity.srid != 0)
            || info.identity.assurance > raw::ASSURANCE_INVALID
            || (info.identity.assurance == raw::ASSURANCE_VALID
                && (info.identity.hi != info.identity.assurance_hi
                    || info.identity.lo != info.identity.assurance_lo))
            || info.identity != self.identity
        {
            return Err(malformed());
        }

        if info.allocation_evidence != raw::GEOMETRY_ALLOCATION_PHYSICAL_PIN
            && info.allocation_evidence != raw::GEOMETRY_ALLOCATION_HOST_ALLOCATOR
        {
            return Err(malformed());
        }
        Ok(())
    }
}
pub struct Index {
    prepared_info: raw::IndexInfo,
    handle: NonNull<std::ffi::c_void>,
    context: Context,
}
pub struct DeviceResult {
    handle: NonNull<std::ffi::c_void>,
    context: Context,
    pub stats: Stats,
}
macro_rules! release {
    ($name:ident, $field:ident) => {
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: this owns one native reference; context/library outlive it.
                unsafe { (self.context.inner.client.api.$field)(self.handle.as_ptr()) }
            }
        }
    };
}
release!(Geometry, geometry_release);
release!(Index, index_release);
release!(DeviceResult, result_release);
impl Context {
    fn same(&self, other: &Context) -> Result<()> {
        if !Rc::ptr_eq(&self.inner, &other.inner) {
            Err(Error::new(9, "handle belongs to another context/provider"))
        } else {
            Ok(())
        }
    }
    /// Construct owned XY/SRID0 WKB from nullable device Float64 inputs.
    ///
    /// # Safety
    /// Every descriptor pointer and device span must obey the blocking
    /// constructor header contract and remain live/immutable through return.
    ///
    /// # Errors
    /// Propagates native descriptor, input-value, allocation and device failures;
    /// returns `DEVICE_ERROR` for a null output handle.
    pub unsafe fn construct_device(
        &self,
        request: &raw::CudaGeometryConstructDesc,
    ) -> Result<Geometry> {
        let mut diagnostic = raw::Diagnostic::default();
        let mut handle = std::ptr::null_mut();
        checked(
            unsafe {
                (self.inner.client.api.construct_device)(
                    self.inner.handle.as_ptr(),
                    request,
                    &mut handle,
                    std::ptr::null_mut(),
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        Ok(Geometry {
            identity: request.identity,
            handle: nonnull(handle)?,
            context: self.clone(),
            rows: request.rows,
            kind: raw::WKB,
        })
    }
    /// Gather selected occurrences into owned storage, preserving duplicates and
    /// NULL/EMPTY. Any WKB source selects lossless WKB output with flags zero.
    ///
    /// # Safety
    /// Device spans and their explicit producer stream must satisfy the
    /// blocking gather header contract and remain immutable through return.
    ///
    /// # Errors
    /// Returns `CAPACITY` if source count exceeds the ABI width, `WRONG_OWNER`
    /// for a foreign context, or native descriptor, selection, allocation/device errors.
    pub unsafe fn gather_device(
        &self,
        sources: &[&Geometry],
        request: &raw::CudaGeometryGatherDesc,
    ) -> Result<Geometry> {
        let count =
            u32::try_from(sources.len()).map_err(|_| Error::new(2, "too many gather sources"))?;
        let mut handles = Vec::with_capacity(sources.len());
        for source in sources {
            self.same(&source.context)?;
            handles.push(source.handle.as_ptr());
        }
        let mut diagnostic = raw::Diagnostic::default();
        let mut handle = std::ptr::null_mut();
        checked(
            unsafe {
                (self.inner.client.api.gather_device)(
                    self.inner.handle.as_ptr(),
                    handles.as_ptr(),
                    count,
                    request,
                    &mut handle,
                    std::ptr::null_mut(),
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        let kind = if sources.iter().any(|s| s.kind == raw::WKB) {
            raw::WKB
        } else if request.flags == raw::GATHER_REGION_LAYOUT {
            raw::REGION
        } else if request.flags == raw::GATHER_POINT_LAYOUT {
            raw::POINT
        } else {
            sources[0].kind
        };
        Ok(Geometry {
            identity: request.identity,
            handle: nonnull(handle)?,
            context: self.clone(),
            rows: request.count,
            kind,
        })
    }
    /// # Errors
    /// Returns descriptor/extent errors for invalid host spans, or native geometry
    /// validation, budget, allocation or device failures.
    pub fn upload(&self, geometry: &HostGeometry<'_>) -> Result<Geometry> {
        let descriptor = geometry.descriptor()?;
        let mut diagnostic = raw::Diagnostic::default();
        let mut handle = std::ptr::null_mut();
        // SAFETY: descriptor spans match checked slice lengths and live through
        // synchronous upload. Native code validates geometry and copies buffers.
        checked(
            unsafe {
                (self.inner.client.api.upload)(
                    self.inner.handle.as_ptr(),
                    &descriptor,
                    &mut handle,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        Ok(Geometry {
            identity: descriptor.identity,
            handle: nonnull(handle)?,
            context: self.clone(),
            rows: descriptor.rows,
            kind: descriptor.kind,
        })
    }
    /// # Errors
    /// Returns `WRONG_OWNER` for a foreign context, `BAD_DESCRIPTOR` for mismatched
    /// region/key/validity extents, `STALE_RESOURCE` for inconsistent index identity,
    /// or native preparation, allocation or device failures.
    pub fn prepare(
        &self,
        regions: &Geometry,
        keys: &[i64],
        validity: &[u8],
        version: (u64, u64),
    ) -> Result<(Index, Stats)> {
        self.same(&regions.context)?;
        if regions.kind != 2 || keys.len() != validity.len() || keys.len() as u64 != regions.rows {
            return Err(Error::new(
                1,
                "group keys require matching region rows and validity",
            ));
        }
        let keys = raw::GroupKeys {
            values: keys.as_ptr(),
            validity: validity.as_ptr(),
            rows: keys.len() as u64,
            version_hi: version.0,
            version_lo: version.1,
            ..Default::default()
        };
        let mut diagnostic = raw::Diagnostic::default();
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let code = unsafe {
            (self.inner.client.api.prepare)(
                self.inner.handle.as_ptr(),
                regions.handle.as_ptr(),
                &keys,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        checked(code, &diagnostic).map_err(|mut e| {
            e.stats = Some(Box::new(stats));
            e
        })?;
        let mut index = Index {
            prepared_info: Default::default(),
            handle: nonnull(handle)?,
            context: self.clone(),
        };
        let info = self.index_info(&index)?;
        if info.rows != regions.rows
            || info.region_identity != regions.identity
            || (info.key_version_hi, info.key_version_lo) != version
        {
            return Err(Error::new(
                6,
                "prepared index identity/key metadata differs from inputs",
            ));
        }
        index.prepared_info = info;
        Ok((index, stats))
    }
    /// One explicit region row per point; u64::MAX means a missing operand.
    ///
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, `BAD_DESCRIPTOR` for mismatched
    /// target count, or native map, CRS, allocation and device failures.
    pub fn intersects_pairs(
        &self,
        points: &Geometry,
        regions: &Geometry,
        targets: &[u64],
    ) -> Result<DeviceResult> {
        self.same(&points.context)?;
        self.same(&regions.context)?;
        if targets.len() as u64 != points.rows {
            return Err(Error::new(1, "pair targets must match point rows"));
        }
        let request = raw::PairsRequest {
            operation: 1,
            targets: targets.as_ptr(),
            target_count: targets.len() as u64,
            ..Default::default()
        };
        let mut diagnostic = raw::Diagnostic::default();
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let code = unsafe {
            (self.inner.client.api.pairs)(
                self.inner.handle.as_ptr(),
                points.handle.as_ptr(),
                regions.handle.as_ptr(),
                &request,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        self.result(code, handle, stats, &diagnostic)
    }
    fn result(
        &self,
        code: i32,
        handle: raw::Handle,
        stats: Stats,
        diagnostic: &raw::Diagnostic,
    ) -> Result<DeviceResult> {
        checked(code, diagnostic).map_err(|mut e| {
            e.stats = Some(Box::new(stats));
            e
        })?;
        Ok(DeviceResult {
            handle: nonnull(handle)?,
            context: self.clone(),
            stats,
        })
    }
}
impl DeviceResult {
    /// # Errors
    /// Propagates native query errors; returns `DEVICE_ERROR` if length exceeds capacity.
    pub fn info(&self) -> Result<raw::ResultInfo> {
        let mut info = raw::ResultInfo::default();
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (self.context.inner.client.api.info)(
                    self.handle.as_ptr(),
                    &mut info,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if info.length > info.capacity {
            return Err(Error::new(3, "result length exceeds capacity"));
        }
        Ok(info)
    }
    fn extent(&self, kind: u32, bytes_per_row: usize, max_export_bytes: u64) -> Result<usize> {
        let info = self.info()?;
        if info.kind != kind {
            return Err(Error::new(1, "result kind does not match export"));
        }
        let length = usize::try_from(info.length)
            .map_err(|_| Error::new(2, "host result extent overflow"))?;
        let bytes = length
            .checked_mul(bytes_per_row)
            .ok_or_else(|| Error::new(2, "host export byte overflow"))?;
        if bytes as u64 > max_export_bytes {
            return Err(Error::new(2, "host export/staging budget exceeded"));
        }
        Ok(length)
    }
    /// Budget includes Rust staging and returned rows. The native context also
    /// reserves host export capacity; that quota is not another allocated array.
    ///
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` for another result kind, `CAPACITY` for extent,
    /// budget or allocation failure, `DEVICE_ERROR` for malformed validity, or native export errors.
    pub fn copy_counts(&self, max_export_bytes: u64) -> Result<Vec<(Option<i64>, i64)>> {
        let length = self.extent(
            2,
            17 + std::mem::size_of::<(Option<i64>, i64)>(),
            max_export_bytes,
        )?;
        let mut keys = zeros::<i64>(length)?;
        let mut valid = zeros::<u8>(length)?;
        let mut counts = zeros::<i64>(length)?;
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (self.context.inner.client.api.copy_counts)(
                    self.handle.as_ptr(),
                    keys.as_mut_ptr(),
                    valid.as_mut_ptr(),
                    counts.as_mut_ptr(),
                    length as u64,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(length)
            .map_err(|e| Error::new(2, e.to_string()))?;
        for i in 0..length {
            if valid[i] > 1 {
                return Err(Error::new(3, "invalid native key validity"));
            }
            rows.push((if valid[i] == 1 { Some(keys[i]) } else { None }, counts[i]));
        }
        Ok(rows)
    }
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` for another result kind, `CAPACITY` for extent,
    /// budget or allocation failure, `DEVICE_ERROR` for invalid Boolean/validity bytes,
    /// or native export errors.
    pub fn copy_booleans(&self, max_export_bytes: u64) -> Result<Vec<Option<bool>>> {
        let length = self.extent(1, 2 + std::mem::size_of::<Option<bool>>(), max_export_bytes)?;
        let mut values = zeros::<u8>(length)?;
        let mut valid = zeros::<u8>(length)?;
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (self.context.inner.client.api.copy_booleans)(
                    self.handle.as_ptr(),
                    values.as_mut_ptr(),
                    valid.as_mut_ptr(),
                    length as u64,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(length)
            .map_err(|e| Error::new(2, e.to_string()))?;
        for i in 0..length {
            if valid[i] > 1 || values[i] > 1 {
                return Err(Error::new(3, "invalid native Boolean output"));
            }
            rows.push(if valid[i] == 1 {
                Some(values[i] == 1)
            } else {
                None
            });
        }
        Ok(rows)
    }
}
