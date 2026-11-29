// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native HGT/geoid preparation and explicit-stream physical ray execution.
//! Output is packed Float64 longitude/latitude degrees and WGS84 height metres.
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, c_void, CStr, CString},
    path::Path,
    sync::{Arc, Mutex},
};
mod source;
pub use source::{DemIndex, Geoid};
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidInput,
    UnsupportedMeaning,
    ResourceLimit,
    Cuda,
    Internal,
}
#[derive(Debug)]
pub struct Error {
    pub kind: ErrorKind,
    pub detail: String,
}
impl Error {
    pub fn new(kind: ErrorKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.detail)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone, Copy)]
pub struct Region {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}
impl Region {
    pub fn cells(self) -> Result<Vec<(i32, i32)>> {
        if [self.west, self.south, self.east, self.north]
            .iter()
            .any(|v| !v.is_finite())
            || self.west > self.east
            || self.south > self.north
            || self.east - self.west > 180.0
            || self.west < -180.0
            || self.east > 180.0
            || self.south < -90.0
            || self.north > 90.0
        {
            return Err(Error::new(
                ErrorKind::UnsupportedMeaning,
                "unsupported or invalid terrain region",
            ));
        }
        let mut cells = Vec::new();
        for x in self.west.floor() as i32..=self.east.floor() as i32 {
            for y in self.south.floor() as i32..=self.north.floor() as i32 {
                cells.push((x, y));
            }
        }
        Ok(cells)
    }
}
pub struct TerrainSource {
    pub dem: DemIndex,
    pub geoid: std::sync::Arc<Geoid>,
    pub(super) shared: std::sync::Arc<super::shared::Resources>,
}
impl TerrainSource {
    pub fn open(dem: &Path, geoid: &Path) -> Result<Self> {
        Self::open_shared(
            dem,
            geoid,
            std::sync::Arc::new(super::shared::Resources::new(0, 0, 0, 0)),
        )
    }
    pub fn open_shared(
        dem: &Path,
        geoid: &Path,
        shared: std::sync::Arc<super::shared::Resources>,
    ) -> Result<Self> {
        Ok(Self {
            dem: DemIndex::scan(dem)?,
            geoid: shared.geoid(geoid).map_err(source::shared_error)?,
            shared,
        })
    }
    pub fn check_region(&self, region: Region) -> Result<()> {
        self.dem.check_region(&self.geoid, region)
    }
    pub fn prepare(&self, region: Region, context: usize, stream: usize) -> Result<Terrain> {
        let path = std::env::var_os("CUGEO_PHYSICAL_TERRAIN_LIBRARY").ok_or_else(|| {
            Error::new(
                ErrorKind::UnsupportedMeaning,
                "missing native terrain library",
            )
        })?;
        self.prepare_with_library(region, context, stream, Path::new(&path))
    }
    pub fn prepare_with_library(
        &self,
        region: Region,
        context: usize,
        stream: usize,
        path: &Path,
    ) -> Result<Terrain> {
        let tiles = self
            .dem
            .prepare_shared(&self.geoid, region, Some(&self.shared))?;
        if let Some(resources) = self
            .shared
            .device_tiles
            .lock()
            .map_err(|_| Error::new(ErrorKind::Internal, "terrain resource owner poisoned"))?
            .clone()
        {
            if resources.path
                != path
                    .canonicalize()
                    .map_err(|e| Error::new(ErrorKind::InvalidInput, e.to_string()))?
            {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "terrain library differs from resource owner",
                ));
            }
            return resources.assemble(&tiles, context, stream);
        }
        let inputs: Vec<TileInput> = tiles
            .iter()
            .map(|t| TileInput {
                raw: t.raw.as_ptr(),
                geoid: t.geoid.as_ptr(),
                rows: t.rows.as_ptr(),
                cols: t.cols.as_ptr(),
                wr: t.wr.as_ptr(),
                wc: t.wc.as_ptr(),
                size: t.size as i64,
                geoid_height: t.geoid_height as i64,
                geoid_width: t.geoid_width as i64,
                west: t.west,
                south: t.south,
            })
            .collect();
        let api = Arc::new(Api::load(path)?);
        let mut handle = std::ptr::null_mut();
        call(|error, size| unsafe {
            (api.build)(
                context,
                stream,
                inputs.as_ptr(),
                inputs.len(),
                &mut handle,
                error,
                size,
            )
        })?;
        Ok(Terrain { api, handle })
    }
}
#[repr(C)]
struct TileInput {
    raw: *const f64,
    geoid: *const f64,
    rows: *const i64,
    cols: *const i64,
    wr: *const f64,
    wc: *const f64,
    size: i64,
    geoid_height: i64,
    geoid_width: i64,
    west: i32,
    south: i32,
}
type Build = unsafe extern "C" fn(
    usize,
    usize,
    *const TileInput,
    usize,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type Compute = unsafe extern "C" fn(
    *mut c_void,
    usize,
    *const f64,
    usize,
    *const f64,
    usize,
    *const f64,
    usize,
    usize,
    u64,
    u64,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type Query = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_char, usize) -> c_int;
type Action = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;
struct Api {
    library: *mut c_void,
    build: Build,
    compute: Compute,
    query: Query,
    wait: Action,
    execution_close: Action,
    close: Action,
    budget_create: BudgetCreate,
    budget_close: Action,
    budget_info: Info,
    atlas_bytes: Info,
    tile_leases: Info,
    build_retained: BuildRetained,
    assemble: Assemble,
}
// dlopen handles and resolved immutable function pointers are thread-safe;
// per-model execution handles remain separately owned.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}
type BudgetCreate =
    unsafe extern "C" fn(usize, usize, *mut *mut c_void, *mut c_char, usize) -> c_int;
type Info = unsafe extern "C" fn(*mut c_void, *mut usize, *mut c_char, usize) -> c_int;
type BuildRetained = unsafe extern "C" fn(
    *mut c_void,
    usize,
    usize,
    *const TileInput,
    usize,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type Assemble = unsafe extern "C" fn(
    usize,
    usize,
    *const *mut c_void,
    usize,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}
impl Api {
    fn load(path: &Path) -> Result<Self> {
        let path = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
            Error::new(
                ErrorKind::InvalidInput,
                "native terrain library path contains NUL",
            )
        })?;
        unsafe {
            let library = dlopen(path.as_ptr(), 2);
            if library.is_null() {
                let message = dlerror();
                return Err(Error::new(
                    ErrorKind::UnsupportedMeaning,
                    if message.is_null() {
                        "cannot load native terrain library".into()
                    } else {
                        CStr::from_ptr(message).to_string_lossy().into_owned()
                    },
                ));
            }
            unsafe fn symbol<T: Copy>(library: *mut c_void, name: &CStr) -> Result<T> {
                let pointer = dlsym(library, name.as_ptr());
                if pointer.is_null() {
                    return Err(Error::new(
                        ErrorKind::UnsupportedMeaning,
                        format!("missing terrain symbol {}", name.to_string_lossy()),
                    ));
                }
                Ok(std::mem::transmute_copy(&pointer))
            }
            let result = (|| {
                Ok(Self {
                    library,
                    build: symbol(library, c"cugeo_terrain_build")?,
                    compute: symbol(library, c"cugeo_terrain_compute")?,
                    query: symbol(library, c"cugeo_terrain_query")?,
                    wait: symbol(library, c"cugeo_terrain_wait")?,
                    execution_close: symbol(library, c"cugeo_terrain_execution_close")?,
                    close: symbol(library, c"cugeo_terrain_close")?,
                    budget_create: symbol(library, c"cugeo_terrain_budget_create")?,
                    budget_close: symbol(library, c"cugeo_terrain_budget_close")?,
                    budget_info: symbol(library, c"cugeo_terrain_budget_info")?,
                    atlas_bytes: symbol(library, c"cugeo_terrain_atlas_bytes")?,
                    tile_leases: symbol(library, c"cugeo_terrain_tile_leases")?,
                    build_retained: symbol(library, c"cugeo_terrain_build_retained")?,
                    assemble: symbol(library, c"cugeo_terrain_assemble")?,
                })
            })();
            if result.is_err() {
                dlclose(library);
            }
            result
        }
    }
}
impl Drop for Api {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.library);
        }
    }
}
fn call(function: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<()> {
    let mut error = [0 as c_char; 1024];
    let code = function(error.as_mut_ptr(), error.len());
    if code == 0 {
        return Ok(());
    }
    let kind = match code {
        1 => ErrorKind::InvalidInput,
        2 => ErrorKind::UnsupportedMeaning,
        3 => ErrorKind::ResourceLimit,
        _ => ErrorKind::Cuda,
    };
    Err(Error::new(
        kind,
        unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy(),
    ))
}
pub struct Terrain {
    api: Arc<Api>,
    handle: *mut c_void,
}
impl Terrain {
    /// Queues physical rays on the explicit current context's stream.
    ///
    /// # Safety
    /// `output` addresses writable Float64 `[3, rows.len(), pixels.len()]` and
    /// `unresolved` one writable u64. They must not overlap and their owners must
    /// remain live and exclusive until execution wait/close completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compute(
        &self,
        rows: &[[f64; 12]],
        raw: &[[f64; 3]],
        pixels: &[f64],
        max_samples: usize,
        stream: usize,
        output: u64,
        unresolved: u64,
    ) -> Result<Execution> {
        let mut handle = std::ptr::null_mut();
        call(|error, size| {
            (self.api.compute)(
                self.handle,
                stream,
                rows.as_ptr().cast(),
                rows.len(),
                raw.as_ptr().cast(),
                raw.len(),
                pixels.as_ptr(),
                pixels.len(),
                max_samples,
                output,
                unresolved,
                &mut handle,
                error,
                size,
            )
        })?;
        Ok(Execution {
            api: self.api.clone(),
            handle,
        })
    }
    pub fn close(&mut self) -> Result<()> {
        if !self.handle.is_null() {
            call(|error, size| unsafe { (self.api.close)(self.handle, error, size) })?;
            self.handle = std::ptr::null_mut();
        }
        Ok(())
    }
}
impl Drop for Terrain {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}
pub struct Execution {
    api: Arc<Api>,
    handle: *mut c_void,
}
impl Execution {
    pub fn query(&mut self) -> Result<bool> {
        let mut ready = 0;
        call(|error, size| unsafe { (self.api.query)(self.handle, &mut ready, error, size) })?;
        Ok(ready != 0)
    }
    pub fn wait(&mut self) -> Result<()> {
        call(|error, size| unsafe { (self.api.wait)(self.handle, error, size) })
    }
    pub fn close(&mut self) -> Result<()> {
        if !self.handle.is_null() {
            call(|error, size| unsafe { (self.api.execution_close)(self.handle, error, size) })?;
            self.handle = std::ptr::null_mut();
        }
        Ok(())
    }
}
impl Drop for Execution {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod admission_tests;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct TileIdentity {
    hgt: cugeo_raster::FileIdentity,
    geoid: cugeo_raster::FileIdentity,
    west: i32,
    south: i32,
    size: usize,
}
struct ImmutableTile {
    api: Arc<Api>,
    handle: *mut c_void,
    bytes: [usize; 2],
}
// C++ handles expose immutable nodes/trees. Destruction drains producer work
// in its recorded context; native atlas/execution shared_ptr leases retain use.
unsafe impl Send for ImmutableTile {}
unsafe impl Sync for ImmutableTile {}
impl ImmutableTile {
    fn unleased(&self) -> Result<bool> {
        let mut count = 0;
        call(|e, n| unsafe { (self.api.tile_leases)(self.handle, &mut count, e, n) })?;
        Ok(count == 0)
    }
}
impl Drop for ImmutableTile {
    fn drop(&mut self) {
        if call(|e, n| unsafe { (self.api.close)(self.handle, e, n) }).is_err() {
            std::process::abort();
        }
    }
}
/// Caller-owned retained ellipsoidal tiles. No eviction policy runs implicitly.
/// Capacity bounds charged persistent device extents, including evicted live
/// leases; model atlas metadata, execution scratch and preparation temporaries
/// are separate. Clear releases retention; active executions keep tile leases.
pub struct TileResources {
    api: Arc<Api>,
    path: std::path::PathBuf,
    context: usize,
    budget: *mut c_void,
    tiles: Mutex<RetainedTiles>,
}
#[derive(Default)]
struct RetainedTiles {
    entries: HashMap<TileIdentity, Arc<ImmutableTile>>,
    builds: usize,
    hits: usize,
    evictions: usize,
}
fn count_tiles(count: usize, added: usize) -> Result<usize> {
    count
        .checked_add(added)
        .ok_or_else(|| Error::new(ErrorKind::ResourceLimit, "terrain counter overflow"))
}
// All map/publication operations serialize; the budget and immutable tile
// handles are native thread-safe owners, each bound to the declared context.
unsafe impl Send for TileResources {}
unsafe impl Sync for TileResources {}
impl TileResources {
    pub fn new(path: &Path, context: usize, capacity: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "terrain resources need explicit context",
            ));
        }
        let path = path
            .canonicalize()
            .map_err(|e| Error::new(ErrorKind::InvalidInput, e.to_string()))?;
        let api = Arc::new(Api::load(&path)?);
        let mut budget = std::ptr::null_mut();
        call(|e, n| unsafe { (api.budget_create)(context, capacity, &mut budget, e, n) })?;
        Ok(Self {
            api,
            path,
            context,
            budget,
            tiles: Mutex::new(RetainedTiles::default()),
        })
    }
    pub fn clear(&self) -> Result<()> {
        let mut tiles = self
            .tiles
            .lock()
            .map_err(|_| Error::new(ErrorKind::Internal, "terrain publication poisoned"))?;
        tiles.evictions = count_tiles(tiles.evictions, tiles.entries.len())?;
        tiles.entries.clear();
        Ok(())
    }
    /// Drop only retained tiles with no Rust handoff or native atlas/execution leases.
    pub fn evict_unused(&self) -> Result<()> {
        let mut tiles = self
            .tiles
            .lock()
            .map_err(|_| Error::new(ErrorKind::Internal, "terrain publication poisoned"))?;
        let RetainedTiles {
            entries, evictions, ..
        } = &mut *tiles;
        let mut failure = None;
        entries.retain(|_, tile| {
            // Rust leases cover handoff; native atlases keep C++ ownership after it.
            if failure.is_some() || Arc::strong_count(tile) != 1 {
                return true;
            }
            let result = tile.unleased().and_then(|unused| {
                if unused {
                    *evictions = count_tiles(*evictions, 1)?;
                }
                Ok(!unused)
            });
            match result {
                Ok(keep) => keep,
                Err(error) => {
                    failure = Some(error);
                    true
                }
            }
        });
        failure.map_or(Ok(()), Err)
    }
    /// Capacity, charged live/high water, retained device/pinned payload, tiles,
    /// cumulative successful publications, retained lookups and removed entries.
    pub fn info(&self) -> Result<[usize; 9]> {
        let tiles = self
            .tiles
            .lock()
            .map_err(|_| Error::new(ErrorKind::Internal, "terrain publication poisoned"))?;
        let mut info = [0; 9];
        call(|e, n| unsafe { (self.api.budget_info)(self.budget, info.as_mut_ptr(), e, n) })?;
        for tile in tiles.entries.values() {
            info[3] += tile.bytes[0];
            info[4] += tile.bytes[1];
        }
        info[5] = tiles.entries.len();
        info[6..].copy_from_slice(&[tiles.builds, tiles.hits, tiles.evictions]);
        Ok(info)
    }
    fn assemble(
        &self,
        tiles: &[source::PreparedTile],
        context: usize,
        stream: usize,
    ) -> Result<Terrain> {
        if context != self.context {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "terrain resource context mismatch",
            ));
        }
        let mut retained = self
            .tiles
            .lock()
            .map_err(|_| Error::new(ErrorKind::Internal, "terrain publication poisoned"))?;
        let mut leases = Vec::new();
        for t in tiles {
            let key = t.identity.as_ref().ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "terrain resource needs versioned HGT and geoid",
                )
            })?;
            if retained.entries.contains_key(key) {
                retained.hits = count_tiles(retained.hits, 1)?;
            } else {
                let builds = count_tiles(retained.builds, 1)?;
                let input = TileInput {
                    raw: t.raw.as_ptr(),
                    geoid: t.geoid.as_ptr(),
                    rows: t.rows.as_ptr(),
                    cols: t.cols.as_ptr(),
                    wr: t.wr.as_ptr(),
                    wc: t.wc.as_ptr(),
                    size: t.size as i64,
                    geoid_height: t.geoid_height as i64,
                    geoid_width: t.geoid_width as i64,
                    west: t.west,
                    south: t.south,
                };
                let mut handle = std::ptr::null_mut();
                call(|e, n| unsafe {
                    (self.api.build_retained)(
                        self.budget,
                        context,
                        stream,
                        &input,
                        1,
                        &mut handle,
                        e,
                        n,
                    )
                })?;
                let mut tile = ImmutableTile {
                    api: self.api.clone(),
                    handle,
                    bytes: [0; 2],
                };
                call(|e, n| unsafe {
                    (self.api.atlas_bytes)(handle, tile.bytes.as_mut_ptr(), e, n)
                })?;
                retained.entries.insert(key.clone(), Arc::new(tile));
                retained.builds = builds;
            }
            leases.push(retained.entries[key].clone());
        }
        drop(retained);
        let pointers: Vec<_> = leases.iter().map(|t| t.handle).collect();
        let mut handle = std::ptr::null_mut();
        call(|e, n| unsafe {
            (self.api.assemble)(
                context,
                stream,
                pointers.as_ptr(),
                pointers.len(),
                &mut handle,
                e,
                n,
            )
        })?;
        Ok(Terrain {
            api: self.api.clone(),
            handle,
        })
    }
}
impl Drop for TileResources {
    fn drop(&mut self) {
        self.tiles
            .get_mut()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .clear();
        if call(|e, n| unsafe { (self.api.budget_close)(self.budget, e, n) }).is_err() {
            std::process::abort();
        }
    }
}
