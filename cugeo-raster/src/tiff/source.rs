// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl RasterSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache_capacity(path, 0)
    }

    pub fn open_with_cache_capacity(
        path: impl AsRef<Path>,
        cache_capacity_bytes: usize,
    ) -> Result<Self> {
        Self::open_storage(path.as_ref(), cache_capacity_bytes, true)
    }

    fn open_storage(
        path: &Path,
        cache_capacity_bytes: usize,
        discover_masks: bool,
    ) -> Result<Self> {
        Self::open_storage_scoped(path, path, cache_capacity_bytes, discover_masks)
    }

    fn open_storage_scoped(
        path: &Path,
        display_path: &Path,
        cache_capacity_bytes: usize,
        discover_masks: bool,
    ) -> Result<Self> {
        let mut leases = writer_vec(0)?;
        let absolute_path = source_absolute_path(path, &mut leases)?;
        let file = File::open(path)
            .map_err(|error| Error::Io(format!("open {}: {error}", path.display())))?;
        #[cfg(all(feature = "gds", target_os = "linux"))]
        let gds_transport = GdsTransport::acquire(path, &file);
        let length = file
            .metadata()
            .map_err(|error| Error::Io(format!("inspect {}: {error}", path.display())))?
            .len();
        let (endian, mut parsed, mut typed) = Parser::new(&file, length)?.parse(display_path)?;
        leases.append(&mut parsed.leases)?;
        let info = parsed.info;
        #[cfg(all(feature = "gds", target_os = "linux"))]
        let gds_transport = gds_transport.finish_after_parse(&file);
        leases.append(&mut typed.leases)?;
        let typed_info = typed.info;
        let (owned_path, path_lease) = writer_session::writer_path(display_path)?;
        if let Some(lease) = path_lease {
            leases.push(lease)?;
        }
        let mask_sidecar = if discover_masks {
            Self::open_mask_sidecar(&absolute_path, &mut leases)
        } else {
            None
        };
        let pam_validity = if discover_masks {
            crate::io::masks::discovery::inspect_pam_validity(&absolute_path)
        } else {
            Ok(false)
        };
        Ok(Self {
            dataset_id: NEXT_DATASET_ID.fetch_add(1, Ordering::Relaxed),
            path: owned_path,
            absolute_path,
            file,
            #[cfg(all(feature = "gds", target_os = "linux"))]
            gds_transport,
            file_length: length,
            endian,
            info,
            typed_info,
            chunk_cache: Mutex::new(ChunkCache::new(cache_capacity_bytes)),
            mask_sidecar,
            pam_validity,
            metadata_leases: leases,
            metadata_admission: None,
        })
    }

    /// Opens a replacement snapshot using the captured source path. The old
    /// source and its retained sidecars remain usable until their owners drop.
    pub fn reopen(&self) -> Result<Self> {
        if let Some(admission) = &self.metadata_admission {
            return Self::open_bounded_at(
                &self.absolute_path,
                &self.path,
                admission.receipt.budget_bytes,
                admission.receipt.retained_input_bytes,
                admission.info()?.retained_bytes,
                |_| Ok(()),
            );
        }
        Self::open_storage_scoped(
            &self.absolute_path,
            &self.path,
            self.batch_cache_capacity_bytes(),
            true,
        )
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(feature = "nvtiff")]
    /// NUL-terminated Linux descriptor path for this retained file. The source
    /// must outlive SDK use; unavailable descriptor aliases are Unsupported.
    pub(crate) fn nvtiff_file_path(&self) -> Result<[u8; 32]> {
        #[cfg(target_os = "linux")]
        {
            use std::io::Write;
            use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
            let mut alias = [0; 32];
            let mut writer = std::io::Cursor::new(alias.as_mut_slice());
            write!(writer, "/proc/self/fd/{}", self.file.as_raw_fd())
                .map_err(|error| Error::Buffer(format!("TIFF descriptor alias: {error}")))?;
            let length = writer.position() as usize;
            let original = self
                .file
                .metadata()
                .map_err(|error| Error::Io(format!("inspect retained TIFF: {error}")))?;
            let path = Path::new(std::ffi::OsStr::from_bytes(&alias[..length]));
            let resolved = std::fs::metadata(path).map_err(|error| {
                Error::Unsupported(format!(
                    "retained TIFF descriptor alias unavailable: {error}"
                ))
            })?;
            if original.dev() != resolved.dev() || original.ino() != resolved.ino() {
                return Err(Error::Unsupported(
                    "retained TIFF descriptor alias does not identify the opened source".into(),
                ));
            }
            Ok(alias)
        }
        #[cfg(not(target_os = "linux"))]
        Err(Error::Unsupported(
            "nvTIFF retained file binding requires Linux descriptor aliases".into(),
        ))
    }

    pub fn info(&self) -> &SourceInfo {
        &self.info
    }

    /// Returns the authoritative typed metadata owned by this dataset.
    pub fn dataset_info(&self) -> &DatasetInfo {
        &self.typed_info
    }

    #[cfg(test)]
    pub(crate) fn retained_metadata_bytes(&self) -> Result<usize> {
        let own = self.metadata_leases.iter().try_fold(
            self.metadata_leases.capacity_bytes(),
            |bytes, lease| {
                bytes
                    .checked_add(lease.bytes())
                    .ok_or_else(|| Error::ResourceLimit("source metadata extent overflows".into()))
            },
        )?;
        let sidecar = match &self.mask_sidecar {
            Some(Ok(sidecar)) => sidecar.retained_metadata_bytes()?,
            _ => 0,
        };
        own.checked_add(sidecar)
            .ok_or_else(|| Error::ResourceLimit("source metadata extent overflows".into()))
    }

    pub(crate) fn metadata_scope(&self) -> Result<Option<crate::io::host_memory::HostScope>> {
        self.metadata_admission
            .as_ref()
            .map(|admission| admission.enter())
            .transpose()
    }

    pub fn source_memory_info(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.metadata_admission
            .as_ref()
            .map(|admission| admission.info())
            .transpose()
    }

    fn metadata_owner_bytes() -> usize {
        std::mem::size_of::<Self>() + 3 * std::mem::size_of::<usize>()
    }

    /// Opens uncached TIFF metadata under the existing native host admission.
    /// Opaque provider, XML and transport storage remains unobserved. All
    /// requested parser storage and overlap is admitted before allocation.
    pub fn open_with_memory_budget(
        path: impl AsRef<Path>,
        budget_bytes: usize,
        retained_input_bytes: usize,
    ) -> Result<Self> {
        Self::open_bounded_at(
            path.as_ref(),
            path.as_ref(),
            budget_bytes,
            retained_input_bytes,
            0,
            |_| Ok(()),
        )
    }

    #[cfg(feature = "orthorect")]
    pub(crate) fn open_with_memory_budget_and_validate(
        path: &Path,
        budget_bytes: usize,
        retained_input_bytes: usize,
        validate: impl FnMut(&Self) -> Result<()>,
    ) -> Result<Self> {
        Self::open_bounded_at(path, path, budget_bytes, retained_input_bytes, 0, validate)
    }

    fn open_bounded_at(
        path: &Path,
        display_path: &Path,
        budget_bytes: usize,
        retained_input_bytes: usize,
        overlap_bytes: usize,
        mut validate: impl FnMut(&Self) -> Result<()>,
    ) -> Result<Self> {
        if budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "source metadata cap must be positive".into(),
            ));
        }
        let (mut source, admission) = crate::io::host_memory::HostAdmission::prepare(
            budget_bytes,
            retained_input_bytes,
            overlap_bytes,
            Self::metadata_owner_bytes(),
            |fixed, _admission| {
                let mut source = Self::open_storage_scoped(path, display_path, 0, true)?;
                if let Some(lease) = fixed {
                    source.metadata_leases.push(lease)?;
                }
                source.scoped_mask_sources(0)?;
                validate(&source)?;
                Ok(source)
            },
        )?;
        source.metadata_admission = Some(admission);
        Ok(source)
    }

    /// Builds an immutable native batch plan directly from the compatibility
    /// dataset owner used by the C ABI.
    pub fn plan_reads(
        &self,
        requests: &[crate::io::ReadRequestSpec],
        policy: crate::io::ReadPolicy,
    ) -> Result<crate::io::ReadBatchPlan> {
        crate::read_batch::plan_reads(self, requests, policy)
    }

    /// Executes a reusable native batch plan directly from the compatibility
    /// dataset owner used by the C ABI.
    pub fn read_many_into(
        &self,
        plan: &crate::io::ReadBatchPlan,
        requests: &mut [crate::io::ReadRequest<'_>],
        results: &mut [crate::io::ReadResult],
        cancellation: Option<&crate::io::ReadCancellation>,
    ) -> Result<crate::io::ReadBatchReceipt> {
        crate::read_batch::read_many_into(self, plan, requests, results, cancellation)
    }

    pub(crate) const fn batch_dataset_id(&self) -> u64 {
        self.dataset_id
    }

    pub(crate) const fn batch_endian(&self) -> Endian {
        self.endian
    }

    /// Stable metadata fingerprint used to reject a plan built for another
    /// opened image family. It deliberately covers the physical chunk table
    /// and sample interpretation, but does not hash the complete file payload.
    pub(crate) fn batch_dataset_fingerprint(&self) -> u64 {
        fn mix(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *hash ^= u64::from(*byte);
                *hash = hash.wrapping_mul(1_099_511_628_211);
            }
        }
        fn mix_u64(hash: &mut u64, value: u64) {
            mix(hash, &value.to_le_bytes());
        }

        let mut hash = 14_695_981_039_346_656_037u64;
        mix(&mut hash, self.path.as_os_str().as_encoded_bytes());
        mix_u64(&mut hash, self.file_length);
        mix_u64(&mut hash, self.info.images.len() as u64);
        for image in &self.info.images {
            for value in [
                image.ifd_offset,
                image.width as u64,
                image.height as u64,
                image.bands as u64,
                u64::from(image.compression),
                u64::from(image.planar_configuration),
                u64::from(image.orientation),
                u64::from(image.predictor),
            ] {
                mix_u64(&mut hash, value);
            }
            for value in image
                .chunk_offsets
                .iter()
                .chain(image.chunk_byte_counts.iter())
            {
                mix_u64(&mut hash, *value);
            }
        }
        hash
    }

    pub(crate) fn batch_image(&self, image_index: usize) -> Result<&ImageInfo> {
        self.image(image_index)
    }

    pub(crate) fn batch_file_reader(&self) -> Result<BatchFileReader> {
        Ok(BatchFileReader {
            file: self.file.try_clone().map_err(|error| {
                Error::Io(format!("clone TIFF descriptor for batch workers: {error}"))
            })?,
            file_length: self.file_length,
        })
    }

    pub(crate) fn batch_cache_get(&self, offset: u64, byte_count: u64) -> Option<Arc<Vec<u8>>> {
        self.chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get((offset, byte_count))
    }

    pub(crate) fn batch_cache_capacity_bytes(&self) -> usize {
        self.chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .capacity_bytes
    }

    /// Snapshot the source cache bytes used by immutable batch-plan memory
    /// accounting. Batch reads may consume existing entries but do not insert
    /// new ones, so the resident value is also their projected high-water.
    pub(crate) fn batch_cache_memory_bytes(&self) -> (usize, usize) {
        let cache = self
            .chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (cache.capacity_bytes, cache.resident_bytes)
    }

    /// Reads an exactly contiguous sequence of physical chunk buffers. Linux
    /// uses `preadv`; portable builds issue one positional read per buffer.
    /// `system_calls` is incremented before every attempted read syscall so a
    /// failed receipt can still report the exact submission count.
    pub(crate) fn batch_read_contiguous(
        &self,
        first_offset: u64,
        arena: &mut [u8],
        ranges: &[Range<usize>],
        scratch: &mut BatchReadScratch,
        system_calls: &mut u64,
    ) -> std::result::Result<(), BatchRuntimeFailure> {
        let mut end = first_offset;
        for range in ranges {
            if range.start > range.end || range.end > arena.len() {
                return Err(BatchRuntimeFailure::ArenaRange {
                    start: range.start,
                    end: range.end,
                    arena_length: arena.len(),
                });
            }
            let range_length = range.len() as u64;
            end = end
                .checked_add(range_length)
                .ok_or(BatchRuntimeFailure::ReadRangeOverflow {
                    offset: end,
                    length: range_length,
                })?;
        }
        let length = end - first_offset;
        if end > self.file_length {
            return Err(BatchRuntimeFailure::ReadRangeExceedsFile {
                offset: first_offset,
                length,
                file_length: self.file_length,
            });
        }

        #[cfg(target_os = "linux")]
        {
            scratch.vectors.clear();
            let arena_pointer = arena.as_mut_ptr();
            if ranges.len() > scratch.vectors.capacity() {
                return Err(BatchRuntimeFailure::ArenaRange {
                    start: 0,
                    end: ranges.len(),
                    arena_length: scratch.vectors.capacity(),
                });
            }
            for range in ranges {
                scratch.vectors.push(IoVec {
                    // SAFETY: every range was checked against `arena` above,
                    // and the planner constructs non-overlapping chunk ranges.
                    base: unsafe { arena_pointer.add(range.start) }.cast(),
                    length: range.len(),
                });
            }
            let result = unsafe {
                preadv_exact_counted(&self.file, &mut scratch.vectors, first_offset, system_calls)
            };
            // Do not retain arena pointers beyond this mutex-protected call.
            // `BatchReadScratch` is stored in the reusable plan and may move
            // between threads while empty.
            scratch.vectors.clear();
            result
        }

        #[cfg(not(target_os = "linux"))]
        {
            let mut offset = first_offset;
            for range in ranges {
                let mut consumed = 0usize;
                while consumed < range.len() {
                    *system_calls = system_calls.checked_add(1).ok_or_else(|| {
                        BatchRuntimeFailure::MetricOverflow(BatchMetric::SystemCalls)
                    })?;
                    let read_offset = offset.checked_add(consumed as u64).ok_or(
                        BatchRuntimeFailure::ReadOffsetOverflow {
                            offset,
                            advance: consumed as u64,
                        },
                    )?;
                    match self
                        .file
                        .read_at(&mut arena[range.start + consumed..range.end], read_offset)
                    {
                        Ok(0) => {
                            return Err(BatchRuntimeFailure::UnexpectedEof {
                                operation: BatchReadOperation::Positional,
                                offset: read_offset,
                            });
                        }
                        Ok(read) => consumed += read,
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(error) => {
                            return Err(BatchRuntimeFailure::from_io_error(
                                BatchReadOperation::Positional,
                                read_offset,
                                &error,
                            ));
                        }
                    }
                }
                offset = offset.checked_add(range.len() as u64).ok_or(
                    BatchRuntimeFailure::ReadOffsetOverflow {
                        offset,
                        advance: range.len() as u64,
                    },
                )?;
            }
            Ok(())
        }
    }

    pub fn explain_json(&self) -> String {
        let info = &self.typed_info;
        let base = &info.images()[0];
        let cache = self
            .chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .snapshot();
        let georeference = info.georeference();
        let transform = georeference.transform().map_or_else(
            || "null".into(),
            |value| {
                format!(
                    "[{},{},{},{},{},{}]",
                    json_f64(value[0]),
                    json_f64(value[1]),
                    json_f64(value[2]),
                    json_f64(value[3]),
                    json_f64(value[4]),
                    json_f64(value[5])
                )
            },
        );
        let area_or_point = georeference
            .pixel_interpretation()
            .name()
            .map_or_else(|| "null".into(), |value| format!("\"{value}\""));
        let epsg = georeference
            .crs()
            .and_then(|crs| crs.epsg())
            .map_or_else(|| "null".into(), |value| value.to_string());
        let nodata = georeference
            .nodata()
            .map_or_else(|| "null".into(), json_f64);
        let rpc = georeference.rpc().map_or_else(|| "null".into(), rpc_json);
        let images = info
            .images()
            .iter()
            .map(|image| {
                let tile_width = image
                    .tile_width()
                    .map_or_else(|| "null".into(), |value| value.to_string());
                let tile_height = image
                    .tile_height()
                    .map_or_else(|| "null".into(), |value| value.to_string());
                let rows_per_strip = image
                    .rows_per_strip()
                    .map_or_else(|| "null".into(), |value| value.to_string());
                format!(
                    concat!(
                        "{{\"index\":{},\"role\":\"{}\",\"ifd_offset\":{},",
                        "\"width\":{},\"height\":{},\"bands\":{},\"dtype\":\"{}\",",
                        "\"sample_type\":\"{}\",",
                        "\"bits_per_sample\":{},\"sample_format\":{},",
                        "\"compression\":{},\"compression_name\":\"{}\",",
                        "\"photometric\":{},\"planar_configuration\":\"{}\",",
                        "\"orientation\":{},\"predictor\":{},\"tiled\":{},",
                        "\"host_read_supported\":{},",
                        "\"tile_width\":{},\"tile_height\":{},\"rows_per_strip\":{},",
                        "\"chunk_count\":{},\"sub_ifd_count\":{}}}"
                    ),
                    image.index(),
                    image.role().name(),
                    image.ifd_offset(),
                    image.width(),
                    image.height(),
                    image.bands(),
                    image.sample_type_name(),
                    image.sample_type_name(),
                    json_u16_array(image.bits_per_sample()),
                    json_u16_array(image.raw_sample_formats()),
                    image.raw_compression(),
                    image.compression().name(),
                    image.raw_photometric(),
                    image.planar_configuration().name(),
                    image.orientation(),
                    image.predictor(),
                    image.is_tiled(),
                    image.host_read_status() == crate::io::SupportStatus::Supported,
                    tile_width,
                    tile_height,
                    rows_per_strip,
                    image.chunk_offsets().len(),
                    image.sub_ifd_offsets().len(),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            concat!(
                "{{\"schema_version\":1,\"backend\":\"native-tiff\",",
                "\"path\":\"{}\",\"byte_order\":\"{}\",\"bigtiff\":{},",
                "\"width\":{},\"height\":{},\"bands\":{},\"dtype\":\"{}\",",
                "\"sample_type\":\"{}\",",
                "\"transform\":{},\"area_or_point\":{},\"epsg\":{},",
                "\"nodata\":{},\"rpc\":{},\"image_count\":{},",
                "\"chunk_cache\":{{\"capacity_bytes\":{},\"resident_bytes\":{},",
                "\"entries\":{},\"hits\":{},\"misses\":{},\"evictions\":{}}},",
                "\"images\":[{}]}}"
            ),
            json_escape(&info.path().to_string_lossy()),
            info.byte_order().name(),
            info.container() == crate::io::ContainerFormat::BigTiff,
            base.width(),
            base.height(),
            base.bands(),
            base.sample_type_name(),
            base.sample_type_name(),
            transform,
            area_or_point,
            epsg,
            nodata,
            rpc,
            info.images().len(),
            cache.capacity_bytes,
            cache.resident_bytes,
            cache.entries,
            cache.hits,
            cache.misses,
            cache.evictions,
            images,
        )
    }
}

fn source_absolute_path(
    path: &Path,
    leases: &mut WriterVec<crate::MemoryAdmissionLease>,
) -> Result<PathBuf> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let input = path.as_os_str().as_bytes();
    if input.is_empty() {
        return Err(Error::Io(
            "cannot make an empty source path absolute".into(),
        ));
    }
    let mut cwd: WriterVec<u8> = writer_vec(0)?;
    let cwd_len = if path.is_absolute() {
        0
    } else {
        unsafe extern "C" {
            fn getcwd(buffer: *mut std::ffi::c_char, size: usize) -> *mut std::ffi::c_char;
        }
        let mut capacity = 256_usize;
        loop {
            cwd = writer_zeroed(capacity)?;
            // SAFETY: the admitted initialized byte buffer is exclusively held
            // for getcwd's bounded write, including its terminating NUL.
            let result = unsafe { getcwd(cwd.as_mut_ptr().cast(), cwd.len()) };
            if !result.is_null() {
                break cwd
                    .iter()
                    .position(|byte| *byte == 0)
                    .ok_or_else(|| Error::Io("current directory has no terminator".into()))?;
            }
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(34) {
                return Err(Error::Io(format!(
                    "resolve source current directory: {error}"
                )));
            }
            capacity = capacity.checked_mul(2).ok_or_else(|| {
                Error::ResourceLimit("resource limit: current directory extent overflows".into())
            })?;
        }
    };
    let capacity = input
        .len()
        .checked_add(cwd_len)
        .and_then(|n| n.checked_add(2))
        .ok_or_else(|| {
            Error::ResourceLimit("resource limit: absolute source path overflows".into())
        })?;
    let mut output = writer_vec(capacity)?;
    if path.is_absolute() {
        output.extend_from_slice(if input.starts_with(b"//") && !input.starts_with(b"///") {
            b"//"
        } else {
            b"/"
        })?;
    } else {
        output.extend_from_slice(&cwd[..cwd_len])?;
    }
    for component in path.components() {
        if matches!(
            component,
            std::path::Component::RootDir | std::path::Component::CurDir
        ) {
            continue;
        }
        if output.last() != Some(&b'/') {
            output.push(b'/')?;
        }
        output.extend_from_slice(component.as_os_str().as_bytes())?;
    }
    if input.ends_with(b"/") && output.last() != Some(&b'/') {
        output.push(b'/')?;
    }
    let bytes = output.into_retained(leases)?;
    Ok(PathBuf::from(std::ffi::OsString::from_vec(bytes)))
}
