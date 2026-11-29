// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! libtiff access to an in-memory TIFF file.
//!
//! The file bytes are read once by the caller. libtiff decodes those same
//! bytes, so the content digest describes exactly what is decoded.

use super::host_memory;
use crate::proj::crs::preparation::{exhausted, HeapStorage, Joined, Preparation};
use crate::{Error, Result};
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Mutex;

type Handle = *mut c_void;

unsafe extern "C" {
    fn vsnprintf(
        buffer: *mut c_char,
        size: usize,
        format: *const c_char,
        arguments: *mut c_void,
    ) -> c_int;
}

#[link(name = "tiff")]
unsafe extern "C" {
    fn TIFFGetVersion() -> *const c_char;
    fn TIFFOpenOptionsAlloc() -> *mut c_void;
    fn TIFFOpenOptionsFree(options: *mut c_void);
    fn TIFFOpenOptionsSetMaxSingleMemAlloc(options: *mut c_void, bytes: isize);
    fn TIFFOpenOptionsSetErrorHandlerExtR(
        options: *mut c_void,
        handler: ErrorHandler,
        user_data: *mut c_void,
    );
    fn TIFFOpenOptionsSetWarningHandlerExtR(
        options: *mut c_void,
        handler: ErrorHandler,
        user_data: *mut c_void,
    );
    fn TIFFClientOpenExt(
        name: *const c_char,
        mode: *const c_char,
        handle: Handle,
        read: ReadWriteProc,
        write: ReadWriteProc,
        seek: SeekProc,
        close: CloseProc,
        size: SizeProc,
        map: MapProc,
        unmap: UnmapProc,
        options: *mut c_void,
    ) -> *mut c_void;
    fn TIFFClose(tiff: *mut c_void);
    fn TIFFNumberOfDirectories(tiff: *mut c_void) -> u32;
    fn TIFFSetDirectory(tiff: *mut c_void, directory: u32) -> c_int;
    fn TIFFGetField(tiff: *mut c_void, tag: u32, ...) -> c_int;
    fn TIFFGetFieldDefaulted(tiff: *mut c_void, tag: u32, ...) -> c_int;
    fn TIFFFieldWithTag(tiff: *mut c_void, tag: u32) -> *const c_void;
    fn TIFFFieldPassCount(field: *const c_void) -> c_int;
    fn TIFFFieldReadCount(field: *const c_void) -> c_int;
    fn TIFFFieldDataType(field: *const c_void) -> c_int;
    fn TIFFFieldSetGetSize(field: *const c_void) -> c_int;
    fn TIFFIsTiled(tiff: *mut c_void) -> c_int;
    fn TIFFTileSize(tiff: *mut c_void) -> isize;
    fn TIFFStripSize(tiff: *mut c_void) -> isize;
    fn TIFFComputeTile(tiff: *mut c_void, x: u32, y: u32, z: u32, sample: u16) -> u32;
    fn TIFFComputeStrip(tiff: *mut c_void, row: u32, sample: u16) -> u32;
    fn TIFFReadEncodedTile(tiff: *mut c_void, tile: u32, buffer: *mut c_void, size: isize)
        -> isize;
    fn TIFFReadEncodedStrip(
        tiff: *mut c_void,
        strip: u32,
        buffer: *mut c_void,
        size: isize,
    ) -> isize;
}

type ErrorHandler = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_char,
    *const c_char,
    *mut c_void,
) -> c_int;
type ReadWriteProc = unsafe extern "C" fn(Handle, *mut c_void, isize) -> isize;
type SeekProc = unsafe extern "C" fn(Handle, u64, c_int) -> u64;
type CloseProc = unsafe extern "C" fn(Handle) -> c_int;
type SizeProc = unsafe extern "C" fn(Handle) -> u64;
type MapProc = unsafe extern "C" fn(Handle, *mut *mut c_void, *mut u64) -> c_int;
type UnmapProc = unsafe extern "C" fn(Handle, *mut c_void, u64);

const TIFF_VARIABLE2: c_int = -3;
const TIFF_ASCII: c_int = 2;
const TIFF_SHORT: c_int = 3;
const TIFF_DOUBLE: c_int = 12;

pub(super) const IMAGE_WIDTH: u32 = 256;
pub(super) const IMAGE_LENGTH: u32 = 257;
pub(super) const BITS_PER_SAMPLE: u32 = 258;
pub(super) const SAMPLES_PER_PIXEL: u32 = 277;
pub(super) const SUBFILE_TYPE: u32 = 254;
pub(super) const PLANAR_CONFIG: u32 = 284;
pub(super) const SAMPLE_FORMAT: u32 = 339;
pub(super) const TILE_WIDTH: u32 = 322;
pub(super) const TILE_LENGTH: u32 = 323;
pub(super) const ROWS_PER_STRIP: u32 = 278;
pub(super) const MODEL_PIXEL_SCALE: u32 = 33550;
pub(super) const MODEL_TIEPOINT: u32 = 33922;
pub(super) const MODEL_TRANSFORMATION: u32 = 34264;
pub(super) const GEO_KEY_DIRECTORY: u32 = 34735;
pub(super) const GDAL_METADATA: u32 = 42112;
pub(super) const GDAL_NODATA: u32 = 42113;

const PLANAR_SEPARATE: u16 = 2;
const SEEK_SET: c_int = 0;
const SEEK_CUR: c_int = 1;
const SEEK_END: c_int = 2;
const MAXIMUM_LIBTIFF_ALLOCATION: isize = 256 << 20;

struct Footprint(Option<usize>);

impl std::fmt::Display for Footprint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(bytes) => write!(formatter, "{bytes}"),
            None => formatter.write_str("more than addressable"),
        }
    }
}

struct Source<'a> {
    bytes: &'a [u8],
    position: u64,
}

unsafe extern "C" fn read(handle: Handle, buffer: *mut c_void, size: isize) -> isize {
    let source = &mut *(handle as *mut Source<'_>);
    let start = (source.position as usize).min(source.bytes.len());
    let count = (size.max(0) as usize).min(source.bytes.len() - start);
    ptr::copy_nonoverlapping(source.bytes.as_ptr().add(start), buffer.cast(), count);
    source.position = (start + count) as u64;
    count as isize
}

unsafe extern "C" fn write(_: Handle, _: *mut c_void, _: isize) -> isize {
    -1
}

unsafe extern "C" fn seek(handle: Handle, offset: u64, whence: c_int) -> u64 {
    let source = &mut *(handle as *mut Source<'_>);
    let base = match whence {
        SEEK_SET => 0,
        SEEK_CUR => source.position,
        SEEK_END => source.bytes.len() as u64,
        _ => return u64::MAX,
    };
    match base.checked_add(offset) {
        Some(position) => {
            source.position = position;
            position
        }
        None => u64::MAX,
    }
}

unsafe extern "C" fn close(_: Handle) -> c_int {
    0
}

unsafe extern "C" fn size(handle: Handle) -> u64 {
    let source = &*(handle as *const Source<'_>);
    source.bytes.len() as u64
}

unsafe extern "C" fn map(_: Handle, _: *mut *mut c_void, _: *mut u64) -> c_int {
    0
}

unsafe extern "C" fn unmap(_: Handle, _: *mut c_void, _: u64) {}

struct Errors<'a> {
    messages: Vec<String>,
    exhausted: bool,
    budget: &'a Preparation,
}

unsafe extern "C" fn record_error(
    _: *mut c_void,
    user_data: *mut c_void,
    module: *const c_char,
    format: *const c_char,
    arguments: *mut c_void,
) -> c_int {
    let mut message = [0 as c_char; 512];
    // On x86_64 and aarch64 Linux a va_list parameter arrives as a pointer,
    // so it can be forwarded once to vsnprintf.
    let detail = if format.is_null()
        || vsnprintf(message.as_mut_ptr(), message.len(), format, arguments) < 0
    {
        format
    } else {
        message.as_ptr()
    };
    if let Ok(mut errors) = (*(user_data as *const Mutex<Errors<'_>>)).lock() {
        let budget = errors.budget;
        let result = (|| {
            let module = budget.c_text(module)?;
            let detail = budget.c_text(detail)?;
            let message = budget.format(format_args!("{module}: {detail}"))?;
            budget.push(&mut errors.messages, message)
        })();
        errors.exhausted |= result.is_err();
    }
    1
}

unsafe extern "C" fn ignore_warning(
    _: *mut c_void,
    _: *mut c_void,
    _: *const c_char,
    _: *const c_char,
    _: *mut c_void,
) -> c_int {
    1
}

pub(super) fn libtiff_version(budget: &Preparation) -> Result<String> {
    budget.scoped(|| {
        let banner = unsafe { budget.c_text(TIFFGetVersion())? };
        budget.string(
            banner
                .split_whitespace()
                .find(|word| word.chars().next().is_some_and(|c| c.is_ascii_digit()))
                .unwrap_or_default()
                .trim_end_matches(|c: char| !c.is_ascii_digit()),
        )
    })
}

pub(super) struct TiffFile<'a> {
    tiff: *mut c_void,
    options: *mut c_void,
    _source: Box<Source<'a>>,
    errors: Box<Mutex<Errors<'a>>>,
    budget: &'a Preparation,
    name: String,
}

impl Drop for TiffFile<'_> {
    fn drop(&mut self) {
        unsafe {
            TIFFClose(self.tiff);
            TIFFOpenOptionsFree(self.options);
        }
    }
}

impl<'a> TiffFile<'a> {
    pub(super) fn open(bytes: &'a [u8], name: &str, budget: &'a Preparation) -> Result<Self> {
        let mut source = budget.boxed(Source { bytes, position: 0 })?;
        let errors = budget.boxed(Mutex::new(Errors {
            messages: Vec::new(),
            exhausted: false,
            budget,
        }))?;
        let c_name = budget.c_string(name, "grid name")?;
        let owned_name = budget.string(name)?;
        let options = unsafe { TIFFOpenOptionsAlloc() };
        if options.is_null() {
            return Err(budget.error(
                Error::Io,
                format_args!("libtiff could not allocate open options"),
            ));
        }
        let tiff = unsafe {
            TIFFOpenOptionsSetMaxSingleMemAlloc(options, MAXIMUM_LIBTIFF_ALLOCATION);
            let user_data = &*errors as *const Mutex<Errors<'_>> as *mut c_void;
            TIFFOpenOptionsSetErrorHandlerExtR(options, record_error, user_data);
            TIFFOpenOptionsSetWarningHandlerExtR(options, ignore_warning, ptr::null_mut());
            TIFFClientOpenExt(
                c_name.as_ptr(),
                c"rm".as_ptr(),
                &mut *source as *mut Source<'_> as Handle,
                read,
                write,
                seek,
                close,
                size,
                map,
                unmap,
                options,
            )
        };
        let exhausted = errors
            .lock()
            .map(|errors| errors.exhausted)
            .unwrap_or(false);
        if tiff.is_null() || exhausted {
            unsafe {
                if !tiff.is_null() {
                    TIFFClose(tiff);
                }
                TIFFOpenOptionsFree(options);
            }
            if exhausted {
                return Err(crate::proj::crs::preparation::exhausted());
            }
            let errors = errors
                .lock()
                .map_err(|_| budget.error(Error::Io, format_args!("TIFF error lock poisoned")))?;
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "grid {name} is not a readable TIFF file: {}",
                    Joined(&errors.messages, "; ")
                ),
            ));
        }
        Ok(Self {
            tiff,
            options,
            _source: source,
            errors,
            name: owned_name,
            budget,
        })
    }

    pub(super) fn check(&self) -> Result<()> {
        let errors = self.errors.lock().map_err(|_| {
            self.budget
                .error(Error::Io, format_args!("TIFF error lock poisoned"))
        })?;
        if errors.exhausted {
            Err(exhausted())
        } else {
            Ok(())
        }
    }

    pub(super) fn failure(&self, what: impl std::fmt::Display) -> Error {
        if let Err(error) = self.check() {
            return error;
        }
        let Ok(errors) = self.errors.lock() else {
            return self
                .budget
                .error(Error::Io, format_args!("TIFF error lock poisoned"));
        };
        self.budget.error(
            Error::Unsupported,
            format_args!(
                "grid {}: {what}: {}",
                self.name,
                Joined(&errors.messages, "; ")
            ),
        )
    }

    pub(super) fn directory_count(&self) -> Result<u32> {
        let count = unsafe { TIFFNumberOfDirectories(self.tiff) };
        self.check()?;
        Ok(count)
    }

    pub(super) fn set_directory(&mut self, directory: u32) -> Result<()> {
        if unsafe { TIFFSetDirectory(self.tiff, directory) } != 1 {
            return Err(self.failure(format_args!("could not read directory {directory}")));
        }
        self.check()
    }

    pub(super) fn u16_field(&self, tag: u32) -> Result<Option<u16>> {
        let mut value = 0u16;
        let found = unsafe { TIFFGetFieldDefaulted(self.tiff, tag, &mut value as *mut u16) } == 1;
        self.check()?;
        Ok(found.then_some(value))
    }

    pub(super) fn u32_field(&self, tag: u32) -> Result<Option<u32>> {
        let mut value = 0u32;
        let found = unsafe { TIFFGetFieldDefaulted(self.tiff, tag, &mut value as *mut u32) } == 1;
        self.check()?;
        Ok(found.then_some(value))
    }

    /// The registration of a tag, which sets the calling convention and the
    /// storage type of its value. PROJ's tag extender registers the GeoTIFF
    /// and GDAL tags process-wide; without it libtiff registers a tag that a
    /// file contains as anonymous, with the file's field type and a 32-bit
    /// count. `None` when the tag is neither registered nor in the file.
    fn field(&self, tag: u32) -> Result<Option<*const c_void>> {
        let field = unsafe { TIFFFieldWithTag(self.tiff, tag) };
        self.check()?;
        Ok((!field.is_null()).then_some(field))
    }

    fn malformed(&self, tag: u32, reason: impl std::fmt::Display) -> Error {
        self.budget.error(
            Error::Unsupported,
            format_args!("grid {}: TIFF tag {tag} {reason}", self.name),
        )
    }

    /// The values of a counted tag, or `None` when the directory does not set
    /// it. The value is viewed only after its storage is shown to hold
    /// `data_type` elements of `T`'s size. A registration without a count,
    /// or a set tag stored with another type or size, is malformed metadata.
    fn counted<T>(&self, field: *const c_void, tag: u32, data_type: c_int) -> Result<Option<&[T]>> {
        if unsafe { TIFFFieldPassCount(field) } == 0 {
            return Err(self.malformed(tag, "has an unsupported registration"));
        }
        let mut data: *const c_void = ptr::null();
        let (found, count) = if unsafe { TIFFFieldReadCount(field) } == TIFF_VARIABLE2 {
            let mut count = 0u32;
            let found = unsafe {
                TIFFGetField(
                    self.tiff,
                    tag,
                    &mut count as *mut u32,
                    &mut data as *mut *const c_void,
                )
            };
            (found, count as usize)
        } else {
            let mut count = 0u16;
            let found = unsafe {
                TIFFGetField(
                    self.tiff,
                    tag,
                    &mut count as *mut u16,
                    &mut data as *mut *const c_void,
                )
            };
            (found, count as usize)
        };
        self.check()?;
        if found != 1 || data.is_null() {
            return Ok(None);
        }
        let stored = unsafe { TIFFFieldDataType(field) };
        let size = unsafe { TIFFFieldSetGetSize(field) };
        if stored != data_type || usize::try_from(size) != Ok(size_of::<T>()) {
            return Err(self.malformed(
                tag,
                format_args!("has TIFF type {stored}; the grid reader requires type {data_type}"),
            ));
        }
        Ok(Some(unsafe {
            std::slice::from_raw_parts(data.cast(), count)
        }))
    }

    fn numbers<T: Clone + HeapStorage>(
        &self,
        tag: u32,
        data_type: c_int,
    ) -> Result<Option<Vec<T>>> {
        let Some(field) = self.field(tag)? else {
            return Ok(None);
        };
        self.counted(field, tag, data_type)?
            .map(|values| self.budget.to_vec(values))
            .transpose()
    }

    pub(super) fn doubles(&self, tag: u32) -> Result<Option<Vec<f64>>> {
        self.numbers(tag, TIFF_DOUBLE)
    }

    pub(super) fn shorts(&self, tag: u32) -> Result<Option<Vec<u16>>> {
        self.numbers(tag, TIFF_SHORT)
    }

    pub(super) fn ascii(&self, tag: u32) -> Result<Option<String>> {
        let Some(field) = self.field(tag)? else {
            return Ok(None);
        };
        if unsafe { TIFFFieldPassCount(field) } != 0 {
            let Some(bytes) = self.counted::<u8>(field, tag, TIFF_ASCII)? else {
                return Ok(None);
            };
            let end = bytes
                .iter()
                .position(|byte| *byte == 0)
                .unwrap_or(bytes.len());
            return self.budget.utf8_text(&bytes[..end]).map(Some);
        }
        if unsafe { TIFFFieldDataType(field) } != TIFF_ASCII {
            return Err(self.malformed(tag, "has an unsupported registration"));
        }
        let mut text: *const c_char = ptr::null();
        let found = unsafe { TIFFGetField(self.tiff, tag, &mut text as *mut *const c_char) };
        self.check()?;
        if found != 1 || text.is_null() {
            return Ok(None);
        }
        unsafe { self.budget.c_text(text) }.map(Some)
    }

    #[cfg(test)]
    pub(super) fn anonymous(&self, tag: u32) -> Result<Option<bool>> {
        unsafe extern "C" {
            fn TIFFFieldIsAnonymous(field: *const c_void) -> c_int;
        }
        Ok(self
            .field(tag)?
            .map(|field| unsafe { TIFFFieldIsAnonymous(field) } != 0))
    }

    /// Admit `footprint` bytes of decoded storage against the preparation's
    /// cap (`Error::ResourceLimit`), then against the host memory available
    /// to the process (`Error::Io`). `None` is a footprint beyond the address
    /// space.
    fn admit(&self, footprint: Option<usize>) -> Result<()> {
        if self.budget.limited() {
            self.budget.check(footprint.ok_or_else(exhausted)?)?;
        }
        let available = host_memory::available_bytes()?;
        if footprint.is_some_and(|bytes| bytes <= available) {
            return Ok(());
        }
        Err(self.budget.error(
            Error::Io,
            format_args!(
                "grid {}: decoded samples need {} bytes; {available} bytes of host memory are available",
                self.name,
                Footprint(footprint)
            ),
        ))
    }

    /// Charged storage for `capacity` values; allocator refusal is a host
    /// memory failure (`Error::Io`).
    fn storage<T>(&self, capacity: usize) -> Result<Vec<T>> {
        let bytes = capacity.checked_mul(size_of::<T>()).ok_or_else(exhausted)?;
        self.budget.retain(bytes)?;
        let mut value = Vec::new();
        if value.try_reserve_exact(capacity).is_err() {
            return Err(self.budget.error(
                Error::Io,
                format_args!(
                    "grid {}: host memory allocation of {bytes} bytes failed",
                    self.name
                ),
            ));
        }
        Ok(value)
    }

    /// Decode the current directory's float32 samples, band by band.
    pub(super) fn float32_bands(
        &mut self,
        columns: u32,
        rows: u32,
        bands: u16,
    ) -> Result<Vec<Vec<f32>>> {
        let separate = self.u16_field(PLANAR_CONFIG)? == Some(PLANAR_SEPARATE);
        let planes = if separate { bands } else { 1 };
        let per_pixel = if separate { 1 } else { usize::from(bands) };
        let tiled = unsafe { TIFFIsTiled(self.tiff) } != 0;
        let (block_columns, block_rows, block_bytes) = if tiled {
            let width = self.u32_field(TILE_WIDTH)?.unwrap_or(0);
            let length = self.u32_field(TILE_LENGTH)?.unwrap_or(0);
            (width, length, unsafe { TIFFTileSize(self.tiff) })
        } else {
            let rows_per_strip = self.u32_field(ROWS_PER_STRIP)?.unwrap_or(rows).min(rows);
            (columns, rows_per_strip, unsafe { TIFFStripSize(self.tiff) })
        };
        self.check()?;
        if block_columns == 0 || block_rows == 0 || block_bytes <= 0 {
            return Err(self.failure("invalid tile or strip geometry"));
        }
        let expected = (block_columns as usize)
            .checked_mul(block_rows as usize)
            .and_then(|value| value.checked_mul(per_pixel * 4))
            .ok_or_else(|| self.failure("block size overflows"))?;
        if (block_bytes as usize) < expected {
            return Err(self.failure("block is smaller than its declared geometry"));
        }
        let band_len = (columns as usize)
            .checked_mul(rows as usize)
            .ok_or_else(|| self.failure("dimensions overflow"))?;
        let block_len = block_bytes as usize / 4 + 1;
        let footprint = (|| {
            band_len
                .checked_mul(usize::from(bands))?
                .checked_add(block_len)?
                .checked_mul(size_of::<f32>())?
                .checked_add(usize::from(bands).checked_mul(size_of::<Vec<f32>>())?)
        })();
        self.admit(footprint)?;
        let mut output = self.storage(usize::from(bands))?;
        for _ in 0..bands {
            let mut band = self.storage(band_len)?;
            band.resize(band_len, 0f32);
            output.push(band);
        }
        let mut block = self.storage(block_len)?;
        block.resize(block_len, 0f32);
        for plane in 0..planes {
            for top in (0..rows).step_by(block_rows as usize) {
                for left in (0..columns).step_by(block_columns as usize) {
                    let index = unsafe {
                        if tiled {
                            TIFFComputeTile(self.tiff, left, top, 0, plane)
                        } else {
                            TIFFComputeStrip(self.tiff, top, plane)
                        }
                    };
                    let read = unsafe {
                        if tiled {
                            TIFFReadEncodedTile(
                                self.tiff,
                                index,
                                block.as_mut_ptr().cast(),
                                block_bytes,
                            )
                        } else {
                            TIFFReadEncodedStrip(
                                self.tiff,
                                index,
                                block.as_mut_ptr().cast(),
                                block_bytes,
                            )
                        }
                    };
                    let block_height = block_rows.min(rows - top);
                    let needed = if tiled { block_rows } else { block_height } as usize
                        * block_columns as usize
                        * per_pixel
                        * 4;
                    if read < 0 || (read as usize) < needed {
                        return Err(self.failure("could not decode a tile or strip"));
                    }
                    let width = block_columns.min(columns - left) as usize;
                    for row in 0..block_height as usize {
                        for column in 0..width {
                            let source = (row * block_columns as usize + column) * per_pixel;
                            let target =
                                (top as usize + row) * columns as usize + left as usize + column;
                            for sample in 0..per_pixel {
                                let band = if separate { usize::from(plane) } else { sample };
                                output[band][target] = block[source + sample];
                            }
                        }
                    }
                }
            }
        }
        self.check()?;
        self.budget.discard(block)?;
        Ok(output)
    }
}
