// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{create_atomic_temp, publish_atomic_result, writer_staging, MAX_IFD_ENTRIES};
use crate::{
    Error, MemoryAdmission, MemoryAdmissionLease, MemoryAdmissionResult, NativeDeviceRaster,
    NativeRaster, NativeSampleType, RasterWriteDriver, RasterWritePlan, RasterWriteProfile,
    RasterWriteReceipt, Result, WriteBandMetadata,
};
use std::cell::RefCell;
use std::fs::File;
use std::mem::{align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

thread_local! {
    static WRITER_ADMISSION: RefCell<Option<ActiveAdmission>> = const { RefCell::new(None) };
    static METADATA_CHARGE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Charges every pageable allocation this thread makes while the scope lives
/// against its remaining bytes, cumulatively and without refund, before the
/// allocation happens; exhaustion is `ResourceLimit`. Dropping the scope
/// restores the enclosing one.
pub(crate) struct MetadataChargeScope(Option<u64>);

impl MetadataChargeScope {
    pub(crate) fn enter(budget_bytes: u64) -> Self {
        Self(METADATA_CHARGE.with(|slot| slot.replace(Some(budget_bytes))))
    }

    pub(crate) fn remaining(&self) -> u64 {
        METADATA_CHARGE.with(|slot| slot.get().unwrap_or(0))
    }
}

impl Drop for MetadataChargeScope {
    fn drop(&mut self) {
        METADATA_CHARGE.with(|slot| slot.set(self.0));
    }
}

pub(crate) fn charge_metadata(bytes: usize) -> Result<()> {
    METADATA_CHARGE.with(|slot| match slot.get() {
        None => Ok(()),
        Some(remaining) => {
            let remaining = remaining.checked_sub(bytes as u64).ok_or_else(|| {
                Error::ResourceLimit("resource limit: source metadata admission exhausted".into())
            })?;
            slot.set(Some(remaining));
            Ok(())
        }
    })
}

struct ActiveAdmission {
    admission: MemoryAdmission,
    spool_bytes: Option<u64>,
    spool_allocated: Option<u64>,
    codec_workspace_reservation_peak: usize,
    codec_stack_record_peak: usize,
    backend_resource_control_peak: usize,
    backend_device_capacity: usize,
    backend_device_peak: usize,
}
pub(crate) fn writer_window(
    width: usize,
    height: usize,
    window: [f64; 4],
) -> Result<super::Window> {
    let image = crate::RasterExtent::new(width, height)?;
    let geometry = crate::normalize_read_geometry(crate::ReadGeometryRequest {
        window,
        image,
        output_shape: None,
        boundless: true,
        fill_value: None,
    })?;
    let [col, row, width, height] = geometry.requested;
    if window.iter().any(|value| value.fract() != 0.) {
        return Err(Error::Unsupported(
            "unsupported meaning: fractional writer window".into(),
        ));
    }
    if col < 0.
        || row < 0.
        || col + width > image.width as f64
        || row + height > image.height as f64
    {
        return Err(Error::InvalidArgument(
            "writer window exceeds destination bounds".into(),
        ));
    }
    if width == 0. || height == 0. {
        return Err(Error::Unsupported(
            "unsupported meaning: empty writer window".into(),
        ));
    }
    super::Window::new(col as usize, row as usize, width as usize, height as usize)
}

/// Binds synchronous writer allocations to the session's shared admission.
/// Nested calls restore the previous binding, including on unwind.
pub(crate) struct AdmissionScope(Option<ActiveAdmission>);

impl AdmissionScope {
    pub(crate) fn enter(admission: &MemoryAdmission) -> Self {
        Self(WRITER_ADMISSION.with(|slot| {
            slot.replace(Some(ActiveAdmission {
                admission: admission.clone(),
                spool_bytes: None,
                spool_allocated: None,
                codec_workspace_reservation_peak: 0,
                codec_stack_record_peak: 0,
                backend_resource_control_peak: 0,
                backend_device_capacity: 0,
                backend_device_peak: 0,
            }))
        }))
    }
}

impl Drop for AdmissionScope {
    fn drop(&mut self) {
        WRITER_ADMISSION.with(|slot| slot.replace(self.0.take()));
    }
}

fn admit(admission: &MemoryAdmission, bytes: usize) -> Result<MemoryAdmissionLease> {
    match admission.try_admit(bytes.max(1), align_of::<u64>())? {
        MemoryAdmissionResult::Acquired(lease) => Ok(lease),
        MemoryAdmissionResult::WouldBlock => Err(Error::ResourceLimit(
            "resource limit: writer host admission exhausted".into(),
        )),
    }
}

fn allocation_lease(bytes: usize) -> Result<Option<MemoryAdmissionLease>> {
    if bytes == 0 {
        return Ok(None);
    }
    charge_metadata(bytes)?;
    WRITER_ADMISSION.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|a| admit(&a.admission, bytes))
            .transpose()
    })
}

pub(crate) fn writer_workspace(bytes: usize) -> Result<Option<MemoryAdmissionLease>> {
    allocation_lease(bytes)
}

/// Reserve remaining host capacity before delegating bounded foreign
/// preparation. The delegate reports its retained requested storage; opaque
/// foreign allocation remains unknown. Zero capacity denotes an unbounded call
/// only when no admission is active. Capacity reservation is separate from the
/// delegate's reported requested-storage peak.
pub(crate) fn writer_prepare<T>(
    prepare: impl FnOnce(usize, &mut usize, &mut usize) -> Result<T>,
) -> Result<(T, Option<MemoryAdmissionLease>)> {
    let mut lease = WRITER_ADMISSION.with(|slot| {
        let active = slot.borrow();
        active
            .as_ref()
            .map(|active| {
                let info = active.admission.info()?;
                let remaining = info.capacity_bytes - info.current_bytes;
                if remaining == 0 {
                    return Err(Error::ResourceLimit(
                        "host preparation capacity exhausted".into(),
                    ));
                }
                match active.admission.try_reserve(remaining, align_of::<u64>())? {
                    MemoryAdmissionResult::Acquired(lease) => Ok(lease),
                    MemoryAdmissionResult::WouldBlock => Err(Error::ResourceLimit(
                        "host preparation capacity is reserved".into(),
                    )),
                }
            })
            .transpose()
    })?;
    let (mut retained, mut peak) = (0, 0);
    let result = prepare(
        lease.as_ref().map_or(0, MemoryAdmissionLease::bytes),
        &mut retained,
        &mut peak,
    );
    if let Some(reservation) = lease.as_mut() {
        let retained = if result.is_ok() { retained } else { 0 };
        let peak = if result.is_ok() {
            peak
        } else {
            peak.min(reservation.bytes())
        };
        reservation.finish_preparation(retained, peak)?;
        if retained == 0 {
            lease = None;
        }
    }
    result.map(|value| (value, lease))
}

#[cfg(feature = "cuda")]
pub(super) fn writer_resource_records() -> Result<usize> {
    WRITER_ADMISSION.with(|slot| {
        slot.borrow()
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidArgument("encoder requires a writer admission scope".into())
            })?
            .admission
            .info()
            .map(|info| info.record_capacity)
    })
}

#[cfg(feature = "cuda")]
pub(super) fn writer_backend_resource(
    controls: usize,
    info: crate::MemoryResourceInfo,
) -> Result<()> {
    let capacity = usize::try_from(info.hard_capacity_bytes)
        .map_err(|_| Error::ResourceLimit("encoder device capacity overflows".into()))?;
    let peak = usize::try_from(info.peak_bytes)
        .map_err(|_| Error::ResourceLimit("encoder device high water overflows".into()))?;
    WRITER_ADMISSION.with(|slot| {
        if let Some(active) = slot.borrow_mut().as_mut() {
            active.backend_resource_control_peak =
                active.backend_resource_control_peak.max(controls);
            active.backend_device_capacity = active.backend_device_capacity.max(capacity);
            active.backend_device_peak = active.backend_device_peak.max(peak);
        }
    });
    Ok(())
}

pub(super) fn writer_codec_workspace(bytes: usize) -> Result<Option<MemoryAdmissionLease>> {
    let lease = allocation_lease(bytes)?;
    WRITER_ADMISSION.with(|slot| {
        if let Some(active) = slot.borrow_mut().as_mut() {
            active.codec_workspace_reservation_peak =
                active.codec_workspace_reservation_peak.max(bytes);
        }
    });
    Ok(lease)
}

pub(super) fn writer_codec_stack_record(bytes: usize) -> Result<Option<MemoryAdmissionLease>> {
    let lease = allocation_lease(bytes)?;
    WRITER_ADMISSION.with(|slot| {
        if let Some(active) = slot.borrow_mut().as_mut() {
            active.codec_stack_record_peak = active.codec_stack_record_peak.max(bytes);
        }
    });
    Ok(lease)
}

pub(crate) fn writer_path(path: &Path) -> Result<(PathBuf, Option<MemoryAdmissionLease>)> {
    writer_path_suffix(path, "")
}

// Linux openat flags; O_PATH retains lookup authority without requiring directory reads.
const O_PATH: i32 = 0o10000000;
// AArch64 retains the ARM compatibility assignments for these two bits.
#[cfg(target_arch = "aarch64")]
const O_DIRECTORY: i32 = 0o40000;
#[cfg(not(target_arch = "aarch64"))]
const O_DIRECTORY: i32 = 0o200000;
#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW: i32 = 0o100000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW: i32 = 0o400000;
const O_CLOEXEC: i32 = 0o2000000;

extern "C" {
    fn openat(directory: i32, path: *const std::ffi::c_char, flags: i32, ...) -> i32;
    fn renameat(
        source_directory: i32,
        source: *const std::ffi::c_char,
        target_directory: i32,
        target: *const std::ffi::c_char,
    ) -> i32;
}

fn directory_fd(directory: Option<&File>) -> i32 {
    directory.map_or(-100, AsRawFd::as_raw_fd)
}

fn writer_c_path(path: &Path) -> Result<WriterVec<u8>> {
    let bytes = path.as_os_str().as_bytes();
    if bytes.contains(&0) {
        return Err(Error::Io("writer path contains NUL".into()));
    }
    let capacity = bytes.len().checked_add(1).ok_or_else(|| {
        Error::ResourceLimit("resource limit: writer path extent overflows".into())
    })?;
    let mut result = writer_vec(capacity)?;
    result.extend_from_slice(bytes)?;
    result.push(0)?;
    Ok(result)
}

pub(super) fn open_writer_directory(
    directory: Option<&File>,
    path: &Path,
    flags: i32,
) -> Result<File> {
    let name = writer_c_path(path)?;
    // SAFETY: name is NUL-terminated; the borrowed directory remains open through the call.
    let fd = unsafe {
        openat(
            directory_fd(directory),
            name.as_ptr().cast(),
            flags | O_DIRECTORY | O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(Error::Io(format!(
            "open writer directory {}: {}",
            path.display(),
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: openat returned a new owned descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn check_writer_companion(directory: Option<&File>, path: &Path) -> Result<()> {
    let name = writer_c_path(path)?;
    // SAFETY: name is NUL-terminated; directory is borrowed for the entire call.
    let fd = unsafe {
        openat(
            directory_fd(directory),
            name.as_ptr().cast(),
            O_PATH | O_NOFOLLOW | O_CLOEXEC,
        )
    };
    if fd >= 0 {
        // SAFETY: openat returned a new owned descriptor, released before refusal.
        drop(unsafe { File::from_raw_fd(fd) });
        return Err(Error::Unsupported(
            "missing capability: existing external mask companion".into(),
        ));
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::NotFound {
        Ok(())
    } else {
        Err(Error::Io(format!("inspect writer companion: {error}")))
    }
}

pub(super) fn rename_writer_output(
    source: &Path,
    directory: Option<&File>,
    target: &Path,
) -> Result<()> {
    let source_name = writer_c_path(source)?;
    let target_name = writer_c_path(target)?;
    // SAFETY: both names are NUL-terminated and directory stays open through renameat.
    if unsafe {
        renameat(
            directory_fd(None),
            source_name.as_ptr().cast(),
            directory_fd(directory),
            target_name.as_ptr().cast(),
        )
    } != 0
    {
        return Err(Error::Io(format!(
            "atomically publish {} as {}: {}",
            source.display(),
            target.display(),
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

pub(crate) fn writer_path_suffix(
    path: &Path,
    suffix: &str,
) -> Result<(PathBuf, Option<MemoryAdmissionLease>)> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let bytes = path.as_os_str().as_bytes();
    let capacity = bytes.len().checked_add(suffix.len()).ok_or_else(|| {
        Error::ResourceLimit("resource limit: writer path extent overflows".into())
    })?;
    let mut allocation = writer_vec(capacity)?;
    allocation.extend_from_slice(bytes)?;
    allocation.extend_from_slice(suffix.as_bytes())?;
    let WriterVec { values, _lease } = allocation;
    Ok((PathBuf::from(std::ffi::OsString::from_vec(values)), _lease))
}

#[cfg(test)]
pub(super) fn with_writer_admission<T>(admission: &MemoryAdmission, body: impl FnOnce() -> T) -> T {
    let _scope = AdmissionScope::enter(admission);
    body()
}

/// Pageable storage charged before allocation within a writer admission scope.
/// Outside that scope allocation remains fallible without a budget charge.
/// Reallocation keeps both old and new capacities charged until the move ends.
/// Allocator bookkeeping and foreign codec-private allocation are excluded.
pub(crate) struct WriterVec<T> {
    values: Vec<T>,
    _lease: Option<MemoryAdmissionLease>,
}

impl<T: std::fmt::Debug> std::fmt::Debug for WriterVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.values.fmt(f)
    }
}
impl<T: PartialEq> PartialEq for WriterVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}
impl<T: Eq> Eq for WriterVec<T> {}

impl<T: PartialEq> PartialEq<Vec<T>> for WriterVec<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.values == *other
    }
}
impl<T> Deref for WriterVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.values
    }
}
impl<T> DerefMut for WriterVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}
impl<'a, T> IntoIterator for &'a WriterVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub(crate) struct WriterIntoIter<T> {
    values: std::vec::IntoIter<T>,
    _lease: Option<MemoryAdmissionLease>,
}
impl<T> Iterator for WriterIntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        self.values.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.values.size_hint()
    }
}
impl<T> IntoIterator for WriterVec<T> {
    type Item = T;
    type IntoIter = WriterIntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        WriterIntoIter {
            values: self.values.into_iter(),
            _lease: self._lease,
        }
    }
}

pub(crate) fn writer_vec<T>(capacity: usize) -> Result<WriterVec<T>> {
    let bytes = capacity.checked_mul(size_of::<T>()).ok_or_else(|| {
        Error::ResourceLimit("resource limit: writer allocation extent overflows".into())
    })?;
    let lease = allocation_lease(bytes)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| Error::ResourceLimit("resource limit: writer allocation failed".into()))?;
    if size_of::<T>() != 0 && values.capacity() != capacity {
        return Err(Error::ResourceLimit(
            "resource limit: writer allocation exceeds admitted capacity".into(),
        ));
    }
    Ok(WriterVec {
        values,
        _lease: lease,
    })
}

pub(crate) fn writer_repeat<T: Clone>(value: T, count: usize) -> Result<WriterVec<T>> {
    let mut result = writer_vec(count)?;
    result.values.resize(count, value);
    Ok(result)
}

pub(crate) fn writer_zeroed<T: Default + Clone>(count: usize) -> Result<WriterVec<T>> {
    writer_repeat(T::default(), count)
}

pub(crate) fn writer_copy<T: Clone>(source: &[T]) -> Result<WriterVec<T>> {
    let mut result = writer_vec(source.len())?;
    result.values.extend_from_slice(source);
    Ok(result)
}

impl<T> WriterVec<T> {
    #[cfg(feature = "cuda")]
    pub(crate) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    pub(crate) fn retain(&mut self, keep: impl FnMut(&T) -> bool) {
        self.values.retain(keep);
    }

    pub(crate) fn empty() -> Self {
        Self {
            values: Vec::new(),
            _lease: None,
        }
    }

    pub(crate) fn has_lease(&self) -> bool {
        self._lease.is_some()
    }
    pub(crate) fn into_parts(self) -> (Vec<T>, Option<MemoryAdmissionLease>) {
        (self.values, self._lease)
    }

    pub(crate) fn reserve_for(&mut self, additional: usize) -> Result<()> {
        let needed = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| Error::ResourceLimit("writer allocation extent overflows".into()))?;
        self.reserve_to(needed)
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn truncate(&mut self, length: usize) {
        self.values.truncate(length);
    }

    pub(crate) fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    pub(crate) fn remove(&mut self, index: usize) -> T {
        self.values.remove(index)
    }

    pub(crate) fn append(&mut self, other: &mut Self) -> Result<()> {
        let needed = self
            .len()
            .checked_add(other.len())
            .ok_or_else(|| Error::ResourceLimit("writer vector extent overflows".into()))?;
        self.reserve_to(needed)?;
        self.values.append(&mut other.values);
        Ok(())
    }
    pub(crate) fn into_retained(
        self,
        retained: &mut WriterVec<MemoryAdmissionLease>,
    ) -> Result<Vec<T>> {
        let Self { values, _lease } = self;
        if let Some(lease) = _lease {
            retained.push(lease)?;
        }
        Ok(values)
    }
    fn reserve_to(&mut self, needed: usize) -> Result<()> {
        if needed <= self.values.capacity() {
            return Ok(());
        }
        let capacity = self
            .values
            .capacity()
            .checked_mul(2)
            .unwrap_or(needed)
            .max(needed);
        let mut replacement = writer_vec(capacity)?;
        replacement.values.append(&mut self.values);
        *self = replacement;
        Ok(())
    }
    pub(crate) fn push(&mut self, value: T) -> Result<()> {
        let needed = self
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("writer vector extent overflows".into()))?;
        self.reserve_to(needed)?;
        self.values.push(value);
        Ok(())
    }
    pub(crate) fn extend_from_slice(&mut self, values: &[T]) -> Result<()>
    where
        T: Clone,
    {
        let needed = self
            .len()
            .checked_add(values.len())
            .ok_or_else(|| Error::ResourceLimit("writer vector extent overflows".into()))?;
        self.reserve_to(needed)?;
        self.values.extend_from_slice(values);
        Ok(())
    }
    pub(super) fn capacity_bytes(&self) -> usize {
        self.values.capacity() * size_of::<T>()
    }
}

pub(crate) struct GuardedString {
    value: String,
    lease: Option<MemoryAdmissionLease>,
}

impl Deref for GuardedString {
    type Target = str;
    fn deref(&self) -> &str {
        &self.value
    }
}

impl std::fmt::Display for GuardedString {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(formatter)
    }
}

impl GuardedString {
    pub(crate) fn from_bytes(bytes: WriterVec<u8>) -> Result<Self> {
        let (bytes, lease) = bytes.into_parts();
        let value = String::from_utf8(bytes)
            .map_err(|_| Error::Internal("copied UTF-8 metadata became invalid".into()))?;
        Ok(Self { value, lease })
    }
    pub(crate) fn has_lease(&self) -> bool {
        self.lease.is_some()
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.value
    }

    pub(crate) fn make_ascii_lowercase(&mut self) {
        self.value.make_ascii_lowercase();
    }

    pub(crate) fn push_str(&mut self, text: &str) -> Result<()> {
        let needed = self
            .value
            .len()
            .checked_add(text.len())
            .ok_or_else(|| Error::ResourceLimit("writer text extent overflows".into()))?;
        if needed <= self.value.capacity() {
            self.value.push_str(text);
            return Ok(());
        }
        let capacity = self
            .value
            .capacity()
            .checked_mul(2)
            .unwrap_or(needed)
            .max(needed);
        let mut replacement = writer_vec(capacity)?;
        replacement.extend_from_slice(self.value.as_bytes())?;
        replacement.extend_from_slice(text.as_bytes())?;
        let (bytes, lease) = replacement.into_parts();
        let value = String::from_utf8(bytes)
            .map_err(|_| Error::Internal("copied UTF-8 metadata became invalid".into()))?;
        *self = Self { value, lease };
        Ok(())
    }

    pub(crate) fn push(&mut self, value: char) -> Result<()> {
        let mut bytes = [0; 4];
        self.push_str(value.encode_utf8(&mut bytes))
    }
    pub(crate) fn into_parts(self) -> (String, Option<MemoryAdmissionLease>) {
        (self.value, self.lease)
    }

    pub(crate) fn into_retained(
        self,
        retained: &mut WriterVec<MemoryAdmissionLease>,
    ) -> Result<String> {
        let (value, lease) = self.into_parts();
        if let Some(lease) = lease {
            retained.push(lease)?;
        }
        Ok(value)
    }
}

pub(crate) fn writer_text(text: &str) -> Result<GuardedString> {
    let (bytes, lease) = writer_copy(text.as_bytes())?.into_parts();
    let value = String::from_utf8(bytes)
        .map_err(|_| Error::Internal("copied UTF-8 metadata became invalid".into()))?;
    Ok(GuardedString { value, lease })
}

pub(crate) fn writer_json_into(
    bytes: &mut WriterVec<u8>,
    value: &impl serde::Serialize,
) -> Result<()> {
    struct Output<'a> {
        bytes: &'a mut WriterVec<u8>,
        error: Option<Error>,
    }
    impl std::io::Write for Output<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            match self.bytes.extend_from_slice(bytes) {
                Ok(()) => Ok(bytes.len()),
                Err(error) => {
                    self.error = Some(error);
                    Err(std::io::Error::other("JSON admission exhausted"))
                }
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut output = Output { bytes, error: None };
    let result = serde_json::to_writer(&mut output, value);
    match result {
        Ok(()) => Ok(()),
        Err(error) => Err(output
            .error
            .unwrap_or_else(|| Error::Internal(error.to_string()))),
    }
}

pub(crate) fn writer_format(arguments: std::fmt::Arguments<'_>) -> Result<WriterVec<u8>> {
    struct Text {
        bytes: WriterVec<u8>,
        error: Option<Error>,
    }
    impl std::fmt::Write for Text {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            match self.bytes.extend_from_slice(text.as_bytes()) {
                Ok(()) => Ok(()),
                Err(error) => {
                    self.error = Some(error);
                    Err(std::fmt::Error)
                }
            }
        }
    }
    let mut text = Text {
        bytes: writer_vec(0)?,
        error: None,
    };
    if std::fmt::write(&mut text, arguments).is_err() {
        return Err(text
            .error
            .unwrap_or_else(|| Error::Internal("writer numeric formatting failed".into())));
    }
    Ok(text.bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionState {
    Open,
    Failed,
    Aborted,
    Published,
}

/// Shared host admission high water and private disk use. Admission counts
/// borrowed backing and workspace reservations; it is not process RSS or
/// isolation from foreign-library private workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasterWriteBudget {
    pub resource_capacity_bytes: usize,
    pub resource_record_capacity: usize,
    /// Shared gate control storage, separate from its admitted working bytes;
    /// excludes the standard library's private Arc allocation header.
    pub admission_control_known_bytes: usize,
    pub admission_peak_bytes: usize,
    pub codec_workspace_reservation_peak_bytes: usize,
    pub codec_stack_record_peak_bytes: usize,
    /// Known native resource/record and Rust-inner payload admitted before construction.
    pub backend_resource_control_peak_bytes: usize,
    /// Managed device allocation limit; CUDA pool backing and codec internals are opaque.
    pub backend_device_capacity_bytes: usize,
    pub backend_device_peak_bytes: usize,
    pub borrowed_host_backing_peak_bytes: usize,
    pub borrowed_device_backing_peak_bytes: usize,
    pub sample_disk_bytes: u64,
    pub sample_allocated_bytes: u64,
    pub mask_disk_bytes: u64,
    pub mask_allocated_bytes: u64,
    /// Known control reservation admitted before the two mask resources are created.
    pub mask_resource_control_peak_bytes: usize,
    /// Managed device-resource limit; CUDA pool pages remain opaque.
    pub mask_device_capacity_bytes: usize,
    /// Original registered pinned allocation, distinct from active download span.
    pub mask_pinned_capacity_bytes: usize,
    pub output_disk_bytes: Option<u64>,
    pub output_allocated_bytes: Option<u64>,
    pub encoded_spool_bytes: Option<u64>,
    pub encoded_spool_allocated_bytes: Option<u64>,
}

pub(crate) fn copy_profile_values(
    profile: &RasterWriteProfile,
    leases: &mut WriterVec<MemoryAdmissionLease>,
) -> Result<RasterWriteProfile> {
    let mut bands = writer_vec(profile.bands.len())?;
    for band in &profile.bands {
        bands.push(WriteBandMetadata {
            color_interpretation: band.color_interpretation,
            extra_sample: band.extra_sample,
            scale: band.scale,
            offset: band.offset,
            description: band
                .description
                .as_deref()
                .map(|value| writer_text(value)?.into_retained(leases))
                .transpose()?,
            unit: band
                .unit
                .as_deref()
                .map(|value| writer_text(value)?.into_retained(leases))
                .transpose()?,
        })?;
    }
    let bands = bands.into_retained(leases)?;
    let metadata = profile
        .metadata
        .as_ref()
        .map(|catalog| crate::io::catalog::GuardedCatalog::copy(catalog)?.finish(leases))
        .transpose()?;
    let overview_factors = writer_copy(&profile.overview_factors)?.into_retained(leases)?;
    let profile = RasterWriteProfile {
        driver: profile.driver,
        width: profile.width,
        height: profile.height,
        sample_type: profile.sample_type,
        bands,
        transform: profile.transform,
        crs: profile
            .crs
            .as_ref()
            .map(|crs| crs.scoped_clone(leases))
            .transpose()?,
        pixel_interpretation: profile.pixel_interpretation,
        nodata: profile.nodata,
        rpc: profile.rpc.clone(),
        metadata,
        compression: profile.compression,
        block_layout: profile.block_layout,
        tiff_variant: profile.tiff_variant,
        overview_factors,
        overview_resampling: profile.overview_resampling,
    };
    Ok(profile)
}

struct PrivateOutput {
    file: Option<File>,
    path: Option<PathBuf>,
    _path_lease: Option<MemoryAdmissionLease>,
    _directory: File,
}
impl PrivateOutput {
    fn new(target: &Path, directory: Option<&File>) -> Result<Self> {
        target
            .file_name()
            .ok_or_else(|| Error::InvalidArgument("output path must name a file".into()))?;
        let parent = target
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let directory = open_writer_directory(directory, parent, O_PATH)?;
        let alias = writer_format(format_args!("/proc/self/fd/{}", directory.as_raw_fd()))?;
        let alias = Path::new(std::ffi::OsStr::from_bytes(&alias));
        let original = directory
            .metadata()
            .map_err(|error| Error::Io(format!("inspect writer directory: {error}")))?;
        let resolved = std::fs::metadata(alias).map_err(|error| {
            Error::Unsupported(format!(
                "writer directory descriptor alias unavailable: {error}"
            ))
        })?;
        if original.dev() != resolved.dev() || original.ino() != resolved.ino() {
            return Err(Error::Unsupported(
                "writer directory descriptor alias does not identify its directory".into(),
            ));
        }
        let target = writer_format(format_args!("{}/output", alias.display()))?;
        let (path, file, lease) =
            create_atomic_temp(Path::new(std::ffi::OsStr::from_bytes(&target)))?;
        Ok(Self {
            file: Some(file),
            path: Some(path),
            _path_lease: lease,
            _directory: directory,
        })
    }
}
impl Drop for PrivateOutput {
    fn drop(&mut self) {
        drop(self.file.take());
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

enum HostStagingFailure {
    Preflight(Error),
    Execution(Error),
}

impl HostStagingFailure {
    fn into_error(self) -> Error {
        match self {
            Self::Preflight(error) | Self::Execution(error) => error,
        }
    }
}

/// Synchronous creation owner. Source and caller-reported whole
/// backing bytes are borrowed/admitted only during mutation. Release aborts;
/// only close publishes. Terminal errors and receipts remain owned until drop.
pub struct RasterWriteSession {
    plan: RasterWritePlan,
    target: PathBuf,
    directory: Option<File>,
    admission: MemoryAdmission,
    staging: Option<Box<writer_staging::WriterStaging>>,
    mask: Option<Box<super::writer_masks::MaskStaging>>,
    mask_device_to_host_bytes: u64,
    mask_completion_host_waits: u64,
    mask_resource_host_waits: u64,
    sample_file: Option<File>,
    staging_buffer_bytes: usize,
    fill_sample: [u8; 8],
    output: Option<PrivateOutput>,
    state: SessionState,
    terminal_error: Option<Error>,
    call_error: Option<Error>,
    receipt: Option<RasterWriteReceipt>,
    prepared_device: Option<RasterWriteReceipt>,
    pixel_residency: Option<super::WriteSourceResidency>,
    usage: RasterWriteBudget,
    _receipt_path_lease: Option<MemoryAdmissionLease>,
    _base: MemoryAdmissionLease,
}

impl RasterWriteSession {
    /// Query the full mapped CUDA allocation containing an address under the
    /// current context. Missing extent evidence is a typed refusal; this does
    /// not borrow the allocation, switch context, or submit stream work.
    #[cfg(feature = "cuda")]
    pub fn device_backing_bytes(pointer: usize) -> Result<usize> {
        let context = crate::cuda::current_context()?;
        Ok(crate::cuda::device_allocation_facts(context, pointer)?.bytes)
    }

    /// Immutable normalized creation specification retained by the session.
    pub fn profile(&self) -> &RasterWriteProfile {
        &self.plan.profile
    }

    /// Final publication facts, absent until successful close. Abort after
    /// publication preserves this receipt; destruction never publishes.
    pub fn receipt(&self) -> Option<&RasterWriteReceipt> {
        self.receipt.as_ref()
    }

    /// Whether a complete host mutation can still be accepted.
    pub fn is_open(&self) -> bool {
        self.state == SessionState::Open
    }

    /// Shared admission high water and known private disk facts. Admission
    /// includes borrowed backing and codec reservations, not process RSS.
    pub fn budget(&self) -> Result<RasterWriteBudget> {
        let mut usage = self.usage;
        let info = self.admission.info()?;
        usage.admission_peak_bytes = info.peak_bytes;
        usage.resource_capacity_bytes = info.capacity_bytes;
        usage.resource_record_capacity = info.record_capacity;
        usage.admission_control_known_bytes = self.admission.control_bytes()?;
        if let Some(staging) = &self.staging {
            let disk = staging.disk_usage()?;
            usage.sample_disk_bytes = disk.logical_bytes;
            usage.sample_allocated_bytes = disk.allocated_bytes;
        } else if let Some(file) = &self.sample_file {
            let disk = writer_staging::staging_disk_usage(file)?;
            usage.sample_disk_bytes = disk.logical_bytes;
            usage.sample_allocated_bytes = disk.allocated_bytes;
        }
        if let Some(mask) = &self.mask {
            let disk = mask.disk_usage()?;
            usage.mask_disk_bytes = disk.logical_bytes;
            usage.mask_allocated_bytes = disk.allocated_bytes;
        }
        Ok(usage)
    }

    pub(crate) fn automatic_admission(
        profile: &RasterWriteProfile,
        borrowed_bytes: usize,
    ) -> Result<MemoryAdmission> {
        Self::automatic_admission_for_values(profile.overview_factors.len(), borrowed_bytes)
    }

    pub(crate) fn automatic_admission_for_values(
        values: usize,
        borrowed_bytes: usize,
    ) -> Result<MemoryAdmission> {
        let mut file = File::open("/proc/meminfo")
            .map_err(|error| Error::Io(format!("query available host memory: {error}")))?;
        let available = Self::available_host_memory(&mut file)?;
        let capacity = available
            .checked_add(borrowed_bytes)
            .ok_or_else(|| Error::ResourceLimit("host admission extent overflows".into()))?;
        let records = values
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(MAX_IFD_ENTRIES))
            .ok_or_else(|| {
                Error::ResourceLimit("writer admission record extent overflows".into())
            })?;
        MemoryAdmission::try_new(capacity, records)
    }

    fn available_host_memory(mut file: impl std::io::Read) -> Result<usize> {
        let mut line = [0u8; 128];
        let mut length = 0;
        let mut byte = [0u8; 1];
        let available = loop {
            if file
                .read(&mut byte)
                .map_err(|error| Error::Io(format!("query available host memory: {error}")))?
                == 0
            {
                return Err(Error::Io("available host memory is unknown".into()));
            }
            if byte[0] == b'\n' {
                let text = std::str::from_utf8(&line[..length])
                    .map_err(|_| Error::Io("host memory facts are not UTF-8".into()))?;
                let mut words = text.split_ascii_whitespace();
                if words.next() == Some("MemAvailable:") {
                    let value = words
                        .next()
                        .and_then(|word| word.parse::<usize>().ok())
                        .and_then(|n| n.checked_mul(1024))
                        .filter(|_| words.next() == Some("kB"))
                        .ok_or_else(|| Error::Io("available host memory is invalid".into()))?;
                    break value;
                }
                length = 0;
            } else {
                let destination = line.get_mut(length).ok_or_else(|| {
                    Error::Io("host memory fact line exceeds fixed query storage".into())
                })?;
                *destination = byte[0];
                length += 1;
            }
        };
        Ok(available)
    }

    /// Copies primitive profile values and binds relative destinations to the
    /// creation directory, retaining their spelling. No input samples are
    /// borrowed; close initializes every unwritten sample.
    pub fn from_options(
        options: &[super::RasterWriteOption<'_>],
        target: &Path,
        admission: MemoryAdmission,
        buffer_bytes: usize,
    ) -> Result<Self> {
        let _scope = AdmissionScope::enter(&admission);
        let mut leases = writer_vec(0)?;
        let mut crs_leases = writer_vec(0)?;
        let profile = RasterWriteProfile::parse_options(options, &mut leases, &mut crs_leases)?;
        Self::create_retained(profile, target, admission, buffer_bytes, leases, crs_leases)
    }

    pub(super) fn copy_profile(
        profile: &RasterWriteProfile,
        target: &Path,
        admission: MemoryAdmission,
        buffer_bytes: usize,
    ) -> Result<Self> {
        let _scope = AdmissionScope::enter(&admission);
        let mut leases = writer_vec(0)?;
        let profile = copy_profile_values(profile, &mut leases)?;
        Self::create_retained(
            profile,
            target,
            admission,
            buffer_bytes,
            leases,
            writer_vec(0)?,
        )
    }

    /// Adopts an immutable typed profile and binds relative destinations to the
    /// creation directory, retaining their spelling. Admission covers owned
    /// capacities and bounded reusable staging. Creation never publishes.
    pub fn create(
        profile: RasterWriteProfile,
        target: PathBuf,
        admission: MemoryAdmission,
        buffer_bytes: usize,
    ) -> Result<Self> {
        let _scope = AdmissionScope::enter(&admission);
        let bytes = profile
            .bands
            .capacity()
            .checked_mul(size_of::<WriteBandMetadata>())
            .and_then(|n| {
                n.checked_add(
                    profile
                        .overview_factors
                        .capacity()
                        .checked_mul(size_of::<usize>())?,
                )
            })
            .ok_or_else(|| {
                Error::ResourceLimit("writer retained specification extent overflows".into())
            })?;
        let mut crs_leases = writer_vec(0)?;
        let crs_bytes = profile
            .crs
            .as_ref()
            .map_or(Ok(0), |crs| crs.owned_bytes())?;
        if crs_bytes != 0 {
            crs_leases.push(admit(&admission, crs_bytes)?)?;
        }
        let mut leases = writer_vec(0)?;
        if bytes != 0 {
            leases.push(admit(&admission, bytes)?)?;
        }
        struct Creation {
            profile: RasterWriteProfile,
            leases: WriterVec<MemoryAdmissionLease>,
            crs_leases: WriterVec<MemoryAdmissionLease>,
        }
        let mut creation = Creation {
            profile,
            leases,
            crs_leases,
        };
        for band in &creation.profile.bands {
            for value in [&band.description, &band.unit].into_iter().flatten() {
                if value.capacity() != 0 {
                    creation.leases.push(admit(&admission, value.capacity())?)?;
                }
            }
        }
        creation.profile.metadata = creation
            .profile
            .metadata
            .take()
            .map(|catalog| {
                crate::io::catalog::GuardedCatalog::adopt(catalog)?.finish(&mut creation.leases)
            })
            .transpose()?;
        Self::create_retained(
            creation.profile,
            &target,
            admission,
            buffer_bytes,
            creation.leases,
            creation.crs_leases,
        )
    }

    pub(crate) fn create_retained(
        profile: RasterWriteProfile,
        target: &Path,
        admission: MemoryAdmission,
        buffer_bytes: usize,
        mut leases: WriterVec<MemoryAdmissionLease>,
        crs_leases: WriterVec<MemoryAdmissionLease>,
    ) -> Result<Self> {
        let _scope = AdmissionScope::enter(&admission);
        let (target, path_lease) = writer_path(target)?;
        if let Some(lease) = path_lease {
            leases.push(lease)?;
        }
        let directory = if target.is_relative() && target.file_name().is_some() {
            Some(open_writer_directory(None, Path::new("."), O_PATH)?)
        } else {
            None
        };
        let fill = initialization_sample(profile.sample_type, profile.nodata)?;
        let mut plan = RasterWritePlan::new_for_profile(profile)?;
        drop(crs_leases);
        plan._allocation_leases.append(&mut leases)?;
        for suffix in [".msk", ".MSK"] {
            let (companion, _companion_lease) = writer_path_suffix(&target, suffix)?;
            check_writer_companion(directory.as_ref(), &companion)?;
        }
        if buffer_bytes < size_of::<u64>() || plan.logical_bytes > isize::MAX as usize {
            return Err(Error::ResourceLimit(
                "resource limit: staging configuration exceeds native extents".into(),
            ));
        }
        let base = admit(&admission, size_of::<Self>())?;
        let mut private = PrivateOutput::new(&target, directory.as_ref())?;
        std::fs::remove_file(private.path.as_ref().expect("private file path"))
            .map_err(|e| Error::Io(format!("unlink private sample staging: {e}")))?;
        private.path.take();
        let file = private.file.take().expect("private file");
        let disk = writer_staging::staging_disk_usage(&file)?;
        let usage = RasterWriteBudget {
            sample_disk_bytes: disk.logical_bytes,
            sample_allocated_bytes: disk.allocated_bytes,
            ..RasterWriteBudget::default()
        };
        Ok(Self {
            plan,
            target,
            directory,
            admission,
            staging: None,
            mask: None,
            mask_device_to_host_bytes: 0,
            mask_completion_host_waits: 0,
            mask_resource_host_waits: 0,
            sample_file: Some(file),
            staging_buffer_bytes: buffer_bytes,
            fill_sample: fill,
            output: None,
            state: SessionState::Open,
            terminal_error: None,
            call_error: None,
            receipt: None,
            prepared_device: None,
            pixel_residency: None,
            usage,
            _receipt_path_lease: None,
            _base: base,
        })
    }

    fn prepare_host_staging(&mut self) -> std::result::Result<(), HostStagingFailure> {
        if self.staging.is_some() {
            return Ok(());
        }
        let file = self
            .sample_file
            .as_ref()
            .expect("uninitialized sample file")
            .try_clone()
            .map_err(|e| {
                HostStagingFailure::Execution(Error::Io(format!(
                    "duplicate sample staging file: {e}"
                )))
            })?;
        let staging = writer_staging::WriterStaging::new(
            file,
            &self.plan.profile,
            &self.fill_sample[..self.plan.profile.sample_type.size()],
            self.staging_buffer_bytes,
            &self.admission,
        )
        .map_err(|error| match error {
            Error::Buffer(_) | Error::ResourceLimit(_) => HostStagingFailure::Preflight(error),
            _ => HostStagingFailure::Execution(error),
        })?;
        let staging = crate::ffi::try_box(staging).map_err(HostStagingFailure::Execution)?;
        let disk = staging
            .disk_usage()
            .map_err(HostStagingFailure::Execution)?;
        self.usage.sample_disk_bytes = disk.logical_bytes;
        self.usage.sample_allocated_bytes = disk.allocated_bytes;
        self.staging = Some(staging);
        self.sample_file.take();
        Ok(())
    }

    fn reject(&mut self, error: Error) -> &Error {
        self.call_error = Some(error);
        self.call_error.as_ref().expect("stored refusal")
    }
    fn fail(&mut self, error: Error) -> &Error {
        self.output.take();
        self.directory.take();
        self.staging.take();
        self.mask.take();
        self.sample_file.take();
        self._receipt_path_lease.take();
        self.prepared_device.take();
        self.state = SessionState::Failed;
        self.call_error = None;
        self.terminal_error = Some(error);
        self.terminal_error.as_ref().expect("terminal failure")
    }

    /// Validates one-based source-order band selection. Complete selection is
    /// admitted; valid partial or reordered mutation is a capability refusal.
    pub fn preflight_bands(&self, indexes: &[u64]) -> Result<()> {
        if self.state != SessionState::Open {
            return Err(Error::InvalidArgument("writer session is not open".into()));
        }
        if indexes.is_empty()
            || indexes
                .iter()
                .any(|&index| index == 0 || index > self.plan.profile.bands.len() as u64)
        {
            return Err(Error::InvalidArgument(
                "writer band index is out of range or empty".into(),
            ));
        }
        if indexes.len() != self.plan.profile.bands.len()
            || indexes
                .iter()
                .enumerate()
                .any(|(position, &value)| value != position as u64 + 1)
        {
            return Err(Error::Unsupported(
                "missing capability: selected or reordered band mutation".into(),
            ));
        }
        Ok(())
    }

    /// Uses shared binary64 geometry validation, then admits only the exact
    /// full image. Integral bounds errors are invalid; fractional, empty and
    /// partial windows require a mutation capability beyond full replacement.
    pub fn preflight_window(&self, window: [f64; 4]) -> Result<()> {
        if self.state != SessionState::Open {
            return Err(Error::InvalidArgument("writer session is not open".into()));
        }
        writer_window(self.plan.profile.width, self.plan.profile.height, window)?;
        let image = crate::RasterExtent::new(self.plan.profile.width, self.plan.profile.height)?;
        if window != [0., 0., image.width as f64, image.height as f64] {
            return Err(Error::Unsupported(
                "missing capability: partial writer window mutation".into(),
            ));
        }
        Ok(())
    }

    /// Checks immutable CUDA capability and session state without inspecting
    /// a source descriptor, querying CUDA or selecting mutation residency.
    pub fn preflight_device(&self) -> Result<()> {
        if self.state != SessionState::Open {
            return Err(Error::InvalidArgument("writer session is not open".into()));
        }
        if self.prepared_device.is_some() {
            return Err(Error::Unsupported(
                "missing capability: repeated CUDA writer mutation".into(),
            ));
        }
        if self.pixel_residency == Some(super::WriteSourceResidency::Host) {
            return Err(Error::Unsupported(
                "missing capability: CUDA mutation after host mutation".into(),
            ));
        }
        super::validate_device_profile(&self.plan.profile)
    }

    /// Copies a complete host raster synchronously. `backing_bytes` is the
    /// whole retained allocation, including storage outside an interior view.
    /// Refusals preserve staged samples; execution failures poison the owner.
    pub fn write_full(
        &mut self,
        source: &NativeRaster<'_>,
        backing_bytes: usize,
    ) -> std::result::Result<(), &Error> {
        if self.state != SessionState::Open {
            return Err(self.reject(Error::InvalidArgument("writer session is not open".into())));
        }
        if self.prepared_device.is_some() {
            return Err(self.reject(Error::Unsupported(
                "missing capability: host mutation after CUDA preparation".into(),
            )));
        }
        if let Err(error) = super::validate_source_schema(
            &self.plan.profile,
            source.width(),
            source.height(),
            source.bands(),
            source.sample_type(),
        ) {
            return Err(self.reject(error));
        }
        if backing_bytes < source.extent_bytes() {
            return Err(self.reject(Error::Buffer(
                "retained source backing is smaller than its forward extent".into(),
            )));
        }
        let lease = match admit(&self.admission, backing_bytes) {
            Ok(lease) => lease,
            Err(error) => return Err(self.reject(error)),
        };
        self.usage.borrowed_host_backing_peak_bytes = self
            .usage
            .borrowed_host_backing_peak_bytes
            .max(backing_bytes);
        if let Err(error) = self.prepare_host_staging() {
            return Err(match error {
                HostStagingFailure::Preflight(error) => self.reject(error),
                HostStagingFailure::Execution(error) => self.fail(error),
            });
        }
        let result = self
            .staging
            .as_mut()
            .expect("open staging")
            .copy_full(source);
        drop(lease);
        match result {
            Ok(()) => {
                self.pixel_residency = Some(super::WriteSourceResidency::Host);
                self.call_error = None;
                Ok(())
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    fn mask_source_window(
        &self,
        shape: [usize; 3],
        sample_type: NativeSampleType,
        extent: usize,
        backing_bytes: usize,
        window: Option<[f64; 4]>,
    ) -> Result<super::Window> {
        if self.state != SessionState::Open {
            return Err(Error::InvalidArgument("writer session is not open".into()));
        }
        let window = super::writer_masks::mutation_window(&self.plan.profile, window)?;
        if shape[2] != 1 {
            return Err(Error::Unsupported(
                "unsupported meaning: per-band explicit mask writing".into(),
            ));
        }
        if sample_type != NativeSampleType::U8 {
            return Err(Error::Unsupported(
                "unsupported meaning: mask input must be bool or uint8".into(),
            ));
        }
        if shape[..2] != [window.width(), window.height()] {
            return Err(Error::Unsupported(
                "missing capability: mask resizing".into(),
            ));
        }
        if backing_bytes < extent {
            return Err(Error::Buffer(
                "mask backing is smaller than its forward extent".into(),
            ));
        }
        Ok(window)
    }

    fn new_mask(&self) -> Result<Box<super::writer_masks::MaskStaging>> {
        let mut private = PrivateOutput::new(&self.target, self.directory.as_ref())?;
        std::fs::remove_file(private.path.as_ref().expect("mask staging path"))
            .map_err(|e| Error::Io(format!("unlink private mask staging: {e}")))?;
        private.path.take();
        let mask = super::writer_masks::MaskStaging::for_profile(
            private.file.take().expect("mask staging file"),
            &self.plan.profile,
            self.staging_buffer_bytes,
            &self.admission,
        )?;
        crate::ffi::try_box(mask)
    }

    /// Replaces one HW byte/bool validity window synchronously. Any nonzero
    /// byte is valid. `None` replaces the full mask. Positive input strides
    /// are admitted without resizing. Source and whole backing are borrowed
    /// only through return; preflight refusals preserve accepted mutations.
    pub fn write_mask(
        &mut self,
        source: &NativeRaster<'_>,
        backing_bytes: usize,
        window: Option<[f64; 4]>,
    ) -> std::result::Result<(), &Error> {
        let window = match self.mask_source_window(
            [source.width(), source.height(), source.bands()],
            source.sample_type(),
            source.extent_bytes(),
            backing_bytes,
            window,
        ) {
            Ok(window) => window,
            Err(error) => return Err(self.reject(error)),
        };
        let _scope = AdmissionScope::enter(&self.admission);
        let _borrowed = match admit(&self.admission, backing_bytes) {
            Ok(lease) => lease,
            Err(error) => return Err(self.reject(error)),
        };
        self.usage.borrowed_host_backing_peak_bytes = self
            .usage
            .borrowed_host_backing_peak_bytes
            .max(backing_bytes);
        let mut workspace = match writer_zeroed::<u8>(self.staging_buffer_bytes.max(11)) {
            Ok(workspace) => workspace,
            Err(error) => return Err(self.reject(error)),
        };
        let mut first = if self.mask.is_none() {
            match self.new_mask() {
                Ok(mask) => Some(mask),
                Err(error @ (Error::Buffer(_) | Error::ResourceLimit(_))) => {
                    return Err(self.reject(error))
                }
                Err(error) => return Err(self.fail(error)),
            }
        } else {
            None
        };
        let result = self
            .mask
            .as_deref_mut()
            .or(first.as_deref_mut())
            .expect("accepted mask state")
            .write_host(window, source, &mut workspace);
        match result {
            Ok(()) => {
                if first.is_some() {
                    self.mask = first;
                }
                self.call_error = None;
                Ok(())
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    /// Replaces a tight HW byte/bool mask on the selected CUDA stream, including defaults.
    /// Producers must precede this stream. Packing, encoded download and storage
    /// complete before return; no source borrow survives successful mutation.
    pub fn write_device_mask(
        &mut self,
        source: &NativeDeviceRaster<'_>,
        backing_bytes: usize,
        window: Option<[f64; 4]>,
        stream: usize,
    ) -> std::result::Result<(), &Error> {
        #[cfg(not(feature = "cuda"))]
        let _ = stream;
        let window = match self.mask_source_window(
            [source.width(), source.height(), source.bands()],
            source.sample_type(),
            source.extent_bytes(),
            backing_bytes,
            window,
        ) {
            Ok(window) => window,
            Err(error) => return Err(self.reject(error)),
        };
        if source.row_stride() != source.width() || source.pixel_stride() != 1 {
            return Err(self.reject(Error::Unsupported(
                "missing capability: CUDA mask input requires tight HW".into(),
            )));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = window;
            Err(self.reject(Error::CudaUnavailable(
                "CUDA mask mutation requires the cuda feature".into(),
            )))
        }
        #[cfg(feature = "cuda")]
        {
            let preflight = (|| {
                let context = crate::cuda::current_context()?;
                crate::cuda::require_stream(context, stream)?;
                crate::cuda::require_device_buffer(
                    context,
                    source.as_ptr() as usize,
                    source.extent_bytes(),
                )?;
                let facts =
                    crate::cuda::device_allocation_facts(context, source.as_ptr() as usize)?;
                if facts.bytes != backing_bytes {
                    return Err(Error::InvalidArgument(
                        "mask backing differs from its CUDA allocation capacity".into(),
                    ));
                }
                Ok(context)
            })();
            let context = match preflight {
                Ok(context) => context,
                Err(error) => return Err(self.reject(error)),
            };
            let _scope = AdmissionScope::enter(&self.admission);
            let workspace = match super::writer_masks::PackedWorkspace::new(
                source,
                backing_bytes,
                context,
                stream,
                &mut self.usage,
            ) {
                Ok(workspace) => workspace,
                Err(error @ (Error::Buffer(_) | Error::ResourceLimit(_))) => {
                    return Err(self.reject(error))
                }
                Err(error) => return Err(self.fail(error)),
            };
            let mut first = if self.mask.is_none() {
                match self.new_mask() {
                    Ok(mask) => Some(mask),
                    Err(error @ (Error::Buffer(_) | Error::ResourceLimit(_))) => {
                        return Err(self.reject(error))
                    }
                    Err(error) => return Err(self.fail(error)),
                }
            } else {
                None
            };
            let result = workspace.write(
                self.mask
                    .as_deref_mut()
                    .or(first.as_deref_mut())
                    .expect("accepted mask state"),
                source,
                backing_bytes,
                window,
                self.staging_buffer_bytes,
            );
            match result {
                Ok(facts) => {
                    let totals = self
                        .mask_device_to_host_bytes
                        .checked_add(facts.device_to_host_bytes)
                        .zip(
                            self.mask_completion_host_waits
                                .checked_add(facts.completion_host_waits),
                        )
                        .zip(
                            self.mask_resource_host_waits
                                .checked_add(facts.resource_host_waits),
                        );
                    let Some(((transferred, completion_waits), resource_waits)) = totals else {
                        return Err(self.fail(Error::ResourceLimit(
                            "mask transfer/wait totals overflow".into(),
                        )));
                    };
                    if first.is_some() {
                        self.mask = first;
                    }
                    self.mask_device_to_host_bytes = transferred;
                    self.mask_completion_host_waits = completion_waits;
                    self.mask_resource_host_waits = resource_waits;
                    self.call_error = None;
                    Ok(())
                }
                Err(error) => Err(self.fail(error)),
            }
        }
    }

    /// Completes one positive-stride CUDA input on the caller's live, explicit
    /// CUDA stream. Readiness is already ordered on that stream. No
    /// source borrow survives return; publication remains exclusive to close.
    /// Repeated CUDA mutation is a capability refusal before submission.
    pub fn write_device_full(
        &mut self,
        source: &NativeDeviceRaster<'_>,
        backing_bytes: usize,
        stream: usize,
    ) -> std::result::Result<(), &Error> {
        #[cfg(not(feature = "cuda"))]
        let _ = stream;
        if self.state != SessionState::Open {
            return Err(self.reject(Error::InvalidArgument("writer session is not open".into())));
        }
        if let Err(error) = self.preflight_device() {
            return Err(self.reject(error));
        }
        let preflight = (|| {
            super::validate_source_schema(
                &self.plan.profile,
                source.width(),
                source.height(),
                source.bands(),
                source.sample_type(),
            )?;
            if backing_bytes < source.extent_bytes() {
                return Err(Error::Buffer(
                    "CUDA backing is smaller than its forward extent".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                let context = crate::cuda::current_context()?;
                crate::cuda::require_stream(context, stream)?;
                crate::cuda::require_device_buffer(
                    context,
                    source.as_ptr() as usize,
                    source.extent_bytes(),
                )?;
                let facts =
                    crate::cuda::device_allocation_facts(context, source.as_ptr() as usize)?;
                if backing_bytes != facts.bytes {
                    return Err(Error::InvalidArgument(
                        "CUDA backing differs from its allocation capacity".into(),
                    ));
                }
            }
            #[cfg(not(feature = "cuda"))]
            return Err(Error::CudaUnavailable(
                "CUDA writer execution requires the cuda feature".into(),
            ));
            #[allow(unreachable_code)]
            Ok(())
        })();
        if let Err(error) = preflight {
            return Err(self.reject(error));
        }
        let _scope = AdmissionScope::enter(&self.admission);
        #[cfg(feature = "cuda")]
        let mut input = match super::WriterDeviceInput::prepare(
            source,
            self.plan.profile.driver,
            self.plan.profile.sample_type,
            stream,
        ) {
            Ok(input) => input,
            Err(error) => return Err(self.reject(error)),
        };
        self.usage.borrowed_device_backing_peak_bytes = self
            .usage
            .borrowed_device_backing_peak_bytes
            .max(backing_bytes);
        let mut encode = |_source: &NativeDeviceRaster<'_>| -> Result<RasterWriteReceipt> {
            self.output = Some(PrivateOutput::new(&self.target, self.directory.as_ref())?);
            let output = self.output.as_mut().expect("private output");
            let _path = output.path.as_ref().expect("output path");
            let _file = output.file.as_mut().expect("output file");
            match self.plan.profile.driver {
                RasterWriteDriver::GeoTiff => {
                    #[cfg(feature = "nvtiff")]
                    {
                        self.plan
                            .write_temporary_nvtiff_device(_path, _file, _source, stream)
                    }
                    #[cfg(not(feature = "nvtiff"))]
                    {
                        Err(Error::Unsupported(
                            "missing capability: nvtiff writer feature".into(),
                        ))
                    }
                }
                RasterWriteDriver::Jp2 => {
                    #[cfg(feature = "nvjpeg2k")]
                    {
                        self.plan
                            .write_temporary_jp2_device(_path, _file, _source, stream)
                    }
                    #[cfg(not(feature = "nvjpeg2k"))]
                    {
                        Err(Error::Unsupported(
                            "missing capability: nvjpeg2k writer feature".into(),
                        ))
                    }
                }
                RasterWriteDriver::Cog => unreachable!("device profile preflight rejects COG"),
            }
        };
        #[cfg(feature = "cuda")]
        let prepared = match input.as_mut() {
            Some(input) => input.with_source(source, encode).map(|mut receipt| {
                if !super::direct_device_source(source, self.plan.profile.driver) {
                    receipt.layout_conversion_bytes = self.plan.logical_bytes;
                }
                receipt.device_to_device_bytes = self.plan.logical_bytes as u64;
                receipt
            }),
            None => encode(source),
        };
        #[cfg(not(feature = "cuda"))]
        let prepared = encode(source);
        WRITER_ADMISSION.with(|slot| {
            let binding = slot.borrow();
            let active = binding.as_ref().expect("writer admission scope");
            self.usage.backend_resource_control_peak_bytes = self
                .usage
                .backend_resource_control_peak_bytes
                .max(active.backend_resource_control_peak);
            self.usage.backend_device_capacity_bytes = self
                .usage
                .backend_device_capacity_bytes
                .max(active.backend_device_capacity);
            self.usage.backend_device_peak_bytes = self
                .usage
                .backend_device_peak_bytes
                .max(active.backend_device_peak);
        });
        match prepared {
            Ok(receipt) => {
                self.staging.take();
                self.sample_file.take();
                self.prepared_device = Some(receipt);
                self.pixel_residency = Some(super::WriteSourceResidency::CudaDevice);
                self.call_error = None;
                Ok(())
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    fn finalize(&mut self) -> Result<RasterWriteReceipt> {
        let _scope = AdmissionScope::enter(&self.admission);
        if self.prepared_device.is_none() {
            self.prepare_host_staging()
                .map_err(HostStagingFailure::into_error)?;
        }
        if self.output.is_none() {
            self.output = Some(PrivateOutput::new(&self.target, self.directory.as_ref())?);
        }
        let output = self.output.as_mut().expect("private output");
        let path = output.path.as_ref().expect("output path");
        let file = output.file.as_mut().expect("output file");
        let result = if let Some(receipt) = self.prepared_device.take() {
            Ok(receipt)
        } else {
            let staging = self.staging.as_deref_mut().expect("open staging");
            match self.plan.profile.driver {
                RasterWriteDriver::GeoTiff => self.plan.write_temporary(path, file, &mut *staging),
                RasterWriteDriver::Cog => self.plan.write_temporary_cog(path, file, &mut *staging),
                RasterWriteDriver::Jp2 => {
                    #[cfg(feature = "nvjpeg2k")]
                    {
                        self.plan.write_temporary_jp2(path, file, &mut *staging)
                    }
                    #[cfg(not(feature = "nvjpeg2k"))]
                    {
                        Err(Error::Unsupported(
                            "JP2 writing requires a build with the nvjpeg2k feature".into(),
                        ))
                    }
                }
            }
        };
        let (spool_bytes, spool_allocated) = if self.plan.profile.driver != RasterWriteDriver::Cog {
            (Some(0), Some(0))
        } else {
            WRITER_ADMISSION.with(|slot| {
                let binding = slot.borrow();
                let active = binding.as_ref().expect("writer admission scope");
                (active.spool_bytes, active.spool_allocated)
            })
        };
        self.usage.encoded_spool_bytes = spool_bytes;
        self.usage.encoded_spool_allocated_bytes = spool_allocated;
        self.usage.codec_workspace_reservation_peak_bytes = WRITER_ADMISSION.with(|slot| {
            slot.borrow()
                .as_ref()
                .expect("writer admission scope")
                .codec_workspace_reservation_peak
        });
        self.usage.codec_stack_record_peak_bytes = WRITER_ADMISSION.with(|slot| {
            slot.borrow()
                .as_ref()
                .expect("writer admission scope")
                .codec_stack_record_peak
        });
        WRITER_ADMISSION.with(|slot| {
            let binding = slot.borrow();
            let active = binding.as_ref().expect("writer admission scope");
            self.usage.backend_resource_control_peak_bytes = self
                .usage
                .backend_resource_control_peak_bytes
                .max(active.backend_resource_control_peak);
            self.usage.backend_device_capacity_bytes = self
                .usage
                .backend_device_capacity_bytes
                .max(active.backend_device_capacity);
            self.usage.backend_device_peak_bytes = self
                .usage
                .backend_device_peak_bytes
                .max(active.backend_device_peak);
        });
        let mut receipt = result?;
        if let Some(mask) = self.mask.as_deref_mut() {
            super::writer_masks::contribute(
                &self.plan,
                path,
                file,
                mask,
                &mut receipt,
                self.staging_buffer_bytes,
            )?;
        }
        receipt.mask_device_to_host_bytes = self.mask_device_to_host_bytes;
        receipt.mask_completion_host_waits = self.mask_completion_host_waits;
        receipt.mask_resource_host_waits = self.mask_resource_host_waits;
        receipt.device_to_host_bytes = receipt
            .device_to_host_bytes
            .checked_add(self.mask_device_to_host_bytes)
            .ok_or_else(|| Error::ResourceLimit("writer device transfer total overflows".into()))?;
        if let Some(staging) = &self.staging {
            let disk = staging.disk_usage()?;
            self.usage.sample_disk_bytes = disk.logical_bytes;
            self.usage.sample_allocated_bytes = disk.allocated_bytes;
        }
        let verification_started = std::time::Instant::now();
        match self.plan.profile.driver {
            RasterWriteDriver::GeoTiff | RasterWriteDriver::Cog => {
                super::verify_written_profile(
                    path,
                    &self.plan.profile,
                    receipt.variant,
                    self.mask.as_deref_mut(),
                    self.staging_buffer_bytes,
                )?;
                if self.plan.profile.driver == RasterWriteDriver::Cog {
                    super::verify_cog_overviews(path, &self.plan.profile)?;
                }
            }
            RasterWriteDriver::Jp2 => {
                #[cfg(feature = "nvjpeg2k")]
                super::verify_jp2_profile(path, &self.plan.profile)?;
                #[cfg(not(feature = "nvjpeg2k"))]
                return Err(Error::Unsupported(
                    "missing capability: nvjpeg2k writer feature".into(),
                ));
            }
        }
        receipt.reopened = true;
        receipt.timings.verification_ns = crate::diagnostics::elapsed_ns(verification_started);
        let metadata = file
            .metadata()
            .map_err(|e| Error::Io(format!("inspect private encoded output: {e}")))?;
        self.usage.output_disk_bytes = Some(metadata.len());
        self.usage.output_allocated_bytes =
            Some(metadata.blocks().checked_mul(512).ok_or_else(|| {
                Error::ResourceLimit("encoded disk byte extent overflows".into())
            })?);
        let (receipt_path, path_lease) = writer_path(&self.target)?;
        receipt.path = receipt_path;
        self._receipt_path_lease = path_lease;
        self.usage = self.budget()?;
        receipt.budget = self.usage;
        self.staging.take();
        self.mask.take();
        let mut output = self.output.take().expect("private output");
        drop(output.file.take());
        let path = output.path.take().expect("publication path");
        publish_atomic_result(&self.target, path, Ok(receipt), self.directory.as_ref())
    }

    /// Finalizes, validates and publishes once. Successful repeats borrow the
    /// retained receipt; failed repeats borrow the same structured failure.
    pub fn close(&mut self) -> std::result::Result<&RasterWriteReceipt, &Error> {
        match self.state {
            SessionState::Published => {
                return Ok(self.receipt.as_ref().expect("published receipt"))
            }
            SessionState::Failed => {
                return Err(self.terminal_error.as_ref().expect("terminal error"))
            }
            SessionState::Aborted => {
                return Err(self.reject(Error::InvalidArgument("writer session was aborted".into())))
            }
            SessionState::Open => {}
        }
        match self.finalize() {
            Ok(receipt) => {
                self.directory.take();
                self.receipt = Some(receipt);
                self.call_error = None;
                self.terminal_error = None;
                self.state = SessionState::Published;
                Ok(self.receipt.as_ref().expect("published receipt"))
            }
            Err(error) => Err(self.fail(error)),
        }
    }

    pub(super) fn finish(mut self) -> Result<RasterWriteReceipt> {
        if self.close().is_err() {
            Err(if self.state == SessionState::Failed {
                self.terminal_error.take().expect("terminal close error")
            } else {
                self.call_error.take().expect("close refusal")
            })
        } else {
            Ok(self.receipt.take().expect("published receipt"))
        }
    }
    pub(super) fn into_error(mut self) -> Error {
        if self.state == SessionState::Failed {
            self.terminal_error.take().expect("terminal error")
        } else {
            self.call_error.take().expect("stored refusal")
        }
    }
    /// Discards unpublished work. Idempotent; published receipts are retained.
    pub fn abort(&mut self) {
        if self.state == SessionState::Published {
            return;
        }
        self.output.take();
        self.directory.take();
        self.staging.take();
        self.mask.take();
        self.sample_file.take();
        self.prepared_device.take();
        self._receipt_path_lease.take();
        self.state = SessionState::Aborted;
    }
}
impl Drop for RasterWriteSession {
    fn drop(&mut self) {
        self.abort();
    }
}

pub(super) fn initialization_sample(
    dtype: NativeSampleType,
    nodata: Option<f64>,
) -> Result<[u8; 8]> {
    let value = nodata.unwrap_or(0.0);
    if value.is_infinite() {
        return Err(Error::Unsupported(
            "unsupported meaning: infinite writer nodata".into(),
        ));
    }
    let valid = match dtype {
        NativeSampleType::U8 => value.is_finite() && (0.0..=u8::MAX as f64).contains(&value),
        NativeSampleType::U16 => value.is_finite() && (0.0..=u16::MAX as f64).contains(&value),
        NativeSampleType::I16 => {
            value.is_finite() && (i16::MIN as f64..=i16::MAX as f64).contains(&value)
        }
        NativeSampleType::I32 => {
            value.is_finite() && (i32::MIN as f64..=i32::MAX as f64).contains(&value)
        }
        NativeSampleType::F32 => value.is_nan() || value.abs() <= f64::from(f32::MAX),
        NativeSampleType::F64 => value.is_nan() || value.is_finite(),
    };
    if !valid {
        return Err(Error::InvalidArgument(
            "writer nodata is outside the sample domain".into(),
        ));
    }
    let mut bytes = [0; 8];
    match dtype {
        NativeSampleType::U8 => bytes[0] = value.round() as u8,
        NativeSampleType::U16 => bytes[..2].copy_from_slice(&(value.round() as u16).to_ne_bytes()),
        NativeSampleType::I16 => bytes[..2].copy_from_slice(&(value.round() as i16).to_ne_bytes()),
        NativeSampleType::I32 => bytes[..4].copy_from_slice(&(value.round() as i32).to_ne_bytes()),
        NativeSampleType::F32 => bytes[..4].copy_from_slice(&(value as f32).to_ne_bytes()),
        NativeSampleType::F64 => bytes.copy_from_slice(&value.to_ne_bytes()),
    }
    Ok(bytes)
}

pub(super) fn writer_note_spool(file: &File) -> Result<()> {
    let metadata = file
        .metadata()
        .map_err(|e| Error::Io(format!("inspect encoded spool: {e}")))?;
    let allocated = metadata
        .blocks()
        .checked_mul(512)
        .ok_or_else(|| Error::ResourceLimit("encoded spool allocation extent overflows".into()))?;
    WRITER_ADMISSION.with(|slot| {
        if let Some(active) = slot.borrow_mut().as_mut() {
            active.spool_bytes = Some(metadata.len());
            active.spool_allocated = Some(allocated);
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::verify_written_profile;
    use super::*;
    use crate::{
        ColorInterpretation, Crs, OverviewResampling, PixelInterpretation, RasterWriteCompression,
        TiffWriteBlockLayout, TiffWriteVariant, Window,
    };
    use std::mem::size_of_val;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "cugeo-writer-session-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&root).unwrap();
            Self(root)
        }
        fn target(&self) -> PathBuf {
            self.0.join("result.tif")
        }
        fn assert_no_private_files(&self) {
            for entry in std::fs::read_dir(&self.0).unwrap() {
                let name = entry.unwrap().file_name();
                assert!(!name.to_string_lossy().ends_with(".tmp"), "{name:?}");
            }
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn profile(driver: RasterWriteDriver, dtype: NativeSampleType) -> RasterWriteProfile {
        let mut profile = RasterWriteProfile::new(
            driver,
            17,
            9,
            dtype,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)
                .with_scale(0.25)
                .unwrap()
                .with_offset(-3.0)
                .unwrap()],
        )
        .unwrap()
        .with_georeference(
            [100.0, 2.0, 0.0, 200.0, 0.0, -2.0],
            Crs::from_epsg(4326).unwrap(),
            PixelInterpretation::Area,
        )
        .unwrap()
        .with_block_layout(TiffWriteBlockLayout::Tiles {
            width: 16,
            height: 16,
        });
        if driver == RasterWriteDriver::Cog {
            profile = profile
                .with_overviews(vec![2, 4], OverviewResampling::Nearest)
                .unwrap();
        }
        profile
    }
    #[test]
    fn available_host_memory_rejects_unestablished_facts_as_io() {
        use std::io::Cursor;
        for bytes in [
            b"".as_slice(),
            b"MemFree: 40 kB\n",
            b"MemAvailable: invalid kB\n",
            b"MemAvailable: 4 MB\n",
            b"MemAvailable: \xff kB\n",
            &[b'x'; 129],
        ] {
            let error = RasterWriteSession::available_host_memory(Cursor::new(bytes)).unwrap_err();
            assert!(matches!(error, Error::Io(_)), "{error:?}");
        }
        assert_eq!(
            RasterWriteSession::available_host_memory(Cursor::new(
                b"MemFree: 3 kB\nMemAvailable: 4 kB\n"
            ))
            .unwrap(),
            4096
        );
    }

    #[test]
    fn crs_known_text_and_deep_copies_hold_and_release_real_admission() {
        let crs = Crs::from_epsg(4326).unwrap();
        let original = crs.definition().unwrap();
        let small = gate(original.len() - 1);
        {
            let _scope = AdmissionScope::enter(&small);
            let mut leases = writer_vec(0).unwrap();
            assert!(matches!(
                crs.scoped_clone(&mut leases),
                Err(Error::ResourceLimit(_))
            ));
        }
        assert_eq!(small.info().unwrap().current_bytes, 0);
        let admission = gate(1_000_000);
        {
            let _scope = AdmissionScope::enter(&admission);
            let mut leases = writer_vec(0).unwrap();
            let copy = crs.scoped_clone(&mut leases).unwrap();
            assert_eq!(copy.definition().unwrap(), original);
            assert!(admission.info().unwrap().current_bytes >= original.len());
            drop(copy);
            drop(leases);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
            let native = crate::crs::NativeCrs::new("EPSG:4326").unwrap();
            let native_bytes = admission.info().unwrap().current_bytes;
            assert!(native_bytes > 0);
            let text = native.wkt().unwrap();
            assert_eq!(text.as_str(), original);
            assert!(admission.info().unwrap().current_bytes >= text.len());
            drop(text);
            assert_eq!(admission.info().unwrap().current_bytes, native_bytes);
            drop(native);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
        }
        {
            let _scope = AdmissionScope::enter(&small);
            assert!(matches!(
                crate::crs::NativeCrs::new("EPSG:4326"),
                Err(Error::ResourceLimit(_))
            ));
        }
        assert_eq!(small.info().unwrap().current_bytes, 0);
    }

    fn gate(bytes: usize) -> MemoryAdmission {
        MemoryAdmission::try_new(bytes, 256).unwrap()
    }
    fn view(values: &[u16]) -> NativeRaster<'_> {
        unsafe {
            NativeRaster::from_raw(
                values.as_ptr().cast(),
                size_of_val(values),
                17,
                9,
                1,
                34,
                2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        }
    }
    fn reference(script: &str, root: &Path) {
        let python = std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
        let result = Command::new("uv")
            .args(["run", "--no-project", "--python"])
            .arg(python)
            .args(["python", "-c", script])
            .arg(root)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        eprint!("{}", String::from_utf8_lossy(&result.stdout));
    }

    fn error_value(error: &Error) -> (std::mem::Discriminant<Error>, String) {
        (std::mem::discriminant(error), error.to_string())
    }

    #[test]
    fn no_pixel_fill_and_fractional_nodata_reopen_independently() {
        let directory = Directory::new();
        for (name, dtype, nodata) in [
            ("zero", NativeSampleType::U16, None),
            ("u8-75", NativeSampleType::U8, Some(7.5)),
            ("u8-76", NativeSampleType::U8, Some(7.6)),
            ("i16-75", NativeSampleType::I16, Some(-7.5)),
            ("i16-76", NativeSampleType::I16, Some(-7.6)),
            ("u16-7", NativeSampleType::U16, Some(7.0)),
            ("i32-7", NativeSampleType::I32, Some(-7.0)),
            ("f32-nan", NativeSampleType::F32, Some(f64::NAN)),
            ("f64-75", NativeSampleType::F64, Some(7.5)),
        ] {
            for driver in [RasterWriteDriver::GeoTiff, RasterWriteDriver::Cog] {
                for compression in [
                    RasterWriteCompression::None,
                    RasterWriteCompression::Lzw,
                    RasterWriteCompression::Deflate,
                ] {
                    let mut p = profile(driver, dtype);
                    p.nodata = nodata;
                    p.compression = compression;
                    let driver_name = if driver == RasterWriteDriver::Cog {
                        "cog"
                    } else {
                        "gtiff"
                    };
                    let path = directory
                        .0
                        .join(format!("{name}-{driver_name}-{}.tif", compression.name()));
                    let admission = gate(2_000_000);
                    let mut session =
                        RasterWriteSession::create(p, path.clone(), admission.clone(), 128)
                            .unwrap();
                    assert!(!path.exists());
                    assert_eq!(session.budget().unwrap().sample_disk_bytes, 0);
                    let receipt = session.close().unwrap();
                    assert!(receipt.reopened() && receipt.atomically_published());
                    assert!(session.usage.admission_peak_bytes <= 2_000_000);
                    let metadata = std::fs::metadata(&path).unwrap();
                    assert_eq!(session.usage.output_disk_bytes, Some(metadata.len()));
                    let stat = Command::new("stat")
                        .args(["--format=%b %B"])
                        .arg(&path)
                        .output()
                        .unwrap();
                    assert!(stat.status.success());
                    let counts: Vec<u64> = std::str::from_utf8(&stat.stdout)
                        .unwrap()
                        .split_whitespace()
                        .map(|value| value.parse().unwrap())
                        .collect();
                    assert_eq!(counts.len(), 2);
                    assert_eq!(
                        session.usage.output_allocated_bytes,
                        Some(counts[0] * counts[1])
                    );
                    if driver == RasterWriteDriver::Cog {
                        assert!(session.usage.encoded_spool_bytes.unwrap() > 0);
                        if name == "zero" && compression == RasterWriteCompression::None {
                            eprintln!("COG_RESOURCE {:?}", session.usage);
                        }
                    }
                    drop(session);
                    assert_eq!(admission.info().unwrap().current_bytes, 0);
                }
            }
        }
        directory.assert_no_private_files();
        reference(FILL_REFERENCE, &directory.0);
    }

    #[test]
    fn single_sample_strips_stream_each_portable_codec() {
        let directory = Directory::new();
        for compression in [
            RasterWriteCompression::None,
            RasterWriteCompression::Lzw,
            RasterWriteCompression::Deflate,
        ] {
            let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U8);
            p.width = 1;
            p.height = 1;
            p.nodata = Some(7.6);
            p.compression = compression;
            p.block_layout = TiffWriteBlockLayout::Strips { rows_per_strip: 1 };
            RasterWriteSession::create(
                p,
                directory.0.join(format!("{}.tif", compression.name())),
                gate(2_000_000),
                8,
            )
            .unwrap()
            .finish()
            .unwrap();
        }
        reference(
            r#"
import pathlib, sys
from osgeo import gdal
gdal.UseExceptions()
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
paths = list(pathlib.Path(sys.argv[1]).glob('*.tif')); assert len(paths) == 3
for path in paths:
 ds = gdal.Open(str(path)); assert ds.ReadAsArray().tolist() == [[8]]
 assert ds.GetRasterBand(1).GetMaskBand().ReadAsArray().tolist() == [[255]]
print('GDAL 3.8.4: three one-sample strip outputs, none/LZW/Deflate')
"#,
            &directory.0,
        );
    }

    #[test]
    fn copied_input_is_released_and_successful_close_is_idempotent() {
        let directory = Directory::new();
        std::fs::write(directory.target(), b"prior-destination").unwrap();
        let admission = gate(1_000_000);
        let mut session = RasterWriteSession::create(
            profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16),
            directory.target(),
            admission.clone(),
            128,
        )
        .unwrap();
        let replaced = vec![u16::MAX; 153];
        session
            .write_full(&view(&replaced), size_of_val(replaced.as_slice()))
            .unwrap();
        drop(replaced);
        let retained = admission.info().unwrap().current_bytes;
        {
            let mut input: Vec<u16> = (0..153).map(|i| i * 13 + 9).collect();
            session
                .write_full(&view(&input), input.capacity() * 2)
                .unwrap();
            assert_eq!(admission.info().unwrap().current_bytes, retained);
            input.fill(65535);
        }
        assert_eq!(
            std::fs::read(directory.target()).unwrap(),
            b"prior-destination"
        );
        let staging = session.staging.as_mut().unwrap();
        assert!(staging.resident_bytes() <= retained);
        let block = staging
            .read_block(Window::new(0, 0, 17, 1).unwrap())
            .unwrap();
        let copied = unsafe { std::slice::from_raw_parts(block.as_ptr().cast::<u16>(), 17) };
        assert_eq!(copied, &(0..17).map(|i| i * 13 + 9).collect::<Vec<u16>>());
        let receipt = session.close().unwrap().clone();
        reference(COPY_REFERENCE, &directory.0);
        std::fs::write(directory.target(), b"after-publication").unwrap();
        assert_eq!(session.close().unwrap(), &receipt);
        session.abort();
        assert_eq!(session.close().unwrap(), &receipt);
        assert_eq!(
            std::fs::read(directory.target()).unwrap(),
            b"after-publication"
        );
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        directory.assert_no_private_files();
    }

    #[test]
    fn unwritten_multiband_fill_is_uniform_across_block_layouts() {
        let directory = Directory::new();
        for (name, driver, layout) in [
            (
                "strips",
                RasterWriteDriver::GeoTiff,
                TiffWriteBlockLayout::Strips { rows_per_strip: 2 },
            ),
            (
                "tiles",
                RasterWriteDriver::GeoTiff,
                TiffWriteBlockLayout::Tiles {
                    width: 16,
                    height: 16,
                },
            ),
            (
                "cog",
                RasterWriteDriver::Cog,
                TiffWriteBlockLayout::Tiles {
                    width: 16,
                    height: 16,
                },
            ),
        ] {
            for nodata in [None, Some(7.6)] {
                let mut p = profile(driver, NativeSampleType::U8);
                p.bands = [
                    ColorInterpretation::Red,
                    ColorInterpretation::Green,
                    ColorInterpretation::Blue,
                ]
                .into_iter()
                .map(WriteBandMetadata::new)
                .collect();
                p.block_layout = layout;
                p.nodata = nodata;
                let path = directory.0.join(format!(
                    "{name}-{}.tif",
                    if nodata.is_some() { "fill" } else { "zero" }
                ));
                RasterWriteSession::create(p, path, gate(1_000_000), 128)
                    .unwrap()
                    .finish()
                    .unwrap();
            }
        }
        reference(
            r#"
import pathlib, sys
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
paths = list(pathlib.Path(sys.argv[1]).glob('*.tif')); assert len(paths) == 6
for path in paths:
 ds = gdal.Open(str(path)); fill = 8 if path.stem.endswith('fill') else 0
 assert ds.RasterCount == 3
 np.testing.assert_array_equal(ds.ReadAsArray(), np.full((3,9,17),fill,dtype=np.uint8))
 for band in range(1,4):
  b = ds.GetRasterBand(band)
  np.testing.assert_array_equal(b.GetMaskBand().ReadAsArray(),np.full((9,17),255,dtype=np.uint8))
  for i in range(b.GetOverviewCount()):
   o = b.GetOverview(i); np.testing.assert_array_equal(o.ReadAsArray(),np.full((o.YSize,o.XSize),fill,dtype=np.uint8))
print('GDAL 3.8.4: six uniform three-band zero/fractional-fill outputs, strips/tiles/COG')
"#,
            &directory.0,
        );
        directory.assert_no_private_files();
    }

    #[test]
    fn public_chunk_staging_receipt_excludes_borrowed_source_backing() {
        let directory = Directory::new();
        let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        p.width = 257;
        p.height = 129;
        let input = vec![7_u16; p.width * p.height];
        let source = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().cast(),
                size_of_val(input.as_slice()),
                p.width,
                p.height,
                1,
                p.width * 2,
                2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        };
        let receipt = RasterWritePlan::new(p, &source)
            .unwrap()
            .write(directory.target(), &source, input.capacity() * 2)
            .unwrap();
        assert_eq!(receipt.peak_host_staging_bytes(), 16 * 16 * 2);
    }

    #[test]
    fn preflight_refusals_preserve_previous_samples_and_state() {
        let directory = Directory::new();
        let admission = gate(1_000_000);
        let mut session = RasterWriteSession::create(
            profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16),
            directory.target(),
            admission.clone(),
            128,
        )
        .unwrap();
        let input: Vec<u16> = (0..153).map(|i| i * 13 + 9).collect();
        session
            .write_full(&view(&input), size_of_val(input.as_slice()))
            .unwrap();
        assert!(matches!(
            session.write_full(&view(&input), 1),
            Err(Error::Buffer(_))
        ));
        let wrong_shape = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().cast(),
                306,
                16,
                9,
                1,
                34,
                2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        };
        assert!(matches!(
            session.write_full(&wrong_shape, 306),
            Err(Error::Unsupported(_))
        ));
        let two_bands = [1_u16; 306];
        let wrong_bands = unsafe {
            NativeRaster::from_raw(
                two_bands.as_ptr().cast(),
                612,
                17,
                9,
                2,
                68,
                4,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        };
        assert!(matches!(
            session.write_full(&wrong_bands, 612),
            Err(Error::InvalidArgument(_))
        ));
        let used = admission.info().unwrap().current_bytes;
        let hold = admit(&admission, 1_000_000 - used).unwrap();
        assert!(matches!(
            session.write_full(&view(&input), 306),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(session.state, SessionState::Open);
        drop(hold);
        session.close().unwrap();
        reference(COPY_REFERENCE, &directory.0);
    }

    #[test]
    fn abort_drop_sidecars_and_admission_failure_never_publish() {
        let directory = Directory::new();
        std::fs::write(directory.target(), b"old").unwrap();
        let p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        for suffix in [".msk", ".MSK"] {
            let sidecar = directory
                .target()
                .with_file_name(format!("result.tif{suffix}"));
            std::fs::write(&sidecar, b"mask").unwrap();
            assert!(matches!(
                RasterWriteSession::create(p.clone(), directory.target(), gate(1_000_000), 128),
                Err(Error::Unsupported(_))
            ));
            assert_eq!(std::fs::read(&sidecar).unwrap(), b"mask");
            std::fs::remove_file(sidecar).unwrap();
        }
        let admission = gate(1);
        assert!(matches!(
            RasterWriteSession::create(p.clone(), directory.target(), admission.clone(), 128),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        for explicit in [false, true] {
            let admission = gate(1_000_000);
            let mut session =
                RasterWriteSession::create(p.clone(), directory.target(), admission.clone(), 128)
                    .unwrap();
            if explicit {
                session.abort();
                session.abort();
                assert!(matches!(session.close(), Err(Error::InvalidArgument(_))));
                assert!(session.receipt.is_none());
            }
            drop(session);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
            assert_eq!(std::fs::read(directory.target()).unwrap(), b"old");
            directory.assert_no_private_files();
        }
    }

    #[test]
    fn metadata_exhaustion_and_rename_failure_are_terminal() {
        let directory = Directory::new();
        let p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        let admission = gate(1_000_000);
        let mut session =
            RasterWriteSession::create(p.clone(), directory.target(), admission.clone(), 128)
                .unwrap();
        let remaining = 1_000_000 - admission.info().unwrap().current_bytes;
        let hold = admit(&admission, remaining - 1100).unwrap();
        std::fs::write(directory.target(), b"old").unwrap();
        let first = session.close().unwrap_err();
        assert!(matches!(first, Error::ResourceLimit(_)), "{first:?}");
        let first = error_value(first);
        drop(hold);
        assert_eq!(error_value(session.close().unwrap_err()), first);
        assert!(session.receipt.is_none());
        assert_eq!(std::fs::read(directory.target()).unwrap(), b"old");
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        directory.assert_no_private_files();
        std::fs::remove_file(directory.target()).unwrap();
        std::fs::create_dir(directory.target()).unwrap();
        std::fs::write(directory.target().join("keep"), b"old-directory").unwrap();
        let mut session =
            RasterWriteSession::create(p, directory.target(), gate(1_000_000), 128).unwrap();
        assert!(matches!(session.close(), Err(Error::Io(_))));
        std::fs::remove_dir_all(directory.target()).unwrap();
        assert!(matches!(session.close(), Err(Error::Io(_))));
        assert!(!directory.target().exists());
        directory.assert_no_private_files();
    }

    #[test]
    fn invalid_nodata_is_refused_before_creating_private_files() {
        let directory = Directory::new();
        std::fs::write(directory.target(), b"old").unwrap();
        for value in [f64::NAN, -0.5, 256.0] {
            let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U8);
            p.nodata = Some(value);
            assert!(matches!(
                RasterWritePlan::new_for_profile(p.clone()),
                Err(Error::InvalidArgument(_))
            ));
            assert!(matches!(
                RasterWriteSession::create(p, directory.target(), gate(1_000_000), 128),
                Err(Error::InvalidArgument(_))
            ));
        }
        let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::F32);
        p.nodata = Some(f64::from(f32::MAX) * (1.0 + f64::EPSILON));
        assert!(matches!(
            RasterWriteSession::create(p.clone(), directory.target(), gate(1_000_000), 128),
            Err(Error::InvalidArgument(_))
        ));
        p.nodata = Some(f64::INFINITY);
        assert!(matches!(
            RasterWriteSession::create(p, directory.target(), gate(1_000_000), 128),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(std::fs::read(directory.target()).unwrap(), b"old");
        directory.assert_no_private_files();
    }

    #[test]
    fn bounded_buffers_and_tables_account_for_growing_disk_images() {
        let directory = Directory::new();
        for (width, height) in [(257, 129), (1025, 513)] {
            let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
            p.width = width;
            p.height = height;
            let admission = gate(128 * 1024);
            let path = directory.0.join(format!("{width}x{height}.tif"));
            let mut session = RasterWriteSession::create(p, path, admission.clone(), 128).unwrap();
            let creation_charge = admission.info().unwrap().current_bytes;
            assert_eq!(session.budget().unwrap().sample_disk_bytes, 0);
            session.close().unwrap();
            assert_eq!(session.usage.sample_disk_bytes, (width * height * 2) as u64);
            let usage = session.usage;
            assert!(usage.admission_peak_bytes <= 128 * 1024);
            assert!(usage.admission_peak_bytes < width * height * 2);
            eprintln!("SESSION_RESOURCE {width}x{height}: create={creation_charge} admitted_peak={} sample_logical={} sample_allocated={} output_logical={} output_allocated={}",
                usage.admission_peak_bytes, usage.sample_disk_bytes, usage.sample_allocated_bytes,
                usage.output_disk_bytes.unwrap(), usage.output_allocated_bytes.unwrap());
            drop(session);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
        }
        reference(
            r#"
import pathlib, sys
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
paths = list(pathlib.Path(sys.argv[1]).glob('*.tif')); assert len(paths) == 2
for path in paths:
 w,h = map(int,path.stem.split('x')); ds = gdal.Open(str(path))
 np.testing.assert_array_equal(ds.ReadAsArray(),np.zeros((h,w),dtype=np.uint16))
print('GDAL 3.8.4: two larger initialized disk images exactly reopened')
"#,
            &directory.0,
        );
    }

    #[test]
    fn verifier_raw_allocations_refuse_by_buffer_kind_and_release_charges() {
        let directory = Directory::new();
        let p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        RasterWriteSession::create(p.clone(), directory.target(), gate(1_000_000), 128)
            .unwrap()
            .finish()
            .unwrap();
        assert!(crate::io::Dataset::open(directory.target()).is_ok());
        let admission = gate(16);
        {
            let _scope = AdmissionScope::enter(&admission);
            assert!(matches!(
                verify_written_profile(&directory.target(), &p, TiffWriteVariant::Classic, None, 0),
                Err(Error::ResourceLimit(_))
            ));
        }
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        assert!(admission.info().unwrap().would_block > 0);
        assert!(crate::io::Dataset::open(directory.target()).is_ok());
        directory.assert_no_private_files();
    }

    #[test]
    fn retained_verifier_data_keeps_admission_until_dataset_release() {
        let directory = Directory::new();
        let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        p.width = 257;
        p.height = 129;
        RasterWriteSession::create(p, directory.target(), gate(1_000_000), 128)
            .unwrap()
            .finish()
            .unwrap();
        let admission = gate(1_000_000);
        let _scope = AdmissionScope::enter(&admission);
        let dataset = crate::io::Dataset::open(directory.target()).unwrap();
        let image = dataset.info().image(0).unwrap();
        assert_eq!(image.width(), 257);
        let table_floor = (image.chunk_offsets().len() + image.chunk_byte_counts().len()) * 8 * 2;
        assert!(admission.info().unwrap().current_bytes >= table_floor);
        let source = dataset.into_raster_source();
        assert_eq!(
            source.retained_metadata_bytes().unwrap(),
            admission.info().unwrap().current_bytes
        );
        drop(source);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }

    #[test]
    fn codec_heap_exhaustion_refuses_before_encoding_or_publication() {
        for codec in [RasterWriteCompression::Deflate, RasterWriteCompression::Lzw] {
            let directory = Directory::new();
            let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
            p.compression = codec;
            let admission = gate(100_000);
            std::fs::write(directory.target(), b"keep").unwrap();
            let mut session =
                RasterWriteSession::create(p, directory.target(), admission.clone(), 128).unwrap();
            assert!(
                matches!(session.close(), Err(Error::ResourceLimit(_))),
                "{codec:?}"
            );
            assert_eq!(std::fs::read(directory.target()).unwrap(), b"keep");
            directory.assert_no_private_files();
            drop(session);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
        }
    }

    #[test]
    fn lazy_staging_budget_refusal_is_retryable_before_any_sample_write() {
        let directory = Directory::new();
        let target = directory.target();
        std::fs::write(&target, b"old-destination").unwrap();
        let admission = gate(128 * 1024);
        let mut session = RasterWriteSession::create(
            profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16),
            target.clone(),
            admission.clone(),
            64 * 1024,
        )
        .unwrap();
        assert_eq!(session.budget().unwrap().sample_disk_bytes, 0);
        assert_eq!(session.budget().unwrap().sample_allocated_bytes, 0);
        let baseline = admission.info().unwrap().current_bytes;
        let held = match admission.try_admit(64 * 1024, 8).unwrap() {
            MemoryAdmissionResult::Acquired(lease) => lease,
            MemoryAdmissionResult::WouldBlock => panic!("control lease must fit"),
        };
        let input: Vec<u16> = (0..153).map(|i| i * 13 + 9).collect();
        assert!(matches!(
            session.write_full(&view(&input), input.capacity() * 2),
            Err(Error::ResourceLimit(_))
        ));
        assert!(session.is_open());
        assert_eq!(session.budget().unwrap().sample_disk_bytes, 0);
        assert_eq!(
            admission.info().unwrap().current_bytes,
            baseline + 64 * 1024
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"old-destination");
        drop(held);
        session
            .write_full(&view(&input), input.capacity() * 2)
            .unwrap();
        drop(input);
        assert_eq!(session.budget().unwrap().sample_disk_bytes, 306);
        session.close().unwrap();
        reference(COPY_REFERENCE, &directory.0);
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        directory.assert_no_private_files();
    }

    #[test]
    fn close_budget_failure_preserves_destination_and_poisoned_close() {
        let directory = Directory::new();
        let mut p = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        p.width = 1025;
        p.height = 513;
        let admission = gate(70_000);
        std::fs::write(directory.target(), b"previous").unwrap();
        let mut session =
            RasterWriteSession::create(p, directory.target(), admission.clone(), 128).unwrap();
        let first = session.close().unwrap_err();
        assert!(matches!(first, Error::ResourceLimit(_)), "{first:?}");
        let first = error_value(first);
        assert_eq!(error_value(session.close().unwrap_err()), first);
        assert!(session.receipt.is_none());
        assert_eq!(std::fs::read(directory.target()).unwrap(), b"previous");
        directory.assert_no_private_files();
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }

    #[test]
    fn catalog_deep_copy_admits_inner_strings_and_retains_them_until_drop() {
        use crate::io::catalog::GuardedCatalog;
        let text = "A".repeat(16_384);
        let mut builder = GuardedCatalog::new(1).unwrap();
        builder.set(None, "domain", "payload", &text).unwrap();
        builder.xml("xml:source", &text).unwrap();
        let original = builder.into_unscoped().unwrap();
        let refused = gate(8_192);
        {
            let _scope = AdmissionScope::enter(&refused);
            assert!(matches!(
                GuardedCatalog::copy(&original),
                Err(Error::ResourceLimit(_))
            ));
        }
        assert_eq!(refused.info().unwrap().current_bytes, 0);
        assert!(refused.info().unwrap().would_block > 0);
        let admitted = gate(100_000);
        let _scope = AdmissionScope::enter(&admitted);
        let owned = GuardedCatalog::copy(&original)
            .unwrap()
            .into_owned()
            .unwrap();
        assert_eq!(&*owned, &original);
        assert!(admitted.info().unwrap().current_bytes >= 2 * text.len());
        drop(owned);
        assert_eq!(admitted.info().unwrap().current_bytes, 0);
    }

    #[test]
    fn catalog_replacement_and_removal_release_superseded_storage() {
        use crate::io::catalog::GuardedCatalog;
        let admission = gate(100_000);
        let _scope = AdmissionScope::enter(&admission);
        let mut catalog = GuardedCatalog::new(1).unwrap();
        let text = writer_text(&"x".repeat(16_384)).unwrap();
        catalog.set(None, "values", "key", &text).unwrap();
        drop(text);
        let large = admission.info().unwrap().current_bytes;
        for _ in 0..32 {
            catalog.set(None, "values", "key", "tiny").unwrap();
        }
        assert!(admission.info().unwrap().current_bytes + 16_000 < large);
        for (key, value) in [("z", "3"), ("a", "1"), ("m", "2")] {
            catalog.set(None, "values", key, value).unwrap();
        }
        let domain = catalog.domain(None, "values").unwrap().unwrap();
        assert_eq!(
            domain
                .items
                .iter()
                .map(|item| item.key.as_deref().unwrap())
                .collect::<Vec<_>>(),
            ["a", "key", "m", "z"]
        );
        catalog.retain_domains(|_| false);
        assert!(catalog.domains.is_empty());
        let detached = catalog.into_owned().unwrap();
        assert!(admission.info().unwrap().current_bytes > 0);
        drop(detached);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }

    #[test]
    fn encoded_spool_copy_admits_fallback_storage_and_detects_short_files() {
        use super::super::copy_encoded_spool;
        use std::io::{Seek, Write};
        let directory = Directory::new();
        let source_path = directory.0.join("encoded");
        let output_path = directory.0.join("copied");
        let expected = b"exact encoded sample bytes";
        std::fs::write(&source_path, expected).unwrap();
        let mut source = File::open(source_path).unwrap();
        let mut output = File::create(&output_path).unwrap();
        let refused = gate(8_191);
        {
            let _scope = AdmissionScope::enter(&refused);
            assert!(matches!(
                copy_encoded_spool(&mut source, &mut output, expected.len() as u64),
                Err(Error::ResourceLimit(_))
            ));
        }
        assert_eq!(output.metadata().unwrap().len(), 0);
        assert_eq!(refused.info().unwrap().current_bytes, 0);
        let admitted = gate(8_192);
        {
            let _scope = AdmissionScope::enter(&admitted);
            copy_encoded_spool(&mut source, &mut output, expected.len() as u64).unwrap();
            assert_eq!(admitted.info().unwrap().peak_bytes, 8_192);
            assert_eq!(admitted.info().unwrap().current_bytes, 0);
            source.rewind().unwrap();
            assert!(matches!(
                copy_encoded_spool(&mut source, &mut output, expected.len() as u64 + 1),
                Err(Error::Io(_))
            ));
        }
        output.flush().unwrap();
        assert_eq!(
            &std::fs::read(output_path).unwrap()[..expected.len()],
            expected
        );
    }

    #[test]
    fn admitted_vectors_charge_actual_capacity_before_growth() {
        let admission = gate(47);
        let _scope = AdmissionScope::enter(&admission);
        let mut v = writer_vec::<u64>(2).unwrap();
        v.push(7).unwrap();
        v.push(11).unwrap();
        assert_eq!(admission.info().unwrap().current_bytes, 16);
        // Growth needs the old 16-byte allocation and the new 32-byte one.
        assert!(matches!(v.push(19), Err(Error::ResourceLimit(_))));
        assert_eq!(&*v, &[7, 11]);
        assert_eq!(admission.info().unwrap().current_bytes, 16);
        drop(v);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        let exact = gate(48);
        let _scope = AdmissionScope::enter(&exact);
        let mut v = writer_vec::<u64>(2).unwrap();
        for value in [7, 11, 19] {
            v.push(value).unwrap();
        }
        assert_eq!(&*v, &[7, 11, 19]);
        assert_eq!(exact.info().unwrap().peak_bytes, 48);
        assert_eq!(exact.info().unwrap().current_bytes, 32);
    }

    #[test]
    fn actual_file_faults_poison_and_preserve_destination() {
        let directory = Directory::new();
        let c = directory.0.join("fault.c");
        let library = directory.0.join("fault.so");
        std::fs::write(&c, FILE_FAULTS).unwrap();
        assert!(Command::new("cc")
            .args(["-shared", "-fPIC", "-O2", "-o"])
            .arg(&library)
            .arg(&c)
            .arg("-ldl")
            .status()
            .unwrap()
            .success());
        for fault in [
            "stage",
            "encode",
            "sync",
            "verify",
            "metadata-missing",
            "metadata",
            "backing",
        ] {
            let result = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tiff::writer_session::tests::file_fault_child",
                    "--nocapture",
                ])
                .env("LD_PRELOAD", &library)
                .env("CUGEO_WRITER_FAULT", fault)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{fault}: {}\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }

    #[test]
    fn file_fault_child() {
        let Some(fault) = std::env::var_os("CUGEO_WRITER_FAULT") else {
            return;
        };
        let directory = Directory::new();
        let target = directory.target();
        std::fs::write(&target, b"old-destination").unwrap();
        let admission = gate(1_000_000);
        let mut profile = profile(RasterWriteDriver::GeoTiff, NativeSampleType::U16);
        profile.bands[0] = profile.bands[0]
            .clone()
            .with_description("μ & a=b verification-band".into())
            .with_unit("m/s".into());
        let mut catalog = crate::io::catalog::GuardedCatalog::new(profile.bands.len()).unwrap();
        catalog.set(None, "custom", "λ", "a=b & c").unwrap();
        let mut leases = WriterVec::empty();
        profile = profile
            .with_metadata(catalog.finish(&mut leases).unwrap())
            .unwrap();
        assert!(leases.is_empty());
        let mut session =
            RasterWriteSession::create(profile, target.clone(), admission.clone(), 128).unwrap();
        let trigger = directory.0.join("trigger");
        std::env::set_var("CUGEO_WRITER_TRIGGER", &trigger);
        std::fs::write(&trigger, b"trigger").unwrap();
        if fault == "backing" {
            std::fs::remove_file(&trigger).unwrap();
            session.write_full(&view(&[0_u16; 153]), 306).unwrap();
            std::fs::write(&trigger, b"trigger").unwrap();
            let entered = directory.0.join("trigger.entered");
            let released = directory.0.join("trigger.released");
            let baseline = admission.info().unwrap().current_bytes;
            let mut input = vec![0_u16; 32_768];
            for (index, value) in input[..153].iter_mut().enumerate() {
                *value = index as u16 * 13 + 9;
            }
            let backing = input.capacity() * 2;
            let observed_admission = admission.clone();
            let observer = std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while !entered.exists() {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "copy observation did not arrive"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                let observed = observed_admission.info();
                std::fs::write(released, [1]).unwrap();
                observed.unwrap()
            });
            session.write_full(&view(&input[..153]), backing).unwrap();
            let observed = observer.join().unwrap();
            assert!(
                observed.current_bytes >= baseline + backing,
                "the complete source backing must stay charged through actual disk copying"
            );
            assert_eq!(admission.info().unwrap().current_bytes, baseline);
            std::fs::remove_file(&trigger).unwrap();
            session.close().unwrap();
            drop(session);
            assert_eq!(admission.info().unwrap().current_bytes, 0);
            reference(COPY_REFERENCE, &directory.0);
            directory.assert_no_private_files();
            return;
        }
        if fault == "stage" {
            let input = vec![9_u16; 153];
            assert!(matches!(
                session.write_full(&view(&input), 306),
                Err(Error::Io(_))
            ));
        }
        let first = session.close().unwrap_err();
        assert!(matches!(first, Error::Io(_)), "{first:?}");
        let first = error_value(first);
        if fault == "metadata" || fault == "metadata-missing" {
            assert_eq!(std::fs::read(&trigger).unwrap(), b"metadata-mutated");
        }
        std::fs::remove_file(trigger).unwrap();
        let input = [9_u16; 153];
        assert!(matches!(
            session.write_full(&view(&input), 306),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(error_value(session.close().unwrap_err()), first);
        assert!(session.receipt.is_none());
        assert_eq!(std::fs::read(&target).unwrap(), b"old-destination");
        directory.assert_no_private_files();
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }

    const FILL_REFERENCE: &str = r#"
import pathlib, sys
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
cases = {'zero':(0,None,255), 'u8-75':(8,7.5,255), 'u8-76':(8,7.6,255),
 'i16-75':(-8,-7.5,255), 'i16-76':(-8,-7.6,255), 'u16-7':(7,7,0), 'i32-7':(-7,-7,0),
 'f32-nan':(float('nan'),float('nan'),0), 'f64-75':(7.5,7.5,0)}
root = pathlib.Path(sys.argv[1]); paths = list(root.glob('*.tif'))
assert len(paths) == len(cases)*2*3
for path in paths:
 name = path.stem.rsplit('-',2)[0]; fill,nodata,mask = cases[name]
 ds = gdal.Open(str(path)); b = ds.GetRasterBand(1)
 assert ds.RasterXSize == 17 and ds.RasterYSize == 9 and ds.RasterCount == 1
 np.testing.assert_array_equal(b.ReadAsArray(), np.full((9,17),fill,dtype=b.ReadAsArray().dtype))
 actual = b.GetNoDataValue()
 assert (actual is None if nodata is None else np.isnan(actual) if np.isnan(nodata) else actual == nodata)
 np.testing.assert_array_equal(b.GetMaskBand().ReadAsArray(), np.full((9,17),mask,dtype=np.uint8))
 assert ds.GetGeoTransform() == (100,2,0,200,0,-2)
 assert b.GetScale() == .25 and b.GetOffset() == -3
 for i in range(b.GetOverviewCount()):
  o = b.GetOverview(i); np.testing.assert_array_equal(o.ReadAsArray(), np.full((o.YSize,o.XSize),fill,dtype=o.ReadAsArray().dtype))
print(f'GDAL {gdal.VersionInfo("RELEASE_NAME")}: {len(paths)} no-pixel outputs, uniform fill and effective masks')
"#;
    const COPY_REFERENCE: &str = r#"
import pathlib, sys
import numpy as np
from osgeo import gdal
gdal.UseExceptions()
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
ds = gdal.Open(str(pathlib.Path(sys.argv[1])/'result.tif'))
np.testing.assert_array_equal(ds.ReadAsArray(), (np.arange(153,dtype=np.uint16)*13+9).reshape(9,17))
print('GDAL 3.8.4: 153 exact samples after borrowed input release/refusal')
"#;
    const FILE_FAULTS: &str = include_str!("writer_session/file_faults.c");
}
