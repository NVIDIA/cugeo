// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[repr(C)]
#[derive(Clone, Copy)]
struct IoVec {
    base: *mut c_void,
    length: usize,
}

/// Reusable vectored-I/O metadata for one read-many plan. Reserving it with
/// the byte arena prevents allocator failure after an earlier atomic
/// sub-batch has already been scattered.
pub(crate) struct BatchReadScratch {
    #[cfg(target_os = "linux")]
    vectors: Vec<IoVec>,
}

// SAFETY: the vector capacity owns only allocator storage. Pointer-bearing
// `IoVec` values are created and consumed solely by `batch_read_contiguous`
// while the containing plan workspace mutex is held, and that method clears
// the vector on both success and error before the mutex can be released. No
// pointer is dereferenced after the call or transferred independently.
unsafe impl Send for BatchReadScratch {}

impl BatchReadScratch {
    pub(crate) fn new(max_buffers: usize) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let mut vectors = Vec::new();
            vectors.try_reserve_exact(max_buffers).map_err(|_| {
                Error::ResourceLimit("read-many I/O-vector bookkeeping is too large".into())
            })?;
            Ok(Self { vectors })
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = max_buffers;
            Ok(Self {})
        }
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    #[link_name = "preadv"]
    fn libc_preadv(fd: i32, vectors: *const IoVec, count: i32, offset: i64) -> isize;
}

#[cfg(target_os = "linux")]
unsafe fn preadv_exact(file: &File, rows: &mut [IoVec], offset: u64) -> Result<()> {
    let mut system_calls = 0u64;
    preadv_exact_counted(file, rows, offset, &mut system_calls)
        .map_err(|failure| Error::Io(failure.to_string()))
}

#[cfg(target_os = "linux")]
unsafe fn preadv_exact_counted(
    file: &File,
    rows: &mut [IoVec],
    offset: u64,
    system_calls: &mut u64,
) -> std::result::Result<(), BatchRuntimeFailure> {
    let mut file_offset = offset;
    for batch in rows.chunks_mut(MAX_IO_VECTORS_PER_CALL) {
        let mut first = 0usize;
        while first < batch.len() {
            let signed_offset = i64::try_from(file_offset).map_err(|_| {
                BatchRuntimeFailure::FileOffsetExceedsOffT {
                    offset: file_offset,
                }
            })?;
            let count = i32::try_from(batch.len() - first).map_err(|_| {
                BatchRuntimeFailure::IoVectorCountExceedsInt {
                    count: batch.len() - first,
                }
            })?;
            let result = libc_preadv(
                file.as_raw_fd(),
                batch.as_ptr().add(first),
                count,
                signed_offset,
            );
            *system_calls =
                system_calls
                    .checked_add(1)
                    .ok_or(BatchRuntimeFailure::MetricOverflow(
                        BatchMetric::SystemCalls,
                    ))?;
            if result < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(BatchRuntimeFailure::from_io_error(
                    BatchReadOperation::Vectored,
                    file_offset,
                    &error,
                ));
            }
            if result == 0 {
                return Err(BatchRuntimeFailure::UnexpectedEof {
                    operation: BatchReadOperation::Vectored,
                    offset: file_offset,
                });
            }
            let mut consumed = result as usize;
            file_offset = file_offset.checked_add(consumed as u64).ok_or(
                BatchRuntimeFailure::ReadOffsetOverflow {
                    offset: file_offset,
                    advance: consumed as u64,
                },
            )?;
            while first < batch.len() && consumed >= batch[first].length {
                consumed -= batch[first].length;
                first += 1;
            }
            if consumed != 0 {
                let row = &mut batch[first];
                row.base = (row.base as *mut u8).add(consumed).cast();
                row.length -= consumed;
            }
        }
    }
    Ok(())
}
