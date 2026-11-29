// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

/// A call-level failure. Each variant maps to one public C error code.
///
/// `InvalidCrs` is a CRS definition the runtime PROJ refuses: neither
/// `proj_create` nor `proj_create_crs_to_crs` reads it as a CRS.
/// `Unsupported` is a valid request cugeo-proj does not execute: a computation
/// it does not implement, a CRS definition PROJ accepts that the entry point
/// cannot take, or a resolved-operation record or recorded grid that the
/// current PROJ database and resources do not reproduce (a changed grid digest,
/// a grid outside the resource directory, a record without a grid digest).
/// `MissingResource` is a valid, implemented request whose grid or other
/// resource is absent, including one removed after resolution.
/// `ProjVersionRequired` is a valid, implemented request whose exact semantics
/// need a newer runtime PROJ. `Proj` is an unexpected PROJ or runtime fault,
/// including an unavailable PROJ database. `OutOfMemory` is device memory
/// exhaustion: a device resource reported it, or CUDA returned
/// `cudaErrorMemoryAllocation` or `CUDA_ERROR_OUT_OF_MEMORY`; every other CUDA
/// failure is `Cuda`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidArgument(String),
    InvalidCrs(String),
    Unsupported(String),
    MissingResource(String),
    ProjVersionRequired(String),
    Proj(String),
    Buffer(String),
    Busy,
    CudaUnavailable(String),
    Cuda(String),
    Capture(String),
    OutOfMemory(String),
    ResourceLimit(String),
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
            Self::InvalidCrs(s) => write!(f, "invalid CRS: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::MissingResource(s) => write!(f, "missing resource: {s}"),
            Self::ProjVersionRequired(s) => write!(f, "PROJ version required: {s}"),
            Self::Proj(s) => write!(f, "PROJ error: {s}"),
            Self::Buffer(s) => write!(f, "buffer error: {s}"),
            Self::Busy => f.write_str("workspace is still in use"),
            Self::CudaUnavailable(s) => write!(f, "CUDA unavailable: {s}"),
            Self::Cuda(s) => write!(f, "CUDA error: {s}"),
            Self::Capture(s) => write!(f, "graph capture error: {s}"),
            Self::OutOfMemory(s) => write!(f, "out of device memory: {s}"),
            Self::ResourceLimit(s) if s.is_empty() => {
                f.write_str("resource limit: preparation exceeds its capacity")
            }
            Self::ResourceLimit(s) => write!(f, "resource limit: {s}"),
            Self::Io(s) => write!(f, "I/O error: {s}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) const DIAGNOSTIC_BYTES: usize = 511;

pub(crate) fn diagnostic(arguments: fmt::Arguments<'_>) -> String {
    struct Output(String);
    impl fmt::Write for Output {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            let mut length = text.len().min(DIAGNOSTIC_BYTES - self.0.len());
            while !text.is_char_boundary(length) {
                length -= 1;
            }
            self.0.push_str(&text[..length]);
            Ok(())
        }
    }
    let mut output = Output(String::with_capacity(DIAGNOSTIC_BYTES));
    let _ = fmt::write(&mut output, arguments);
    output.0
}
