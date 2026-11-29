// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

#[derive(Debug)]
pub enum Error {
    WouldBlock,
    InvalidArgument(String),
    Unsupported(String),
    Buffer(String),
    ResourceLimit(String),
    Io(String),
    CudaUnavailable(String),
    Cuda(String),
    Jpeg2000Rejected {
        reason: crate::jpeg2000_prepared::Jpeg2000RejectionReason,
        message: String,
    },
    Internal(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WouldBlock => write!(f, "execution capacity is held by a pending owner"),
            Self::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported: {message}"),
            Self::ResourceLimit(message) => write!(f, "resource limit: {message}"),
            Self::Buffer(message) => write!(f, "buffer error: {message}"),
            Self::Io(message) => write!(f, "I/O error: {message}"),
            Self::CudaUnavailable(message) => write!(f, "CUDA unavailable: {message}"),
            Self::Cuda(message) => write!(f, "CUDA error: {message}"),
            Self::Jpeg2000Rejected { message, .. } => write!(f, "rejected: {message}"),
            Self::Internal(message) => write!(f, "internal error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The `cugeo_proj_error_code` values of cugeo-proj's
/// `include/cugeo/proj/proj.h`, named as the header names them without the
/// `CUGEO_PROJ_` prefix.
mod cugeo_proj_code {
    pub(super) const SUCCESS: u32 = 0;
    pub(super) const INVALID_ARGUMENT: u32 = 1;
    pub(super) const UNSUPPORTED: u32 = 2;
    pub(super) const PROJ_ERROR: u32 = 3;
    pub(super) const BUFFER_ERROR: u32 = 4;
    pub(super) const WORKSPACE_BUSY: u32 = 5;
    pub(super) const CUDA_UNAVAILABLE: u32 = 6;
    pub(super) const CUDA_ERROR: u32 = 7;
    pub(super) const CAPTURE_ERROR: u32 = 8;
    pub(super) const INVALID_CRS: u32 = 9;
    pub(super) const MISSING_RESOURCE: u32 = 10;
    pub(super) const PROJ_VERSION_REQUIRED: u32 = 11;
    pub(super) const OUT_OF_MEMORY: u32 = 12;
    pub(super) const RESOURCE_LIMIT: u32 = 13;
    pub(super) const INTERNAL_ERROR: u32 = 255;

    /// Every enumerator, by its full header name.
    #[cfg(test)]
    pub(super) const ALL: [(&str, u32); 15] = [
        ("CUGEO_PROJ_SUCCESS", SUCCESS),
        ("CUGEO_PROJ_INVALID_ARGUMENT", INVALID_ARGUMENT),
        ("CUGEO_PROJ_UNSUPPORTED", UNSUPPORTED),
        ("CUGEO_PROJ_PROJ_ERROR", PROJ_ERROR),
        ("CUGEO_PROJ_BUFFER_ERROR", BUFFER_ERROR),
        ("CUGEO_PROJ_WORKSPACE_BUSY", WORKSPACE_BUSY),
        ("CUGEO_PROJ_CUDA_UNAVAILABLE", CUDA_UNAVAILABLE),
        ("CUGEO_PROJ_CUDA_ERROR", CUDA_ERROR),
        ("CUGEO_PROJ_CAPTURE_ERROR", CAPTURE_ERROR),
        ("CUGEO_PROJ_INVALID_CRS", INVALID_CRS),
        ("CUGEO_PROJ_MISSING_RESOURCE", MISSING_RESOURCE),
        ("CUGEO_PROJ_PROJ_VERSION_REQUIRED", PROJ_VERSION_REQUIRED),
        ("CUGEO_PROJ_OUT_OF_MEMORY", OUT_OF_MEMORY),
        ("CUGEO_PROJ_RESOURCE_LIMIT", RESOURCE_LIMIT),
        ("CUGEO_PROJ_INTERNAL_ERROR", INTERNAL_ERROR),
    ];
}

/// Classifies a cugeo-proj status code into the raster error class.
///
/// `message` is the cugeo-proj error record's NUL-terminated message buffer;
/// its text is carried into the error and never read for classification.
/// Code 0 is success. Invalid arguments and CRS definitions PROJ refuses are
/// `InvalidArgument`; unsupported meaning, a missing grid or resource and a
/// PROJ build too old for the request are `Unsupported`; a concurrent plan
/// workspace is `InvalidArgument`; PROJ failures are `Io`; device memory
/// exhaustion and host preparation capacity are `ResourceLimit`; cugeo-proj's
/// internal error and codes this build does not know are `Internal`.
pub(crate) fn cugeo_proj_result(
    code: u32,
    message: &[std::ffi::c_char],
    operation: &str,
) -> Result<()> {
    use cugeo_proj_code::*;

    if code == SUCCESS {
        return Ok(());
    }
    let length = message
        .iter()
        .position(|value| *value == 0)
        .unwrap_or(message.len());
    // c_char and u8 have identical size/alignment and every bit pattern is valid.
    let bytes = unsafe { std::slice::from_raw_parts(message.as_ptr().cast::<u8>(), length) };
    let mut message = String::new();
    if let Some(capacity) = cugeo_proj_error_bytes(length, operation.len()) {
        if message.try_reserve_exact(capacity).is_ok() {
            use fmt::Write;
            let _ = write!(message, "{operation} failed with cugeo-proj code {code}: ");
            for chunk in bytes.utf8_chunks() {
                message.push_str(chunk.valid());
                if !chunk.invalid().is_empty() {
                    message.push('\u{fffd}');
                }
            }
        }
    }
    Err(match code {
        INVALID_ARGUMENT | INVALID_CRS | WORKSPACE_BUSY => Error::InvalidArgument(message),
        UNSUPPORTED | MISSING_RESOURCE | PROJ_VERSION_REQUIRED => Error::Unsupported(message),
        PROJ_ERROR => Error::Io(message),
        BUFFER_ERROR => Error::Buffer(message),
        OUT_OF_MEMORY | RESOURCE_LIMIT => Error::ResourceLimit(message),
        CUDA_UNAVAILABLE => Error::CudaUnavailable(message),
        CUDA_ERROR | CAPTURE_ERROR => Error::Cuda(message),
        INTERNAL_ERROR => Error::Internal(message),
        _ => Error::Internal(message),
    })
}

pub(crate) fn cugeo_proj_error_bytes(
    message_bytes: usize,
    operation_bytes: usize,
) -> Option<usize> {
    message_bytes
        .checked_mul('\u{fffd}'.len_utf8())?
        .checked_add(operation_bytes)?
        .checked_add(" failed with cugeo-proj code : ".len())?
        .checked_add(u32::MAX.ilog10() as usize + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn coordinate_diagnostics_preserve_lossy_utf8_and_error_class() {
        for bytes in [
            b"\xe5\x9c\xb0\xff\xe5\x9c\0guard".as_slice(),
            b"read failed\0guard".as_slice(),
        ] {
            let message: Vec<_> = bytes.iter().map(|b| *b as std::ffi::c_char).collect();
            let end = bytes.iter().position(|b| *b == 0).unwrap();
            for code in [3, 13] {
                let expected = format!(
                    "地図 read failed with cugeo-proj code {code}: {}",
                    String::from_utf8_lossy(&bytes[..end])
                );
                match cugeo_proj_result(code, &message, "地図 read") {
                    Err(Error::Io(actual)) if code == 3 => assert_eq!(actual, expected),
                    Err(Error::ResourceLimit(actual)) if code == 13 => assert_eq!(actual, expected),
                    other => panic!("coordinate failure class changed: {other:?}"),
                }
            }
        }
    }

    fn class(code: u32) -> &'static str {
        let message = [b'x' as std::ffi::c_char, 0, b'y' as std::ffi::c_char];
        match cugeo_proj_result(code, &message, "op") {
            Ok(()) => "ok",
            Err(Error::InvalidArgument(text)) => {
                assert_eq!(text, format!("op failed with cugeo-proj code {code}: x"));
                "invalid"
            }
            Err(Error::Unsupported(_)) => "unsupported",
            Err(Error::Io(_)) => "io",
            Err(Error::Buffer(_)) => "buffer",
            Err(Error::ResourceLimit(_)) => "resource",
            Err(Error::CudaUnavailable(_)) => "cuda-unavailable",
            Err(Error::Cuda(_)) => "cuda",
            Err(Error::Internal(_)) => "internal",
            Err(Error::WouldBlock) => "would-block",
            Err(Error::Jpeg2000Rejected { .. }) => "jpeg2000",
        }
    }

    /// The `cugeo_proj_error_code` enumerators of cugeo-proj's public header.
    fn header_error_codes() -> BTreeMap<String, u32> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cugeo-proj/include/cugeo/proj/proj.h"
        );
        let header = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read cugeo-proj header {path}: {error}"));
        let body = header
            .split_once("typedef enum cugeo_proj_error_code {")
            .and_then(|(_, rest)| rest.split_once("} cugeo_proj_error_code;"))
            .unwrap_or_else(|| panic!("{path} declares no cugeo_proj_error_code enum"))
            .0;
        let codes: BTreeMap<String, u32> = body
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                let (name, value) = entry
                    .split_once('=')
                    .unwrap_or_else(|| panic!("enumerator without an explicit value: {entry}"));
                let value = value
                    .trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("enumerator value is not a decimal: {entry}"));
                (name.trim().to_owned(), value)
            })
            .collect();
        assert!(
            !codes.is_empty(),
            "{path}: cugeo_proj_error_code has no enumerators"
        );
        codes
    }

    #[test]
    fn raster_codes_match_the_cugeo_proj_header() {
        let raster: BTreeMap<String, u32> = cugeo_proj_code::ALL
            .iter()
            .map(|(name, value)| ((*name).to_owned(), *value))
            .collect();
        assert_eq!(
            raster.len(),
            cugeo_proj_code::ALL.len(),
            "duplicate raster code name"
        );
        assert_eq!(raster, header_error_codes());
    }

    #[test]
    fn every_cugeo_proj_status_code_has_one_raster_class() {
        let expected = BTreeMap::from([
            ("CUGEO_PROJ_SUCCESS", "ok"),
            ("CUGEO_PROJ_INVALID_ARGUMENT", "invalid"),
            ("CUGEO_PROJ_UNSUPPORTED", "unsupported"),
            ("CUGEO_PROJ_PROJ_ERROR", "io"),
            ("CUGEO_PROJ_BUFFER_ERROR", "buffer"),
            ("CUGEO_PROJ_WORKSPACE_BUSY", "invalid"),
            ("CUGEO_PROJ_CUDA_UNAVAILABLE", "cuda-unavailable"),
            ("CUGEO_PROJ_CUDA_ERROR", "cuda"),
            ("CUGEO_PROJ_CAPTURE_ERROR", "cuda"),
            ("CUGEO_PROJ_INVALID_CRS", "invalid"),
            ("CUGEO_PROJ_MISSING_RESOURCE", "unsupported"),
            ("CUGEO_PROJ_PROJ_VERSION_REQUIRED", "unsupported"),
            ("CUGEO_PROJ_OUT_OF_MEMORY", "resource"),
            ("CUGEO_PROJ_RESOURCE_LIMIT", "resource"),
            ("CUGEO_PROJ_INTERNAL_ERROR", "internal"),
        ]);
        let header = header_error_codes();
        assert_eq!(
            expected.keys().copied().collect::<Vec<_>>(),
            header.keys().map(String::as_str).collect::<Vec<_>>(),
            "every header code has an expected raster class"
        );
        for (name, class_name) in expected {
            assert_eq!(class(header[name]), class_name, "{name}");
        }
        let unknown = (0..=u32::from(u8::MAX))
            .find(|code| !header.values().any(|value| value == code))
            .expect("an unassigned code");
        assert_eq!(
            class(unknown),
            "internal",
            "unknown cugeo-proj code {unknown}"
        );
    }
}
