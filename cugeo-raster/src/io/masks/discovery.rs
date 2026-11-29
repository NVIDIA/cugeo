// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tiff::writer_session::{writer_path_suffix, writer_vec};
use crate::tiff::MAX_METADATA_VALUE_BYTES;
use crate::Error;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub(crate) enum MaskDiscoveryFailure {
    Io(String),
    Unsupported(String),
    Resource(String),
}

impl std::fmt::Display for MaskDiscoveryFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(message) | Self::Unsupported(message) | Self::Resource(message) => {
                formatter.write_str(message)
            }
        }
    }
}

impl From<Error> for MaskDiscoveryFailure {
    fn from(error: Error) -> Self {
        match error {
            Error::ResourceLimit(message) => Self::Resource(message),
            Error::Unsupported(message) => Self::Unsupported(message),
            error => Self::Io(error.to_string()),
        }
    }
}

impl MaskDiscoveryFailure {
    pub(crate) fn error(&self) -> Error {
        match self {
            Self::Io(message) => Error::Io(message.clone()),
            Self::Unsupported(message) => Error::Unsupported(message.clone()),
            Self::Resource(message) => Error::ResourceLimit(message.clone()),
        }
    }
}

pub(crate) struct MaskPath {
    pub(crate) path: PathBuf,
    _lease: Option<crate::MemoryAdmissionLease>,
}

pub(crate) fn appended_path(path: &Path, suffix: &str) -> Result<MaskPath, MaskDiscoveryFailure> {
    let (path, lease) = writer_path_suffix(path, suffix).map_err(MaskDiscoveryFailure::from)?;
    Ok(MaskPath {
        path,
        _lease: lease,
    })
}

/// Captures validity-relevant PAM presence. Path and input buffers use active
/// writer admission; roxmltree-private storage is unobservable and excluded.
pub(crate) fn inspect_pam_validity(path: &Path) -> std::result::Result<bool, MaskDiscoveryFailure> {
    let guarded_path = appended_path(path, ".aux.xml")?;
    let path = &guarded_path.path;
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(MaskDiscoveryFailure::Io(format!(
                "open {}: {error}",
                path.display()
            )))
        }
    };
    let mut text = writer_vec(0).map_err(MaskDiscoveryFailure::from)?;
    let mut input = file.take(MAX_METADATA_VALUE_BYTES as u64 + 1);
    let mut chunk = [0_u8; 8192];
    loop {
        let count = match input.read(&mut chunk) {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(MaskDiscoveryFailure::Io(format!(
                    "read {}: {error}",
                    path.display()
                )))
            }
        };
        if count == 0 {
            break;
        }
        if text.len() > MAX_METADATA_VALUE_BYTES - count {
            return Err(MaskDiscoveryFailure::Resource(
                "resource limit: PAM metadata size".into(),
            ));
        }
        text.extend_from_slice(&chunk[..count])
            .map_err(MaskDiscoveryFailure::from)?;
    }
    let text = std::str::from_utf8(&text)
        .map_err(|error| MaskDiscoveryFailure::Io(format!("read {}: {error}", path.display())))?;
    let doc = crate::io::gdal_metadata::document(text).map_err(|error| match error {
        Error::Unsupported(message) => MaskDiscoveryFailure::Unsupported(message),
        Error::ResourceLimit(message) => MaskDiscoveryFailure::Resource(message),
        error => MaskDiscoveryFailure::Io(error.to_string()),
    })?;
    Ok(doc.descendants().any(|node| {
        node.is_element()
            && (matches!(
                node.tag_name().name(),
                "NoDataValue" | "MaskBand" | "ColorInterp"
            ) || node
                .attribute("key")
                .is_some_and(|key| key.eq_ignore_ascii_case("NODATA_VALUES")))
    }))
}

pub(crate) fn mask_sidecar_path(
    path: &Path,
) -> Option<std::result::Result<MaskPath, MaskDiscoveryFailure>> {
    for suffix in [".msk", ".MSK"] {
        let candidate = match appended_path(path, suffix) {
            Ok(path) => path,
            Err(error) => return Some(Err(error)),
        };
        match std::fs::symlink_metadata(&candidate.path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Some(Err(MaskDiscoveryFailure::Io(format!(
                    "inspect {}: {error}",
                    candidate.path.display()
                ))))
            }
            Ok(_) => return Some(Ok(candidate)),
        }
    }
    None
}

#[cfg(test)]
mod discovery_tests;
