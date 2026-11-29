// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::proj::crs::preparation::{heap_fields, Preparation};
use crate::{Error, Result};
use std::path::{Path, PathBuf};

/// A local directory that holds every grid a resolution may use.
///
/// PROJ's grid search is confined to this directory. It is never extended
/// with PROJ's default data directories or a network source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDirectory {
    path: PathBuf,
}

heap_fields!(ResourceDirectory => path);

include!(concat!(env!("OUT_DIR"), "/path_workspace.rs"));

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn realpath(
        path: *const std::ffi::c_char,
        output: *mut std::ffi::c_char,
    ) -> *mut std::ffi::c_char;
}

impl ResourceDirectory {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        Self::new_in(path.as_ref(), &Preparation::new(None, 0)?)
    }

    pub(crate) fn new_in(path: &Path, budget: &Preparation) -> Result<Self> {
        budget.scoped(|| {
            let canonical = canonical_path(path, budget, |error| {
                budget.error(
                    Error::InvalidArgument,
                    format_args!(
                        "resource directory {} is not accessible: {error}",
                        path.display()
                    ),
                )
            })?;
            // The filesystem call may need a NUL-terminated path in addition
            // to the retained canonical bytes.
            budget.check(
                canonical
                    .as_os_str()
                    .len()
                    .checked_add(1)
                    .ok_or_else(crate::proj::crs::preparation::exhausted)?,
            )?;
            if !canonical.is_dir() {
                return Err(budget.error(
                    Error::InvalidArgument,
                    format_args!("resource directory {} is not a directory", path.display()),
                ));
            }
            Ok(Self { path: canonical })
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub(crate) fn canonical_path(
    path: &Path,
    budget: &Preparation,
    failure: impl Fn(std::io::Error) -> Error,
) -> Result<PathBuf> {
    #[cfg(target_os = "linux")]
    if PATH_WORKSPACE_BYTES != 0 {
        use std::os::unix::ffi::OsStringExt;
        return budget.scoped(|| {
            if path.as_os_str().as_encoded_bytes().contains(&0) {
                return Err(failure(std::io::ErrorKind::InvalidInput.into()));
            }
            let input = budget.c_string(
                path.as_os_str().as_encoded_bytes(),
                "resource directory path",
            )?;
            // POSIX realpath requires a caller buffer of PATH_MAX bytes.
            let mut output = [0u8; PATH_WORKSPACE_BYTES];
            if unsafe { realpath(input.as_ptr(), output.as_mut_ptr().cast()) }.is_null() {
                return Err(failure(std::io::Error::last_os_error()));
            }
            let length = output.iter().position(|byte| *byte == 0).ok_or_else(|| {
                budget.error(Error::Io, format_args!("unterminated canonical path"))
            })?;
            let mut bytes = budget.vector(length)?;
            bytes.extend_from_slice(&output[..length]);
            Ok(PathBuf::from(std::ffi::OsString::from_vec(bytes)))
        });
    }
    if budget.limited() {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "missing capability: native bounded canonical-path workspace is unavailable"
            ),
        ));
    }
    let canonical = path.canonicalize().map_err(failure)?;
    budget.retain(canonical.capacity())?;
    Ok(canonical)
}

impl super::Resolution {
    /// Read, verify, and decode every grid of the selected operation.
    ///
    /// When `expected` is given, each grid must match its recorded SHA-256
    /// digest. Missing, escaping, changed, malformed, and unsupported grids
    /// fail here, before any execution.
    pub fn prepare_grids(
        &self,
        expected: Option<&[super::GridDigest]>,
    ) -> Result<Vec<crate::grid::PreparedGrid>> {
        self.prepare_grids_in(expected, &Preparation::new(None, 0)?)
    }

    pub(crate) fn prepare_grids_in(
        &self,
        expected: Option<&[super::GridDigest]>,
        budget: &Preparation,
    ) -> Result<Vec<crate::grid::PreparedGrid>> {
        budget.try_collect(self.selected.grids.iter().map(|grid| {
            let directory = self.resource_directory.as_deref().ok_or_else(|| {
                budget.error(
                    Error::MissingResource,
                    format_args!("grid {} needs a resource directory", grid.name),
                )
            })?;
            let missing = || {
                budget.error(
                    Error::MissingResource,
                    format_args!(
                        "grid {} is not present in the resource directory {}",
                        grid.name,
                        directory.display()
                    ),
                )
            };
            let path = grid.path.as_deref().ok_or_else(missing)?;
            budget.check(
                path.as_os_str()
                    .len()
                    .checked_add(1)
                    .ok_or_else(crate::proj::crs::preparation::exhausted)?,
            )?;
            if !path.is_file() {
                return Err(missing());
            }
            let digest = match expected {
                None => None,
                Some(digests) => Some(
                    digests
                        .iter()
                        .find(|digest| digest.name == grid.name)
                        .map(|digest| digest.sha256.as_str())
                        .ok_or_else(|| {
                            budget.error(
                                Error::Unsupported,
                                format_args!("the record has no digest for grid {}", grid.name),
                            )
                        })?,
                ),
            };
            crate::grid::prepare_grid(&grid.name, path, directory, digest, budget)
        }))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::test_directory::TemporaryDirectory;
    use std::os::unix::ffi::OsStringExt;
    use std::os::unix::fs::symlink;

    #[test]
    fn canonical_paths_preserve_os_bytes_and_refuse_before_owned_growth() {
        assert_ne!(
            PATH_WORKSPACE_BYTES, 0,
            "bounded native path workspace unavailable"
        );
        let fixture = TemporaryDirectory::new("admitted-resource-paths");
        for name in [
            std::ffi::OsString::from("地図 échelle"),
            std::ffi::OsString::from_vec(vec![b'r', 0xff]),
        ] {
            let target = fixture.path().join(name);
            std::fs::create_dir(&target).unwrap();
            let alias = target.with_extension("alias");
            symlink(&target, &alias).unwrap();
            let expected = std::fs::canonicalize(&alias).unwrap();
            let budget = Preparation::new(Some(1 << 20), 0).unwrap();
            let actual = ResourceDirectory::new_in(&alias, &budget).unwrap();
            assert_eq!(actual.path(), expected);
            assert!(budget.facts().peak_bytes <= 1 << 20);
            let empty = Preparation::new(Some(0), 0).unwrap();
            let (result, allocations) =
                crate::test_allocations::allocations(|| ResourceDirectory::new_in(&alias, &empty));
            assert!(matches!(result, Err(Error::ResourceLimit(_))));
            assert_eq!(
                allocations, 0,
                "a zero requested-storage cap admits no owned allocation"
            );
        }
        let file = fixture.path().join("ordinary-file");
        std::fs::write(&file, b"file").unwrap();
        for path in [file, fixture.path().join("missing-directory")] {
            let budget = Preparation::new(Some(1 << 20), 0).unwrap();
            assert!(matches!(
                ResourceDirectory::new_in(&path, &budget),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}
