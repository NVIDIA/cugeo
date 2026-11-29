// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::data::c_abi::CugeoGeometryCudfFileStamp;
use crate::file_query::{BoundQuery, FileQueryError, PlannedFileQuery};
use crate::grouped_request::GroupedSourceCatalog;
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, fs, io::Write, os::unix::fs::MetadataExt};

pub(super) const PLAN_ENTRIES: usize = 16;
const PLAN_BYTES: usize = 1024 * 1024;
const FOOTER_ENTRIES: usize = 32;
const FOOTER_FILE_BYTES: u64 = 64 * 1024 * 1024;
const SOURCE_FILES: usize = 4096;

/// Snapshot the native Parquet reader's flat dataset, or a single file. Failure
/// disables reuse; the ordinary reader owns the error. Directory membership is
/// part of identity, so adding or removing a part invalidates the snapshot.
pub(super) fn parquet_identity(path: &Path) -> Option<Vec<PathBuf>> {
    let absolute = std::path::absolute(path).ok()?;
    let path = absolute.as_path();
    let paths = if fs::metadata(path).ok()?.is_dir() {
        let mut paths = Vec::new();
        for entry in fs::read_dir(path).ok()? {
            let path = entry.ok()?.path();
            if path
                .extension()
                .is_some_and(|extension| extension == "parquet")
                && fs::metadata(&path).ok()?.is_file()
            {
                paths.push(path);
                if paths.len() > SOURCE_FILES {
                    return None;
                }
            }
        }
        paths.sort();
        if paths.is_empty() {
            return None;
        }
        paths
    } else {
        vec![path.to_owned()]
    };
    Some(paths)
}

fn native_stamp(
    source: &NativeParquetSourceHandle,
    index: usize,
) -> Option<CugeoGeometryCudfFileStamp> {
    let mut stamp = CugeoGeometryCudfFileStamp::new();
    let mut diagnostic = new_diagnostic();
    // SAFETY: the source and initialized output records remain live for the call.
    let status = unsafe {
        (source.image.symbols.parquet_source_get_file_stamp)(
            source.raw,
            index as u64,
            &mut stamp,
            &mut diagnostic,
        )
    };
    (status == CUGEO_GEOMETRY_CUDF_SUCCESS).then_some(stamp)
}

fn footer_matches(source: &NativeParquetSourceHandle, files: &[PathBuf]) -> bool {
    files.iter().enumerate().all(|(index, path)| {
        let Some(stamp) = native_stamp(source, index) else {
            return false;
        };
        let Ok(metadata) = fs::metadata(path) else {
            return false;
        };
        stamp.device == metadata.dev()
            && stamp.inode == metadata.ino()
            && stamp.size_bytes == metadata.len()
            && i128::from(stamp.modified_ns)
                == i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec())
            && i128::from(stamp.changed_ns)
                == i128::from(metadata.ctime()) * 1_000_000_000 + i128::from(metadata.ctime_nsec())
    })
}

struct FooterEntry {
    path: PathBuf,
    files: Vec<PathBuf>,
    size: u64,
    source: Rc<NativeParquetSourceHandle>,
}

/// Context-local metadata reuse. LRU eviction retains at most 16 verified
/// preparations, each admitted from at most 1 MiB of canonical wire/options
/// and planning facts, under the compiler's graph/field limits. Entries retain
/// projections, physical programs and descriptors, never source tables or
/// execution values. At most 16 compiled native programs share that bound.
///
/// The footer LRU retains at most 32 Parquet sources whose combined file sizes
/// are at most 64 MiB, with at most 4096 files per source; parsed metadata and
/// datasources stay with those handles. Larger inputs use the ordinary reader.
/// Every lookup checks dataset membership and compares current file identity
/// with the native handle's device, inode, size, mtime and ctime stamps.
/// This is metadata identity, not a content snapshot or concurrent-write guard.
/// Eviction releases only the cache's references; active reads retain theirs.
#[derive(Default)]
pub(super) struct WarmCache {
    plans: VecDeque<(String, PlannedFileQuery<()>)>,
    footers: VecDeque<FooterEntry>,
    pub(super) active: Option<String>,
}

impl WarmCache {
    pub(super) fn footer(
        &mut self,
        path: &Path,
        files: &[PathBuf],
    ) -> Option<Rc<NativeParquetSourceHandle>> {
        let position = self.footers.iter().position(|entry| entry.path == path)?;
        let entry = self.footers.remove(position)?;
        if entry.files != files || !footer_matches(&entry.source, files) {
            return None;
        }
        let source = Rc::clone(&entry.source);
        self.footers.push_back(entry);
        Some(source)
    }

    pub(super) fn retain_footer(
        &mut self,
        path: &Path,
        files: Vec<PathBuf>,
        source: Rc<NativeParquetSourceHandle>,
    ) {
        let mut info = parquet_source_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source and initialized output records remain live for the call.
        let status = unsafe {
            (source.image.symbols.parquet_source_get_info)(source.raw, &mut info, &mut diagnostic)
        };
        if status != CUGEO_GEOMETRY_CUDF_SUCCESS || info.file_count != files.len() as u64 {
            return;
        }
        let size = (0..files.len()).try_fold(0u64, |sum, index| {
            sum.checked_add(native_stamp(&source, index)?.size_bytes)
        });
        let Some(size) = size.filter(|size| *size <= FOOTER_FILE_BYTES) else {
            return;
        };
        let mut retained: u64 = self.footers.iter().map(|entry| entry.size).sum();
        while self.footers.len() >= FOOTER_ENTRIES || retained + size > FOOTER_FILE_BYTES {
            let Some(entry) = self.footers.pop_front() else {
                break;
            };
            retained -= entry.size;
        }
        self.footers.push_back(FooterEntry {
            path: path.to_owned(),
            files,
            size,
            source,
        });
    }

    pub(super) fn prepare<C: GroupedSourceCatalog<Source = crate::source::BoundParquetSource>>(
        &mut self,
        request: &BoundQuery,
        sources: &C,
        backend: CugeoGeometryCudfDigest256,
    ) -> Result<PlannedFileQuery<C::Source>, FileQueryError> {
        self.active = None;
        let key = preparation_key(request, sources, backend);
        self.active = key.clone();
        if let Some(key) = &key {
            if let Some(position) = self.plans.iter().position(|(identity, _)| identity == key) {
                let entry = self.plans.remove(position).expect("located entry");
                let planned = entry
                    .1
                    .map_sources(|projection| sources.resolve(projection.relation()));
                self.plans.push_back(entry);
                if let Some(planned) = planned {
                    profile_preparation(true);
                    return Ok(planned);
                }
            }
        }
        let planned = crate::file_query::prepare_bound_query(request, sources, backend)?;
        if let Some(key) = key {
            if self.plans.len() >= PLAN_ENTRIES {
                self.plans.pop_front();
            }
            self.plans.push_back((
                key,
                planned.map_sources(|_| Some(())).expect("source-free plan"),
            ));
        }
        profile_preparation(false);
        Ok(planned)
    }
}

fn preparation_key<C: GroupedSourceCatalog<Source = crate::source::BoundParquetSource>>(
    request: &BoundQuery,
    sources: &C,
    backend: CugeoGeometryCudfDigest256,
) -> Option<String> {
    let facts = crate::file_query::source_metadata(&request.plan, sources)
        .ok()?
        .metadata;
    let mut key = KeyDigest::default();
    // Include the supplied declarations as well as the bound plan: a hit must
    // carry the same declaration/environment pair that preparation validated.
    serde_json::to_writer(
        &mut key,
        &(
            "spatial-execution/preparation",
            &request.plan,
            &request.declarations,
            &request.semantics,
            facts,
            backend.bytes,
        ),
    )
    .ok()?;
    write!(key, "{:?}", request.options).ok()?;
    Some(format!("{:x}", key.digest.finalize()))
}

/// Hashes key input as it is written and fails once it exceeds `PLAN_BYTES`,
/// so an oversized request stops serializing without buffering its key.
#[derive(Default)]
struct KeyDigest {
    digest: Sha256,
    written: usize,
}

impl Write for KeyDigest {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.written = self.written.saturating_add(bytes.len());
        if self.written > PLAN_BYTES {
            return Err(std::io::ErrorKind::FileTooLarge.into());
        }
        self.digest.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn profile_preparation(reused: bool) {
    if query_profile_enabled() {
        eprintln!("{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"prepared_plan\",\"reused\":{reused}}}");
    }
}

#[cfg(test)]
#[path = "warm_tests.rs"]
mod tests;
