// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Temporary directories that each test fixture owns alone.
//!
//! Test processes that share a temporary parent may report the same process
//! ID, for example from separate PID namespaces. A fixture therefore claims
//! its directory with `fs::create_dir`, which fails atomically on a name that
//! already exists, and moves to the next name. It never removes a path it did
//! not create.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// An empty directory that this value created and removes, with its content,
/// on drop.
pub(crate) struct TemporaryDirectory(PathBuf);

impl TemporaryDirectory {
    /// Create `cugeo-proj-{label}-{pid}-{n}` under `std::env::temp_dir()`.
    pub fn new(label: &str) -> Self {
        Self::new_in(&std::env::temp_dir(), label)
    }

    /// Create `cugeo-proj-{label}-{pid}-{n}` under `parent`, taking the first
    /// `n` from this process's counter whose name no other directory holds.
    /// Panics if `parent` does not exist or refuses the creation.
    pub fn new_in(parent: &Path, label: &str) -> Self {
        let process = std::process::id();
        loop {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!("cugeo-proj-{label}-{process}-{index}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => panic!("cannot create {}: {error}", path.display()),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn entries(path: &Path) -> Vec<(String, Vec<u8>)> {
        let mut entries: Vec<_> = fs::read_dir(path)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().into_string().unwrap(),
                    fs::read(entry.path()).unwrap(),
                )
            })
            .collect();
        entries.sort();
        entries
    }

    fn names(path: &Path) -> Vec<String> {
        fs::read_dir(path)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }

    #[test]
    fn fixtures_with_one_label_and_process_own_separate_directories() {
        let parent = TemporaryDirectory::new("ownership-parent");
        let first = TemporaryDirectory::new_in(parent.path(), "fixture");
        fs::write(first.path().join("grid.tif"), b"first").unwrap();
        let second = TemporaryDirectory::new_in(parent.path(), "fixture");
        fs::write(second.path().join("grid.tif"), b"second").unwrap();

        assert_ne!(first.path(), second.path());
        assert_eq!(
            entries(first.path()),
            [("grid.tif".into(), b"first".to_vec())]
        );
        assert_eq!(
            entries(second.path()),
            [("grid.tif".into(), b"second".to_vec())]
        );

        let first_path = first.path().to_path_buf();
        drop(first);
        assert!(!first_path.exists());
        assert_eq!(
            entries(second.path()),
            [("grid.tif".into(), b"second".to_vec())]
        );

        let second_path = second.path().to_path_buf();
        drop(second);
        assert!(!second_path.exists());
        assert!(names(parent.path()).is_empty());
    }

    #[test]
    fn a_fixture_skips_and_keeps_directories_it_did_not_create() {
        let parent = TemporaryDirectory::new("foreign-parent");
        let process = std::process::id();
        let start = NEXT.load(Ordering::Relaxed);
        let foreign: Vec<_> = (start..start + 64)
            .map(|index| format!("cugeo-proj-fixture-{process}-{index}"))
            .chain([format!("cugeo-proj-fixture-{process}")])
            .map(|name| parent.path().join(name))
            .collect();
        for path in &foreign {
            fs::create_dir(path).unwrap();
            fs::write(path.join("grid.tif"), b"foreign").unwrap();
        }

        let fixture = TemporaryDirectory::new_in(parent.path(), "fixture");
        assert!(!foreign.iter().any(|path| path == fixture.path()));
        assert!(entries(fixture.path()).is_empty());
        drop(fixture);

        for path in &foreign {
            assert_eq!(entries(path), [("grid.tif".into(), b"foreign".to_vec())]);
        }
    }

    #[test]
    fn concurrent_fixtures_keep_their_content_until_each_drops() {
        let parent = Arc::new(TemporaryDirectory::new("concurrent-parent"));
        let creators: Vec<_> = (0..8)
            .map(|thread| {
                let parent = Arc::clone(&parent);
                std::thread::spawn(move || {
                    let fixture = TemporaryDirectory::new_in(parent.path(), "fixture");
                    let content = thread.to_string().into_bytes();
                    fs::write(fixture.path().join("grid.tif"), &content).unwrap();
                    (fixture, content)
                })
            })
            .collect();
        let (dropped, kept): (Vec<_>, Vec<_>) = creators
            .into_iter()
            .map(|creator| creator.join().unwrap())
            .enumerate()
            .partition(|(index, _)| index % 2 == 0);
        for (_, (fixture, content)) in dropped.iter().chain(&kept) {
            assert_eq!(
                entries(fixture.path()),
                [("grid.tif".into(), content.clone())]
            );
        }

        let droppers: Vec<_> = dropped
            .into_iter()
            .map(|(_, (fixture, _))| {
                let path = fixture.path().to_path_buf();
                (path, std::thread::spawn(move || drop(fixture)))
            })
            .collect();
        for (path, dropper) in droppers {
            dropper.join().unwrap();
            assert!(!path.exists());
        }
        for (_, (fixture, content)) in &kept {
            assert_eq!(
                entries(fixture.path()),
                [("grid.tif".into(), content.clone())]
            );
        }
        assert_eq!(names(parent.path()).len(), kept.len());
        drop(kept);
        assert!(names(parent.path()).is_empty());
    }
}
