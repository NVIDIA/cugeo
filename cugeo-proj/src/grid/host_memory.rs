// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host memory available to this process, for admitting decoded grid storage
//! before it is committed. An overcommitting allocator accepts a reservation
//! that touching the pages later cannot satisfy, so admission reads the
//! kernel's estimate instead of trusting the reservation.
//!
//! The bound is the smaller of `MemAvailable` in `/proc/meminfo` and the
//! headroom (`memory.max - memory.current`) of the process's cgroup v2 group
//! and each ancestor up to and including the mount root, which in a cgroup
//! namespace carries the container's limit. A group without `memory.max`, or
//! with `max`, adds no bound, nor does a process outside a mounted cgroup v2
//! hierarchy. An unreadable or malformed `/proc/meminfo`, a malformed
//! `memory.max`, or a finite `memory.max` without a readable `memory.current`
//! is an error. Queries use fixed stack storage and allocate nothing.

use crate::{Error, Result};
use std::ffi::OsStr;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Bytes of host memory this process can still commit.
pub(super) fn available_bytes() -> Result<usize> {
    available_under(b"")
}

/// [`available_bytes`] with `/proc` and `/sys` read beneath `root`.
fn available_under(root: &[u8]) -> Result<usize> {
    let mut storage = [0u8; 8192];
    let available = read(&[root, b"/proc/meminfo"], &mut storage)?
        .and_then(mem_available)
        .ok_or_else(|| failure("/proc/meminfo has no valid MemAvailable"))?;
    Ok(cgroup_headroom(root)?.map_or(available, |headroom| headroom.min(available)))
}

fn failure(detail: impl std::fmt::Display) -> Error {
    Error::Io(format!("host memory admission: {detail}"))
}

/// `MemAvailable` in bytes from the text of `/proc/meminfo`.
fn mem_available(meminfo: &[u8]) -> Option<usize> {
    let line = meminfo
        .split(|byte| *byte == b'\n')
        .find_map(|line| line.strip_prefix(b"MemAvailable:"))?;
    let mut words = std::str::from_utf8(line).ok()?.split_ascii_whitespace();
    let kilobytes = words.next()?.parse::<usize>().ok()?;
    (words.next() == Some("kB") && words.next().is_none())
        .then(|| kilobytes.checked_mul(1024))
        .flatten()
}

/// The smallest headroom over the process's group and its ancestors up to
/// the mount root; `None` when no group in the chain has a limit.
fn cgroup_headroom(root: &[u8]) -> Result<Option<usize>> {
    let mut storage = [0u8; 4096];
    let Some(relative) = read(&[root, b"/proc/self/cgroup"], &mut storage)?.and_then(|text| {
        text.split(|byte| *byte == b'\n')
            .find_map(|line| line.strip_prefix(b"0::"))
            .filter(|path| path.starts_with(b"/"))
    }) else {
        return Ok(None);
    };
    let mount = [root, b"/sys/fs/cgroup"];
    let mut group = relative.strip_suffix(b"/").unwrap_or(relative);
    let mut headroom: Option<usize> = None;
    loop {
        if let Some(limit) = group_headroom(&[mount[0], mount[1], group])? {
            headroom = Some(headroom.map_or(limit, |bound| bound.min(limit)));
        }
        if group.is_empty() {
            return Ok(headroom);
        }
        group = &group[..group.iter().rposition(|byte| *byte == b'/').unwrap_or(0)];
    }
}

fn group_headroom(group: &[&[u8]; 3]) -> Result<Option<usize>> {
    let mut storage = [0u8; 64];
    let number = |text: &[u8], file: &str| {
        std::str::from_utf8(text)
            .ok()
            .and_then(|text| text.trim().parse::<usize>().ok())
            .ok_or_else(|| failure(format_args!("malformed cgroup {file}")))
    };
    let Some(limit) = read(
        &[group[0], group[1], group[2], b"/memory.max"],
        &mut storage,
    )?
    else {
        return Ok(None);
    };
    if limit.trim_ascii() == b"max" {
        return Ok(None);
    }
    let limit = number(limit, "memory.max")?;
    let current = read(
        &[group[0], group[1], group[2], b"/memory.current"],
        &mut storage,
    )?
    .ok_or_else(|| failure("cgroup memory.max without memory.current"))?;
    Ok(Some(
        limit.saturating_sub(number(current, "memory.current")?),
    ))
}

/// The whole contents of the concatenated path; `None` when it does not
/// exist. Any other failure, or contents that overflow `storage`, is an error.
fn read<'a>(parts: &[&[u8]], storage: &'a mut [u8]) -> Result<Option<&'a [u8]>> {
    let mut path = [0u8; 4096];
    let mut length = 0;
    for part in parts {
        let end = length + part.len();
        path.get_mut(length..end)
            .ok_or_else(|| failure("cgroup path exceeds fixed query storage"))?
            .copy_from_slice(part);
        length = end;
    }
    let path = Path::new(OsStr::from_bytes(&path[..length]));
    let error = |error: std::io::Error| failure(format_args!("{}: {error}", path.display()));
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(other) => return Err(error(other)),
    };
    let mut filled = 0;
    while filled < storage.len() {
        match file.read(&mut storage[filled..]) {
            Ok(0) => return Ok(Some(&storage[..filled])),
            Ok(count) => filled += count,
            Err(interrupted) if interrupted.kind() == std::io::ErrorKind::Interrupted => {}
            Err(other) => return Err(error(other)),
        }
    }
    Err(failure(format_args!(
        "{} exceeds fixed query storage",
        path.display()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_directory::TemporaryDirectory;
    use std::fs;

    const MEMINFO: &str = "MemTotal: 64 kB\nMemAvailable:    1024 kB\n";

    /// A fake `/proc` and `/sys/fs/cgroup` under a temporary directory, with
    /// `(group, memory.max, memory.current)` files; `None` omits a file.
    fn host(groups: &[(&str, Option<&str>, Option<&str>)]) -> TemporaryDirectory {
        let directory = TemporaryDirectory::new("host-memory");
        let root = directory.path();
        fs::create_dir_all(root.join("proc/self")).unwrap();
        fs::write(root.join("proc/meminfo"), MEMINFO).unwrap();
        fs::write(root.join("proc/self/cgroup"), "0::/a/b\n").unwrap();
        for (group, limit, current) in groups {
            let path = root.join("sys/fs/cgroup").join(group);
            fs::create_dir_all(&path).unwrap();
            for (file, value) in [("memory.max", limit), ("memory.current", current)] {
                if let Some(value) = value {
                    fs::write(path.join(file), format!("{value}\n")).unwrap();
                }
            }
        }
        directory
    }

    fn available(directory: &TemporaryDirectory) -> Result<usize> {
        available_under(directory.path().as_os_str().as_bytes())
    }

    #[test]
    fn the_smallest_cgroup_headroom_bounds_available_memory() {
        let unlimited = [("a/b", Some("max"), Some("4096")), ("a", None, None)];
        for (mount_root, expected) in [
            ((Some("16384"), Some("4096")), 12288),
            ((Some("max"), Some("4096")), 1 << 20),
            ((None, None), 1 << 20),
        ] {
            let mut groups = unlimited.to_vec();
            groups.push(("", mount_root.0, mount_root.1));
            assert_eq!(
                available(&host(&groups)).unwrap(),
                expected,
                "{mount_root:?}"
            );
        }
        let nested = host(&[
            ("a/b", Some("8192"), Some("6144")),
            ("a", Some("1048576"), Some("0")),
            ("", None, None),
        ]);
        assert_eq!(available(&nested).unwrap(), 2048);
        let outside = host(&[]);
        fs::write(outside.path().join("proc/self/cgroup"), "4:memory:/a\n").unwrap();
        assert_eq!(available(&outside).unwrap(), 1 << 20);
    }

    #[test]
    fn unreadable_or_malformed_memory_facts_fail_admission() {
        for (label, groups) in [
            ("missing current", [("a/b", Some("65536"), None)]),
            ("malformed current", [("a/b", Some("65536"), Some("lots"))]),
            ("malformed max", [("a/b", Some("-1"), Some("0"))]),
        ] {
            assert!(
                matches!(available(&host(&groups)), Err(Error::Io(_))),
                "{label}"
            );
        }
        for meminfo in [
            &b"MemFree: 3 kB\n"[..],
            b"MemAvailable: 4 MB\n",
            b"MemAvailable: x kB\n",
            b"MemAvailable: 4 kB extra\n",
            b"MemAvailable: 18446744073709551615 kB\n",
        ] {
            let directory = host(&[]);
            fs::write(directory.path().join("proc/meminfo"), meminfo).unwrap();
            assert!(matches!(available(&directory), Err(Error::Io(_))));
        }
        let absent = host(&[]);
        fs::remove_file(absent.path().join("proc/meminfo")).unwrap();
        assert!(matches!(available(&absent), Err(Error::Io(_))));
    }

    #[test]
    fn this_host_reports_available_memory() {
        assert!(available_bytes().unwrap() > 0);
    }
}
