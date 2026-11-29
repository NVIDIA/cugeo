// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// Metadata version of an immutable local file; capturing it never reads content.
/// Keep the file immutable while leased. Replacement changes the inode/version.
#[derive(Clone, Debug)]
pub struct FileIdentity {
    path: PathBuf,
    probe: PathBuf,
    version: [u64; 7],
}
impl PartialEq for FileIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.version == other.version
    }
}
impl Eq for FileIdentity {}
impl std::hash::Hash for FileIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&(&self.path, self.version), state);
    }
}
impl FileIdentity {
    pub fn capture(path: &Path) -> Result<Self> {
        let probe = std::path::absolute(path).map_err(|e| Error::Io(e.to_string()))?;
        let path = probe.canonicalize().map_err(|e| Error::Io(e.to_string()))?;
        let m = path.metadata().map_err(|e| Error::Io(e.to_string()))?;
        Ok(Self {
            path,
            probe,
            version: [
                m.dev(),
                m.ino(),
                m.len(),
                m.mtime() as u64,
                m.mtime_nsec() as u64,
                m.ctime() as u64,
                m.ctime_nsec() as u64,
            ],
        })
    }
    pub fn unchanged(&self) -> Result<()> {
        if Self::capture(&self.probe)? != *self {
            return Err(Error::InvalidArgument(
                "immutable resource changed during preparation".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aliases_share_identity_but_retargeted_source_cannot_publish() {
        let root = std::env::temp_dir().join(format!(
            "cugeo-file-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let a = root.join("a");
        let b = root.join("b");
        let alias = root.join("alias");
        std::fs::write(&a, [1]).unwrap();
        std::fs::write(&b, [2]).unwrap();
        std::os::unix::fs::symlink(&a, &alias).unwrap();
        let captured = FileIdentity::capture(&alias).unwrap();
        assert_eq!(captured, FileIdentity::capture(&a).unwrap());
        std::fs::remove_file(&alias).unwrap();
        std::os::unix::fs::symlink(&b, &alias).unwrap();
        assert!(matches!(
            captured.unchanged(),
            Err(Error::InvalidArgument(_))
        ));
        FileIdentity::capture(&a).unwrap().unchanged().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
