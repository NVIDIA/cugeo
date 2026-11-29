// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Debug)]
#[cfg(feature = "gds")]
pub(crate) struct GdsTile {
    pub(crate) file: File,
    pub(crate) source_device: u64,
    pub(crate) source_inode: u64,
    pub(crate) image_index: usize,
    pub(crate) chunk_index: usize,
    pub(crate) block_x: usize,
    pub(crate) block_y: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) bands: usize,
    pub(crate) sample_type: NativeSampleType,
    pub(crate) file_offset: u64,
    pub(crate) byte_count: u64,
}

#[cfg(all(target_os = "linux", feature = "gds"))]
const LINUX_O_DIRECT: i32 = 0o40000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg(all(target_os = "linux", feature = "gds"))]
struct GdsSourceIdentity {
    device: u64,
    inode: u64,
    length: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
    changed_seconds: i64,
    changed_nanoseconds: i64,
    link_count: u64,
}

#[cfg(all(target_os = "linux", feature = "gds"))]
impl GdsSourceIdentity {
    fn read(file: &File, label: &str) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;

        let metadata = file
            .metadata()
            .map_err(|error| Error::Io(format!("inspect {label}: {error}")))?;
        Ok(Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            length: metadata.size(),
            modified_seconds: metadata.mtime(),
            modified_nanoseconds: metadata.mtime_nsec(),
            changed_seconds: metadata.ctime(),
            changed_nanoseconds: metadata.ctime_nsec(),
            link_count: metadata.nlink(),
        })
    }

    fn matches_post_parse(self, expected: Self) -> bool {
        if self == expected {
            return true;
        }
        let pathname_unlinked =
            expected.link_count > 0 && self.link_count.checked_add(1) == Some(expected.link_count);
        pathname_unlinked
            && self.device == expected.device
            && self.inode == expected.inode
            && self.length == expected.length
            && self.modified_seconds == expected.modified_seconds
            && self.modified_nanoseconds == expected.modified_nanoseconds
    }
}

#[derive(Debug)]
#[cfg(all(target_os = "linux", feature = "gds"))]
struct GdsTransport {
    file: Option<File>,
    identity: Option<GdsSourceIdentity>,
    process_id: u32,
    unavailable_reason: String,
}

#[cfg(all(target_os = "linux", feature = "gds"))]
impl GdsTransport {
    fn acquire(path: &Path, parser_file: &File) -> Self {
        use std::fs::OpenOptions;
        use std::os::unix::fs::OpenOptionsExt;

        let unavailable = |reason: String| Self {
            file: None,
            identity: None,
            process_id: std::process::id(),
            unavailable_reason: reason,
        };
        let parser_identity = match GdsSourceIdentity::read(parser_file, "parser TIFF descriptor") {
            Ok(identity) => identity,
            Err(error) => return unavailable(error.to_string()),
        };
        let direct = match OpenOptions::new()
            .read(true)
            .custom_flags(LINUX_O_DIRECT)
            .open(path)
        {
            Ok(file) => file,
            Err(error) => {
                return unavailable(format!(
                    "open initial O_DIRECT transport descriptor for {}: {error}",
                    path.display()
                ))
            }
        };
        let direct_identity = match GdsSourceIdentity::read(&direct, "O_DIRECT TIFF descriptor") {
            Ok(identity) => identity,
            Err(error) => return unavailable(error.to_string()),
        };
        if direct_identity != parser_identity {
            return unavailable(
                "initial O_DIRECT descriptor identity differs from parser descriptor".into(),
            );
        }
        Self {
            file: Some(direct),
            identity: Some(parser_identity),
            process_id: std::process::id(),
            unavailable_reason: String::new(),
        }
    }

    fn finish_after_parse(mut self, parser_file: &File) -> Self {
        let Some(direct) = self.file.as_ref() else {
            return self;
        };
        let parsed_parser = GdsSourceIdentity::read(parser_file, "parsed TIFF descriptor");
        let parsed_direct = GdsSourceIdentity::read(direct, "parsed O_DIRECT TIFF descriptor");
        match (parsed_parser, parsed_direct, self.identity) {
            (Ok(parser), Ok(transport), Some(initial))
                if parser == initial && transport == initial => {}
            (Err(error), _, _) | (_, Err(error), _) => {
                self.file = None;
                self.identity = None;
                self.unavailable_reason = error.to_string();
            }
            _ => {
                self.file = None;
                self.identity = None;
                self.unavailable_reason =
                    "TIFF source identity changed while parsing metadata".into();
            }
        }
        self
    }
}

#[cfg(all(target_os = "linux", feature = "gds"))]
fn duplicate_retained_file(source: &RasterSource) -> Result<(File, u64, u64)> {
    if source.gds_transport.process_id != std::process::id() {
        return Err(Error::Unsupported(
            "direct cuFile TIFF dataset was opened before fork".into(),
        ));
    }
    let transport = source.gds_transport.file.as_ref().ok_or_else(|| {
        Error::Unsupported(format!(
            "direct cuFile O_DIRECT transport unavailable: {}",
            source.gds_transport.unavailable_reason
        ))
    })?;
    let expected = source.gds_transport.identity.ok_or_else(|| {
        Error::Unsupported("direct cuFile O_DIRECT transport identity is unavailable".into())
    })?;
    let parser = GdsSourceIdentity::read(&source.file, "parser-retained TIFF descriptor")?;
    let original = GdsSourceIdentity::read(transport, "retained O_DIRECT TIFF descriptor")?;
    if parser != original
        || !parser.matches_post_parse(expected)
        || !original.matches_post_parse(expected)
    {
        return Err(Error::Io(
            "TIFF source identity changed after metadata parse".into(),
        ));
    }
    let duplicate = transport.try_clone().map_err(|error| {
        Error::Io(format!(
            "duplicate retained O_DIRECT TIFF descriptor: {error}"
        ))
    })?;
    let cloned = GdsSourceIdentity::read(&duplicate, "duplicated O_DIRECT TIFF descriptor")?;
    if original != cloned {
        return Err(Error::Io(
            "duplicated O_DIRECT TIFF descriptor identity differs from retained transport".into(),
        ));
    }
    Ok((duplicate, original.device, original.inode))
}

#[cfg(all(not(target_os = "linux"), feature = "gds"))]
fn duplicate_retained_file(_source: &RasterSource) -> Result<(File, u64, u64)> {
    Err(Error::Unsupported(
        "direct cuFile TIFF reads require Linux".into(),
    ))
}

#[cfg(feature = "gds")]
impl RasterSource {
    pub(crate) fn gds_tile(
        &self,
        image_index: usize,
        block_x: usize,
        block_y: usize,
    ) -> Result<GdsTile> {
        let image = self.image(image_index)?;
        if self.endian
            != if cfg!(target_endian = "little") {
                Endian::Little
            } else {
                Endian::Big
            }
        {
            return Err(Error::Unsupported(
                "direct cuFile TIFF reads do not perform endian conversion".into(),
            ));
        }
        let (tile_width, tile_height) = match (image.tile_width, image.tile_height) {
            (Some(width), Some(height)) => (width, height),
            _ => {
                return Err(Error::Unsupported(
                    "direct cuFile TIFF reads require tiled storage".into(),
                ))
            }
        };
        if image.compression != 1
            || image.planar_configuration != 1
            || image.orientation != 1
            || image.predictor != 1
            || !matches!(image.photometric, 1 | 2)
        {
            return Err(Error::Unsupported(
                "direct cuFile TIFF reads require uncompressed contiguous BlackIsZero/RGB orientation=1 predictor=1 tiles"
                    .into(),
            ));
        }
        let sample_type = image.sample_type.ok_or_else(|| {
            Error::Unsupported("direct cuFile TIFF sample type is unsupported".into())
        })?;
        if !matches!(
            sample_type,
            NativeSampleType::U8 | NativeSampleType::U16 | NativeSampleType::F32
        ) {
            return Err(Error::Unsupported(
                "direct cuFile TIFF reads support only UInt8, UInt16, and Float32".into(),
            ));
        }
        let blocks_across = image.width.div_ceil(tile_width);
        let blocks_down = image.height.div_ceil(tile_height);
        if block_x >= blocks_across || block_y >= blocks_down {
            return Err(Error::InvalidArgument(
                "direct cuFile tile coordinates are out of range".into(),
            ));
        }
        let source_x = block_x
            .checked_mul(tile_width)
            .ok_or_else(|| Error::InvalidArgument("tile x coordinate overflows".into()))?;
        let source_y = block_y
            .checked_mul(tile_height)
            .ok_or_else(|| Error::InvalidArgument("tile y coordinate overflows".into()))?;
        let tile_end_x = source_x
            .checked_add(tile_width)
            .ok_or_else(|| Error::InvalidArgument("tile x extent overflows".into()))?;
        let tile_end_y = source_y
            .checked_add(tile_height)
            .ok_or_else(|| Error::InvalidArgument("tile y extent overflows".into()))?;
        if tile_end_x > image.width || tile_end_y > image.height {
            return Err(Error::Unsupported(
                "direct cuFile TIFF reads do not support partial edge tiles".into(),
            ));
        }
        let expected_chunks = blocks_across
            .checked_mul(blocks_down)
            .ok_or_else(|| Error::Io("TIFF tile grid overflows".into()))?;
        if image.chunk_offsets.len() != expected_chunks
            || image.chunk_byte_counts.len() != expected_chunks
        {
            return Err(Error::Io(format!(
                "contiguous TIFF declares {} offsets and {} byte counts; expected {expected_chunks}",
                image.chunk_offsets.len(),
                image.chunk_byte_counts.len()
            )));
        }
        let chunk_index = block_y
            .checked_mul(blocks_across)
            .and_then(|value| value.checked_add(block_x))
            .ok_or_else(|| Error::InvalidArgument("tile index overflows".into()))?;
        let file_offset = image.chunk_offsets[chunk_index];
        let byte_count = image.chunk_byte_counts[chunk_index];
        let expected_bytes = tile_width
            .checked_mul(tile_height)
            .and_then(|value| value.checked_mul(image.bands))
            .and_then(|value| value.checked_mul(sample_type.size()))
            .ok_or_else(|| Error::Io("TIFF tile byte extent overflows".into()))?;
        if byte_count != expected_bytes as u64 {
            return Err(Error::Unsupported(
                "uncompressed TIFF tile byte count differs from packed decoded extent".into(),
            ));
        }
        let file_end = file_offset
            .checked_add(byte_count)
            .ok_or_else(|| Error::Io("TIFF tile file range overflows".into()))?;
        if file_end > self.file_length {
            return Err(Error::Io(
                "direct cuFile TIFF tile range exceeds the retained file".into(),
            ));
        }
        if file_offset % 4096 != 0 || byte_count % 4096 != 0 {
            return Err(Error::Unsupported(
                "direct cuFile TIFF tile offset and byte count must be 4096-byte aligned".into(),
            ));
        }
        let (file, source_device, source_inode) = duplicate_retained_file(self)?;
        Ok(GdsTile {
            file,
            source_device,
            source_inode,
            image_index,
            chunk_index,
            block_x,
            block_y,
            width: tile_width,
            height: tile_height,
            bands: image.bands,
            sample_type,
            file_offset,
            byte_count,
        })
    }
}

#[cfg(all(test, target_os = "linux", feature = "gds"))]
mod retained_descriptor_tests {
    use super::*;
    use std::ffi::CString;
    use std::io::{Seek, SeekFrom, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    use std::path::PathBuf;
    use std::sync::Mutex;

    static CWD_LOCK: Mutex<()> = Mutex::new(());

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "cugeo-raster-gds-{name}-{}-{}",
            std::process::id(),
            NEXT_DATASET_ID.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn aligned_tiled_tiff(first_tile: u8) -> Vec<u8> {
        fn short(bytes: &mut Vec<u8>, tag: u16, value: u16) {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&3_u16.to_le_bytes());
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
            bytes.extend_from_slice(&0_u16.to_le_bytes());
        }
        fn long(bytes: &mut Vec<u8>, tag: u16, value: u32) {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&4_u16.to_le_bytes());
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fn long_array(bytes: &mut Vec<u8>, tag: u16, count: u32, offset: u32) {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&4_u16.to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        let offsets = [4096_u32, 8192, 12288, 16384];
        let counts = [4096_u32; 4];
        let arrays_offset = 8 + 2 + 11 * 12 + 4;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"II");
        bytes.extend_from_slice(&42_u16.to_le_bytes());
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend_from_slice(&11_u16.to_le_bytes());
        long(&mut bytes, 256, 128);
        long(&mut bytes, 257, 128);
        short(&mut bytes, 258, 8);
        short(&mut bytes, 259, 1);
        short(&mut bytes, 262, 1);
        short(&mut bytes, 277, 1);
        short(&mut bytes, 284, 1);
        long(&mut bytes, 322, 64);
        long(&mut bytes, 323, 64);
        long_array(&mut bytes, 324, 4, arrays_offset);
        long_array(&mut bytes, 325, 4, arrays_offset + 16);
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        for value in offsets.into_iter().chain(counts) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.resize(4096, 0);
        for index in 0..4 {
            bytes.extend(std::iter::repeat_n(first_tile + index, 4096));
        }
        bytes
    }

    fn flags(file: &File) -> i32 {
        unsafe extern "C" {
            fn fcntl(fd: i32, command: i32, ...) -> i32;
        }
        let result = unsafe { fcntl(file.as_raw_fd(), 3) };
        assert!(result >= 0);
        result
    }

    #[test]
    fn duplicate_stays_on_parser_inode_after_path_replacement() {
        let path = temp("replace");
        std::fs::write(&path, aligned_tiled_tiff(1)).unwrap();
        let source = RasterSource::open(&path).unwrap();
        let original_inode = source.file.metadata().unwrap().ino();
        std::fs::write(path.with_extension("new"), aligned_tiled_tiff(9)).unwrap();
        std::fs::rename(path.with_extension("new"), &path).unwrap();
        assert_ne!(path.metadata().unwrap().ino(), original_inode);
        assert_eq!(
            source.gds_tile(0, 0, 0).unwrap().source_inode,
            original_inode
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn duplicate_ignores_symlink_retarget_and_relative_cwd_change() {
        let _guard = CWD_LOCK.lock().unwrap();
        let directory = temp("relative");
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join("a"), aligned_tiled_tiff(2)).unwrap();
        std::fs::write(directory.join("b"), aligned_tiled_tiff(8)).unwrap();
        std::os::unix::fs::symlink("a", directory.join("source")).unwrap();
        let prior = std::env::current_dir().unwrap();
        std::env::set_current_dir(&directory).unwrap();
        let source = RasterSource::open("source").unwrap();
        let original_inode = source.file.metadata().unwrap().ino();
        std::fs::remove_file("source").unwrap();
        std::os::unix::fs::symlink("b", "source").unwrap();
        std::env::set_current_dir(&prior).unwrap();
        assert_ne!(
            directory.join("source").metadata().unwrap().ino(),
            original_inode
        );
        assert_eq!(
            source.gds_tile(0, 0, 0).unwrap().source_inode,
            original_inode
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn parser_is_buffered_and_retained_transport_and_duplicate_are_o_direct() {
        let path = temp("direct-flags");
        std::fs::write(&path, aligned_tiled_tiff(3)).unwrap();
        let source = RasterSource::open(&path).unwrap();
        assert_eq!(flags(&source.file) & LINUX_O_DIRECT, 0);
        let transport = source.gds_transport.file.as_ref().unwrap();
        assert_ne!(flags(transport) & LINUX_O_DIRECT, 0);
        let tile = source.gds_tile(0, 0, 0).unwrap();
        assert_ne!(flags(&tile.file) & LINUX_O_DIRECT, 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn same_inode_size_mutation_after_parse_is_rejected() {
        let path = temp("mutated");
        std::fs::write(&path, aligned_tiled_tiff(4)).unwrap();
        let source = RasterSource::open(&path).unwrap();
        let mut writer = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writer.write_all(&[99]).unwrap();
        writer.sync_all().unwrap();
        let error = source.gds_tile(0, 0, 0).unwrap_err();
        assert!(error
            .to_string()
            .contains("source identity changed after metadata parse"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn same_size_in_place_mutation_with_restored_mtime_is_rejected() {
        #[repr(C)]
        struct Timespec {
            seconds: i64,
            nanoseconds: i64,
        }
        unsafe extern "C" {
            fn utimensat(
                directory_fd: i32,
                path: *const std::ffi::c_char,
                times: *const Timespec,
                flags: i32,
            ) -> i32;
        }

        let path = temp("mutated-mtime-restored");
        std::fs::write(&path, aligned_tiled_tiff(6)).unwrap();
        let source = RasterSource::open(&path).unwrap();
        let before = path.metadata().unwrap();
        let mut writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        writer.seek(SeekFrom::Start(4096)).unwrap();
        writer.write_all(&[99; 4096]).unwrap();
        writer.sync_all().unwrap();
        drop(writer);
        let times = [
            Timespec {
                seconds: before.atime(),
                nanoseconds: before.atime_nsec(),
            },
            Timespec {
                seconds: before.mtime(),
                nanoseconds: before.mtime_nsec(),
            },
        ];
        let path_bytes = CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { utimensat(-100, path_bytes.as_ptr(), times.as_ptr(), 0) },
            0
        );
        let after = path.metadata().unwrap();
        assert_eq!(
            (after.size(), after.mtime(), after.mtime_nsec()),
            (before.size(), before.mtime(), before.mtime_nsec())
        );
        assert_ne!(
            (after.ctime(), after.ctime_nsec()),
            (before.ctime(), before.ctime_nsec())
        );
        let error = source.gds_tile(0, 0, 0).unwrap_err();
        assert!(error
            .to_string()
            .contains("source identity changed after metadata parse"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unavailable_o_direct_acquisition_is_a_nonfatal_transport_state() {
        let path = temp("direct-unavailable");
        std::fs::write(&path, aligned_tiled_tiff(5)).unwrap();
        let parser_file = File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let transport = GdsTransport::acquire(&path, &parser_file);
        assert!(transport.file.is_none());
        assert!(transport.unavailable_reason.contains("O_DIRECT"));
        assert!(
            Parser::new(&parser_file, parser_file.metadata().unwrap().len())
                .unwrap()
                .parse(&path)
                .is_ok()
        );
    }

    #[test]
    fn dataset_opened_before_fork_is_rejected_before_submission() {
        let path = temp("fork-process");
        std::fs::write(&path, aligned_tiled_tiff(7)).unwrap();
        let mut source = RasterSource::open(&path).unwrap();
        source.gds_transport.process_id = std::process::id().wrapping_add(1);
        let error = source.gds_tile(0, 0, 0).unwrap_err();
        assert_eq!(
            error.to_string(),
            "unsupported: direct cuFile TIFF dataset was opened before fork"
        );
        std::fs::remove_file(path).unwrap();
    }
}
