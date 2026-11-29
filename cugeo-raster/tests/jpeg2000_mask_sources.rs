// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier via tools/test-native.sh; dataset-mask-contract.md source discovery.
use cugeo_raster::{Error, Jpeg2000Source};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct SourceFile(PathBuf);

impl SourceFile {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cugeo-jp2-mask-source-{}-{}.jp2",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|mut file| std::io::Write::write_all(&mut file, bytes))
            .unwrap();
        Self(path)
    }
}

impl Drop for SourceFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

fn alpha_fixture() -> Vec<u8> {
    include_bytes!("data/jpeg2000_masks/alpha.jp2").to_vec()
}

fn channel_table(bytes: &[u8]) -> usize {
    bytes.windows(4).position(|value| value == b"cdef").unwrap() + 4
}

fn assert_io(bytes: &[u8]) {
    let file = SourceFile::new(bytes);
    assert!(matches!(Jpeg2000Source::open(&file.0), Err(Error::Io(_))));
}

#[test]
fn alpha_and_unknown_channel_meaning_are_capability_refusals() {
    let original = alpha_fixture();
    let table = channel_table(&original);
    let count = u16::from_be_bytes(original[table..table + 2].try_into().unwrap()) as usize;
    let alpha = (0..count)
        .map(|index| table + 2 + index * 6 + 2)
        .find(|&offset| original[offset..offset + 2] == [0, 1])
        .unwrap();
    for kind in [1u16, 2, 65535] {
        let mut bytes = original.clone();
        bytes[alpha..alpha + 2].copy_from_slice(&kind.to_be_bytes());
        let file = SourceFile::new(&bytes);
        assert!(matches!(
            Jpeg2000Source::open(&file.0),
            Err(Error::Unsupported(_))
        ));
    }
    let mut color_only = original;
    color_only[alpha..alpha + 2].copy_from_slice(&0u16.to_be_bytes());
    let file = SourceFile::new(&color_only);
    let source = Jpeg2000Source::open(&file.0).unwrap();
    for band in 0..source.info().components {
        assert_eq!(source.mask_source(band).unwrap().flags, 1);
    }
}

#[test]
fn uninspected_channel_boxes_refuse_validity_instead_of_proving_absence() {
    let mut bytes = include_bytes!("data/jpeg2000_masks/color_cdef.jp2").to_vec();
    let table = channel_table(&bytes);
    bytes[table - 4..table].copy_from_slice(b"opct");
    let file = SourceFile::new(&bytes);
    let source = Jpeg2000Source::open(&file.0).unwrap();
    assert!(matches!(source.mask_source(0), Err(Error::Unsupported(_))));
}

#[test]
fn malformed_channel_count_and_references_are_io_errors() {
    let original = alpha_fixture();
    let table = channel_table(&original);
    for count in [0u16, 1, 65535] {
        let mut bytes = original.clone();
        bytes[table..table + 2].copy_from_slice(&count.to_be_bytes());
        assert_io(&bytes);
    }
    for (offset, value) in [(table + 2, 4u16), (table + 6, 5u16)] {
        let mut bytes = original.clone();
        bytes[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
        assert_io(&bytes);
    }
}

#[test]
fn truncated_channel_payload_is_an_io_error() {
    let mut bytes = alpha_fixture();
    let table = channel_table(&bytes);
    let header = table - 8;
    let length = u32::from_be_bytes(bytes[header..header + 4].try_into().unwrap()) as usize;
    let parent = bytes.windows(4).position(|value| value == b"jp2h").unwrap() - 4;
    let parent_length = u32::from_be_bytes(bytes[parent..parent + 4].try_into().unwrap());
    bytes.drain(table + 1..header + length);
    bytes[header..header + 4].copy_from_slice(&9u32.to_be_bytes());
    bytes[parent..parent + 4].copy_from_slice(&(parent_length - length as u32 + 9).to_be_bytes());
    assert_io(&bytes);
}

#[test]
fn duplicate_channel_boxes_are_io_errors() {
    let mut bytes = alpha_fixture();
    let table = channel_table(&bytes);
    let header = table - 8;
    let length = u32::from_be_bytes(bytes[header..header + 4].try_into().unwrap()) as usize;
    let definition = bytes[header..header + length].to_vec();
    let parent = bytes.windows(4).position(|value| value == b"jp2h").unwrap() - 4;
    let parent_length = u32::from_be_bytes(bytes[parent..parent + 4].try_into().unwrap());
    bytes.splice(header..header, definition);
    bytes[parent..parent + 4].copy_from_slice(&(parent_length + length as u32).to_be_bytes());
    assert_io(&bytes);
}
