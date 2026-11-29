// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::temporary_path;
use crate::common::tiff_builder::{
    classic_entry, classic_u16, classic_u32, classic_u32_array, classic_u8_strip,
};
#[cfg(target_pointer_width = "64")]
use crate::fixtures::bigtiff_overflowing_decoded_shape;
use crate::fixtures::{big_u16, big_u64, classic_i16_tiled};
use cugeo_raster::io::ContainerFormat;
use cugeo_raster::{
    DataType, Dataset, NativeRasterMut, NativeSampleType, RasterMut, RasterSource, Window,
};

#[test]
fn validates_native_extents_before_io_and_never_partially_writes_bad_chunks() {
    let mut storage = [0x5a5a5a5a5a5a5a5au64; 4];
    let extent = std::mem::size_of_val(&storage);
    unsafe {
        assert!(NativeRasterMut::from_raw(
            storage.as_mut_ptr().cast(),
            extent,
            1,
            1,
            1,
            0,
            2,
            2,
            NativeSampleType::I16,
        )
        .is_err());
        assert!(NativeRasterMut::from_raw(
            storage.as_mut_ptr().cast(),
            extent,
            2,
            2,
            1,
            usize::MAX,
            2,
            2,
            NativeSampleType::I16,
        )
        .is_err());
        assert!(NativeRasterMut::from_raw(
            storage.as_mut_ptr().cast::<u8>().add(1),
            extent - 1,
            1,
            1,
            1,
            2,
            2,
            2,
            NativeSampleType::I16,
        )
        .is_err());
        assert!(NativeRasterMut::from_raw(
            storage.as_mut_ptr().cast(),
            1,
            1,
            1,
            1,
            2,
            2,
            2,
            NativeSampleType::I16,
        )
        .is_err());
    }
    assert_eq!(storage, [0x5a5a5a5a5a5a5a5a; 4]);

    let malformed = temporary_path("native-short-late-tile");
    std::fs::write(&malformed, classic_i16_tiled([8, 6, 8, 8])).unwrap();
    let source = RasterSource::open(&malformed).unwrap();
    assert!(source.plan_read_json(0, [0, 0, 4, 3]).is_err());
    let mut pixels = [321i16; 12];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            pixels.as_mut_ptr().cast(),
            std::mem::size_of_val(&pixels),
            4,
            3,
            1,
            8,
            2,
            2,
            NativeSampleType::I16,
        )
        .unwrap()
    };
    assert!(source
        .read_native_host(0, [0, 0, 4, 3], &mut destination)
        .is_err());
    assert_eq!(pixels, [321; 12]);

    let mut wrong_type_storage = [777i32; 12];
    let mut wrong_type = unsafe {
        NativeRasterMut::from_raw(
            wrong_type_storage.as_mut_ptr().cast(),
            std::mem::size_of_val(&wrong_type_storage),
            4,
            3,
            1,
            16,
            4,
            4,
            NativeSampleType::I32,
        )
        .unwrap()
    };
    assert!(source
        .read_native_host(0, [0, 0, 4, 3], &mut wrong_type)
        .is_err());
    assert_eq!(wrong_type_storage, [777; 12]);
    drop(source);
    std::fs::remove_file(malformed).unwrap();
}

#[cfg(target_pointer_width = "64")]
#[test]
fn executable_read_accounting_rejects_decoded_byte_overflow() {
    let path = temporary_path("decoded-overflow");
    std::fs::write(&path, bigtiff_overflowing_decoded_shape()).unwrap();
    let source = RasterSource::open(&path).unwrap();
    let dimension = 1usize << 32;
    let error = source
        .plan_read_default(0, Window::new(0, 0, dimension, dimension).unwrap())
        .unwrap_err();
    assert!(error.to_string().contains("decoded byte count overflows"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn rejects_truncated_and_out_of_file_chunk_ranges() {
    let truncated = temporary_path("truncated");
    std::fs::write(&truncated, b"II*\0").unwrap();
    assert!(RasterSource::open(&truncated).is_err());
    std::fs::remove_file(truncated).unwrap();

    let invalid = temporary_path("invalid-range");
    let mut bytes = classic_u8_strip(&[1], 1, 1);
    let strip_offset_value = 8 + 2 + 5 * 12 + 8;
    bytes[strip_offset_value..strip_offset_value + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    std::fs::write(&invalid, bytes).unwrap();
    assert!(RasterSource::open(&invalid).is_err());
    std::fs::remove_file(invalid).unwrap();

    let compressed = temporary_path("compressed");
    let mut bytes = classic_u8_strip(&[1], 1, 1);
    let compression_value = 8 + 2 + 3 * 12 + 8;
    bytes[compression_value..compression_value + 2].copy_from_slice(&5u16.to_le_bytes());
    std::fs::write(&compressed, bytes).unwrap();
    let source = RasterSource::open(&compressed).unwrap();
    let plan = source.plan_read_json(0, [0, 0, 1, 1]).unwrap();
    assert!(
        plan.contains("\"backend\":\"native-tiff-uncompressed\""),
        "{plan}"
    );
    assert!(plan.contains("\"executable\":true"));
    assert!(plan.contains("\"compression\":\"lzw\""));
    let mut pixel = [0u8; 1];
    let mut destination = unsafe {
        RasterMut::from_raw(pixel.as_mut_ptr(), 1, 1, 1, 1, 1, 1, 1, DataType::U8).unwrap()
    };
    assert!(source.read_host(0, [0, 0, 1, 1], &mut destination).is_err());
    drop(source);
    std::fs::remove_file(compressed).unwrap();
}

/// Runs `open` on another thread and fails the test when it does not finish
/// within `CHAIN_TIMEOUT`, so a looping IFD walk fails instead of hanging.
fn open_within_timeout(
    path: std::path::PathBuf,
) -> cugeo_raster::Result<cugeo_raster::io::DatasetInfo> {
    const CHAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(Dataset::open(&path).map(|dataset| dataset.info().clone()));
    });
    receiver
        .recv_timeout(CHAIN_TIMEOUT)
        .expect("open neither returned within the timeout nor completed without panicking")
}

/// Classic little-endian base (2x1) and reduced-resolution (1x1) strip IFDs at
/// fixed offsets. `next` gives each IFD's next-IFD offset.
const CHAIN_BASE_IFD: u32 = 8;

const CHAIN_OVERVIEW_IFD: u32 = CHAIN_BASE_IFD + 2 + 9 * 12 + 4;

fn classic_two_ifd_chain(base_next: u32, overview_next: u32) -> Vec<u8> {
    let pixels = CHAIN_OVERVIEW_IFD + 2 + 10 * 12 + 4;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(CHAIN_BASE_IFD.to_le_bytes());
    bytes.extend(9u16.to_le_bytes());
    for entry in [
        classic_u32(256, 2),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixels),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 2),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(base_next.to_le_bytes());
    assert_eq!(bytes.len(), CHAIN_OVERVIEW_IFD as usize);
    bytes.extend(10u16.to_le_bytes());
    for entry in [
        classic_u32(254, 1),
        classic_u32(256, 1),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixels + 2),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(overview_next.to_le_bytes());
    assert_eq!(bytes.len(), pixels as usize);
    bytes.extend([10, 20, 30]);
    bytes
}

#[test]
fn malformed_next_ifd_chains_refuse_with_io_errors() {
    let well_formed = classic_two_ifd_chain(CHAIN_OVERVIEW_IFD, 0);
    let past_end = well_formed.len() as u32 + 1000;
    for (label, base_next, overview_next) in [
        ("self-loop", CHAIN_BASE_IFD, 0),
        ("two-node-cycle", CHAIN_OVERVIEW_IFD, CHAIN_BASE_IFD),
        ("overview-self-loop", CHAIN_OVERVIEW_IFD, CHAIN_OVERVIEW_IFD),
        ("past-end", past_end, 0),
        ("overview-next-past-end", CHAIN_OVERVIEW_IFD, past_end),
        ("inside-base-ifd", CHAIN_BASE_IFD + 2 + 12, 0),
        (
            "inside-overview-ifd",
            CHAIN_OVERVIEW_IFD,
            CHAIN_OVERVIEW_IFD + 2 + 3 * 12,
        ),
    ] {
        let path = temporary_path(&format!("malformed-chain-{label}"));
        std::fs::write(&path, classic_two_ifd_chain(base_next, overview_next)).unwrap();
        let outcome = open_within_timeout(path.clone());
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::Io(_))),
            "{label}: {outcome:?}"
        );
    }

    let path = temporary_path("well-formed-chain");
    std::fs::write(&path, &well_formed).unwrap();
    let info = open_within_timeout(path.clone()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(info.overview_image_indices(), &[1]);
}

/// A sparse BigTIFF whose reduced-resolution IFD and its strip sit above
/// 4 GiB; only a few hundred bytes are allocated on disk.
#[test]
fn bigtiff_next_ifd_overview_above_four_gib_is_associated_and_read() {
    use std::io::{Seek, SeekFrom, Write};
    const OVERVIEW_IFD: u64 = (5 << 30) + 8;
    let base_entries = 10u64;
    let base_pixels = 16 + 8 + base_entries * 20 + 8;
    let overview_entries = 11u64;
    let overview_pixel = OVERVIEW_IFD + 8 + overview_entries * 20 + 8;

    let mut head = Vec::new();
    head.extend(b"II");
    head.extend(43u16.to_le_bytes());
    head.extend(8u16.to_le_bytes());
    head.extend(0u16.to_le_bytes());
    head.extend(16u64.to_le_bytes());
    head.extend(base_entries.to_le_bytes());
    for entry in [
        big_u64(256, 2),
        big_u64(257, 1),
        big_u16(258, 8),
        big_u16(259, 1),
        big_u16(262, 1),
        big_u64(273, base_pixels),
        big_u16(277, 1),
        big_u64(278, 1),
        big_u64(279, 2),
        big_u16(284, 1),
    ] {
        head.extend(entry);
    }
    head.extend(OVERVIEW_IFD.to_le_bytes());
    head.extend([7, 9]);

    let mut tail = Vec::new();
    tail.extend(overview_entries.to_le_bytes());
    for entry in [
        big_u64(254, 1),
        big_u64(256, 1),
        big_u64(257, 1),
        big_u16(258, 8),
        big_u16(259, 1),
        big_u16(262, 1),
        big_u64(273, overview_pixel),
        big_u16(277, 1),
        big_u64(278, 1),
        big_u64(279, 1),
        big_u16(284, 1),
    ] {
        tail.extend(entry);
    }
    tail.extend(0u64.to_le_bytes());
    tail.push(42);

    let path = temporary_path("bigtiff-overview-above-4gib");
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&head).unwrap();
    file.seek(SeekFrom::Start(OVERVIEW_IFD)).unwrap();
    file.write_all(&tail).unwrap();
    drop(file);

    let info = open_within_timeout(path.clone());
    let outcome = info.map(|info| {
        let mut pixel = [0u8; 1];
        let mut destination = unsafe {
            NativeRasterMut::from_raw(
                pixel.as_mut_ptr().cast(),
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                NativeSampleType::U8,
            )
            .unwrap()
        };
        let read = Dataset::open(&path).unwrap().read_native_host(
            1,
            Window::new(0, 0, 1, 1).unwrap(),
            &mut destination,
        );
        (info, read, pixel[0])
    });
    std::fs::remove_file(&path).unwrap();
    let (info, read, pixel) = outcome.unwrap();
    assert_eq!(info.container(), ContainerFormat::BigTiff);
    assert_eq!(info.image(1).unwrap().ifd_offset(), OVERVIEW_IFD);
    assert_eq!(info.image(1).unwrap().chunk_offsets(), &[overview_pixel]);
    assert_eq!(info.overview_image_indices(), &[1]);
    read.unwrap();
    assert_eq!(pixel, 42);
}

/// Classic little-endian 1 x `strips` images in `directories` directories
/// that all share one `strips`-entry StripOffsets table and one
/// StripByteCounts table, each strip one byte at the file's last byte. With
/// `sub_ifds` the first directory lists the rest as SubIFDs; otherwise they
/// form the next-IFD chain.
fn shared_strip_tables(directories: u32, strips: u32, sub_ifds: bool) -> Vec<u8> {
    let base_entries = if sub_ifds { 10 } else { 9 };
    let mut ifds = vec![8u32];
    for index in 1..directories as usize {
        let entries = if index == 1 { base_entries } else { 9 };
        ifds.push(ifds[index - 1] + 2 + 12 * entries + 4);
    }
    let last_entries = if directories == 1 { base_entries } else { 9 };
    let end = ifds.last().unwrap() + 2 + 12 * last_entries + 4;
    let sub_table = end;
    let children = directories - 1;
    let offsets_table = sub_table
        + if sub_ifds && children > 1 {
            4 * children
        } else {
            0
        };
    let counts_table = offsets_table + 4 * strips;
    let pixel = counts_table + 4 * strips;

    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    for index in 0..ifds.len() {
        let base = index == 0;
        let mut entries = vec![
            classic_u32(256, 1),
            classic_u32(257, strips),
            classic_u16(258, 8),
            classic_u16(259, 1),
            classic_u16(262, 1),
            classic_u32_array(273, strips, offsets_table),
            classic_u16(277, 1),
            classic_u32(278, 1),
            classic_u32_array(279, strips, counts_table),
        ];
        if base && sub_ifds {
            let value = if children == 1 { ifds[1] } else { sub_table };
            entries.push(classic_u32_array(330, children, value));
        }
        bytes.extend((entries.len() as u16).to_le_bytes());
        for entry in entries {
            bytes.extend(entry);
        }
        let next = if sub_ifds {
            0
        } else {
            ifds.get(index + 1).copied().unwrap_or(0)
        };
        bytes.extend(next.to_le_bytes());
    }
    assert_eq!(bytes.len(), sub_table as usize);
    if sub_ifds && children > 1 {
        for &offset in &ifds[1..] {
            bytes.extend(offset.to_le_bytes());
        }
    }
    assert_eq!(bytes.len(), offsets_table as usize);
    bytes.extend(pixel.to_le_bytes().repeat(strips as usize));
    bytes.extend(1u32.to_le_bytes().repeat(strips as usize));
    assert_eq!(bytes.len(), pixel as usize);
    bytes.push(7);
    bytes
}

/// Replaces the GeoJP2 UUID box of `geojp2_u8_c1.jp2` with one carrying `tiff`.
fn geojp2_with_embedded_tiff(tiff: &[u8]) -> Vec<u8> {
    let fixture = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/jpeg2000/geojp2_u8_c1.jp2"),
    )
    .unwrap();
    const GEOJP2: [u8; 16] = [
        0xb1, 0x4b, 0xf8, 0xbd, 0x08, 0x3d, 0x4b, 0x43, 0xa5, 0xae, 0x8c, 0xd7, 0xd5, 0xa6, 0xce,
        0x03,
    ];
    let length = u32::from_be_bytes(fixture[77..81].try_into().unwrap()) as usize;
    assert_eq!(
        (&fixture[81..85], &fixture[85..101]),
        (&b"uuid"[..], &GEOJP2[..])
    );
    let mut jp2 = fixture[..77].to_vec();
    jp2.extend(((8 + 16 + tiff.len()) as u32).to_be_bytes());
    jp2.extend(b"uuid");
    jp2.extend(GEOJP2);
    jp2.extend(tiff);
    jp2.extend(&fixture[77 + length..]);
    jp2
}

/// Directories that share value tables charge each copy the parser decodes.
/// 256 directories that each decode 4096-entry LONG tables twice (raw and
/// widened, 24 bytes per entry) need about 25 MB from a 62 KB source, past
/// its admission of 64 bytes per source byte plus the 5.5 MB floor.
#[test]
fn shared_directory_tables_beyond_source_admission_refuse_with_resource_limit() {
    for sub_ifds in [false, true] {
        let tiff = shared_strip_tables(256, 4096, sub_ifds);
        let path = temporary_path(&format!("shared-tables-{sub_ifds}"));
        std::fs::write(&path, &tiff).unwrap();
        let outcome = RasterSource::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
            "sub_ifds={sub_ifds}: {:?}",
            outcome.map(|_| ())
        );

        let path = temporary_path(&format!("shared-tables-{sub_ifds}.jp2"));
        std::fs::write(&path, geojp2_with_embedded_tiff(&tiff)).unwrap();
        let outcome = cugeo_raster::Jpeg2000Source::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
            "GeoJP2 sub_ifds={sub_ifds}: {:?}",
            outcome.map(|_| ())
        );
    }
}

#[test]
fn shared_directory_tables_within_source_admission_open_every_directory() {
    for sub_ifds in [false, true] {
        let tiff = shared_strip_tables(3, 4096, sub_ifds);
        let pixel = (tiff.len() - 1) as u64;
        let path = temporary_path(&format!("shared-tables-admitted-{sub_ifds}"));
        std::fs::write(&path, &tiff).unwrap();
        let source = RasterSource::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(source.info().images.len(), 3);
        for image in &source.info().images {
            assert_eq!((image.width, image.height), (1, 4096));
            assert_eq!(image.chunk_offsets, vec![pixel; 4096]);
            assert_eq!(image.chunk_byte_counts, vec![1; 4096]);
        }

        let path = temporary_path(&format!("shared-tables-admitted-{sub_ifds}.jp2"));
        std::fs::write(&path, geojp2_with_embedded_tiff(&tiff)).unwrap();
        let outcome = cugeo_raster::Jpeg2000Source::open(&path);
        std::fs::remove_file(&path).unwrap();
        outcome.unwrap();
    }
}

/// Classic little-endian 1 x 1 images in `directories` chained directories
/// whose `tag` entries all point at one `text` value stored after them.
fn shared_text_value(directories: u32, tag: u16, field_type: u16, text: &[u8]) -> Vec<u8> {
    let ifd_size = 2 + 10 * 12 + 4;
    let text_offset = 8 + directories * ifd_size;
    let pixel = text_offset + text.len() as u32;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    for index in 0..directories {
        bytes.extend(10u16.to_le_bytes());
        for entry in [
            classic_u32(256, 1),
            classic_u32(257, 1),
            classic_u16(258, 8),
            classic_u16(259, 1),
            classic_u16(262, 1),
            classic_u32(273, pixel),
            classic_u16(277, 1),
            classic_u32(278, 1),
            classic_u32(279, 1),
            classic_entry(
                tag,
                field_type,
                text.len() as u32,
                text_offset.to_le_bytes(),
            ),
        ] {
            bytes.extend(entry);
        }
        let next = if index + 1 < directories {
            8 + (index + 1) * ifd_size
        } else {
            0
        };
        bytes.extend(next.to_le_bytes());
    }
    bytes.extend(text);
    bytes.push(7);
    bytes
}

/// XMP (tag 700, BYTE) and ImageDescription (tag 270, ASCII) texts.
fn shared_texts(length: usize) -> [(u16, u16, &'static str, &'static str, Vec<u8>); 2] {
    let open = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">";
    let close = "</x:xmpmeta>";
    let xmp = format!(
        "{open}{}{close}",
        " ".repeat(length - open.len() - close.len())
    );
    let mut description = "d".repeat(length - 1).into_bytes();
    description.push(0);
    [
        (700, 1, "xml:XMP", "", xmp.into_bytes()),
        (270, 2, "", "TIFFTAG_IMAGEDESCRIPTION", description),
    ]
}

/// Each directory's catalog and typed dataset metadata copy the shared text.
/// 100 directories sharing a 64 KiB XMP charge 13.3 MB while parsing and
/// 20.0 MB with the typed copies, past the 16.3 MB admission (64 bytes per
/// source byte plus the 11.3 MB floor) only when the typed copies count.
#[test]
fn shared_text_values_beyond_source_admission_refuse_with_resource_limit() {
    for (tag, field_type, _, _, text) in shared_texts(64 * 1024) {
        let tiff = shared_text_value(100, tag, field_type, &text);
        let path = temporary_path(&format!("shared-text-{tag}"));
        std::fs::write(&path, &tiff).unwrap();
        let outcome = RasterSource::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
            "tag {tag}: {:?}",
            outcome.map(|_| ())
        );

        let path = temporary_path(&format!("shared-text-{tag}.jp2"));
        std::fs::write(&path, geojp2_with_embedded_tiff(&tiff)).unwrap();
        let outcome = cugeo_raster::Jpeg2000Source::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
            "GeoJP2 tag {tag}: {:?}",
            outcome.map(|_| ())
        );
    }
}

#[test]
fn shared_text_values_within_source_admission_reach_every_directory_catalog() {
    for (tag, field_type, domain, key, text) in shared_texts(64 * 1024) {
        let tiff = shared_text_value(3, tag, field_type, &text);
        let path = temporary_path(&format!("shared-text-admitted-{tag}"));
        std::fs::write(&path, &tiff).unwrap();
        let source = RasterSource::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let expected = std::str::from_utf8(text.strip_suffix(&[0]).unwrap_or(&text)).unwrap();
        assert_eq!(source.info().images.len(), 3);
        for image in &source.info().images {
            let item = image
                .metadata
                .domains
                .iter()
                .filter(|candidate| candidate.band_index.is_none() && candidate.name == domain)
                .flat_map(|candidate| &candidate.items)
                .find(|item| item.key.as_deref().unwrap_or("") == key)
                .unwrap_or_else(|| panic!("tag {tag} missing"));
            assert_eq!(item.value, expected, "tag {tag}");
        }
    }
}

/// GDAL_METADATA (tag 42112, ASCII) of `length` bytes, NUL included, whose
/// body is empty comments: one roxmltree node per 7 bytes.
fn comment_gdal_metadata(length: usize) -> Vec<u8> {
    let open = "<GDALMetadata>";
    let close = "</GDALMetadata>";
    let body = length - 1 - open.len() - close.len();
    let mut text = format!(
        "{open}{}{}{close}",
        "<!---->".repeat(body / 7),
        " ".repeat(body % 7)
    )
    .into_bytes();
    text.push(0);
    text
}

fn open_tiff_and_geojp2(name: &str, tiff: &[u8]) -> [(&'static str, cugeo_raster::Result<()>); 2] {
    let path = temporary_path(name);
    std::fs::write(&path, tiff).unwrap();
    let opened = RasterSource::open(&path).map(|_| ());
    std::fs::remove_file(&path).unwrap();
    let path = temporary_path(&format!("{name}.jp2"));
    std::fs::write(&path, geojp2_with_embedded_tiff(tiff)).unwrap();
    let embedded = cugeo_raster::Jpeg2000Source::open(&path).map(|_| ());
    std::fs::remove_file(&path).unwrap();
    [("TIFF", opened), ("GeoJP2", embedded)]
}

/// Every directory parses the shared GDAL_METADATA again, and each parse
/// charges its XML workspace before roxmltree allocates. 100 directories
/// sharing a 64 KiB document of 9,360 `<` charge 453 MB of workspace against
/// a 16.3 MB admission; parsing allocates nothing else the admission charges.
#[test]
fn shared_gdal_metadata_xml_beyond_source_admission_refuses_with_resource_limit() {
    let tiff = shared_text_value(100, 42112, 2, &comment_gdal_metadata(64 * 1024));
    for (container, outcome) in open_tiff_and_geojp2("shared-gdal-xml", &tiff) {
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
            "{container}: {outcome:?}"
        );
    }
}

#[test]
fn gdal_metadata_xml_within_source_admission_opens() {
    let tiff = shared_text_value(1, 42112, 2, &comment_gdal_metadata(64 * 1024));
    for (container, outcome) in open_tiff_and_geojp2("gdal-xml-admitted", &tiff) {
        outcome.unwrap_or_else(|error| panic!("{container}: {error:?}"));
    }
}

/// GDAL writes long metadata values as Item text: three directories sharing
/// four 28 KiB values charge their text, not a per-byte node bound.
#[test]
fn text_heavy_gdal_metadata_in_every_directory_opens() {
    let value = "abcdefg".repeat(4096);
    let items = (0..4)
        .map(|index| format!("<Item name=\"entry{index}\" domain=\"TEST\">{value}</Item>"))
        .collect::<Vec<_>>()
        .concat();
    let mut text = format!("<GDALMetadata>{items}</GDALMetadata>").into_bytes();
    text.push(0);
    let tiff = shared_text_value(3, 42112, 2, &text);
    let path = temporary_path("text-heavy-gdal-xml");
    std::fs::write(&path, &tiff).unwrap();
    let source = RasterSource::open(&path);
    std::fs::remove_file(&path).unwrap();
    let source = source.unwrap();
    assert_eq!(source.info().images.len(), 3);
    for image in &source.info().images {
        let entries = image
            .metadata
            .domains
            .iter()
            .filter(|domain| domain.band_index.is_none() && domain.name == "TEST")
            .flat_map(|domain| &domain.items)
            .filter(|item| item.value == value)
            .count();
        assert_eq!(entries, 4);
    }
    for (container, outcome) in open_tiff_and_geojp2("text-heavy-gdal-xml-both", &tiff) {
        outcome.unwrap_or_else(|error| panic!("{container}: {error:?}"));
    }
}

/// Source metadata admission of `src/tiff/parser.rs`: 64 bytes per source
/// byte plus `METADATA_FLOOR_BYTES`.
fn metadata_admission(source_bytes: usize) -> u64 {
    64 * source_bytes as u64 + 11_272_020
}

/// GDAL_METADATA documents of about 256 KiB whose text, attribute, CDATA or
/// namespace values the XML parser must normalize or decode into owned
/// strings.
fn normalized_gdal_metadata() -> [(&'static str, Vec<u8>); 5] {
    let length = 256 * 1024;
    let carriage_returns = "\r".repeat(length);
    [
        (
            "text",
            format!("<GDALMetadata>{carriage_returns}</GDALMetadata>"),
        ),
        (
            "attribute",
            format!("<GDALMetadata a='{carriage_returns}'/>"),
        ),
        (
            "cdata",
            format!("<GDALMetadata><![CDATA[{carriage_returns}]]></GDALMetadata>"),
        ),
        (
            "entity",
            format!("<GDALMetadata>{}&lt;</GDALMetadata>", "x".repeat(length)),
        ),
        (
            "namespace",
            format!("<GDALMetadata xmlns:p='{carriage_returns}'/>"),
        ),
    ]
    .map(|(shape, text)| {
        let mut bytes = text.into_bytes();
        bytes.push(0);
        (shape, bytes)
    })
}

/// 30 directories share each document. Parsing one allocates about five
/// bytes per document byte in owned strings beside the shared value it
/// reads; the opens stay within the source's admission only by refusing.
#[test]
fn normalized_gdal_metadata_xml_allocation_stays_within_source_admission() {
    for (shape, text) in normalized_gdal_metadata() {
        let tiff = shared_text_value(30, 42112, 2, &text);
        let admission = metadata_admission(tiff.len());
        let path = temporary_path(&format!("normalized-gdal-xml-{shape}"));
        std::fs::write(&path, &tiff).unwrap();
        let (outcome, allocated) =
            crate::allocation::allocated_bytes(|| RasterSource::open(&path).map(|_| ()));
        std::fs::remove_file(&path).unwrap();
        let jp2 = temporary_path(&format!("normalized-gdal-xml-{shape}.jp2"));
        std::fs::write(&jp2, geojp2_with_embedded_tiff(&tiff)).unwrap();
        let (embedded, embedded_allocated) = crate::allocation::allocated_bytes(|| {
            cugeo_raster::Jpeg2000Source::open(&jp2).map(|_| ())
        });
        std::fs::remove_file(&jp2).unwrap();
        for (container, outcome, allocated) in [
            ("TIFF", outcome, allocated),
            ("GeoJP2", embedded, embedded_allocated),
        ] {
            assert!(
                allocated != 0 && allocated <= admission,
                "{container} {shape}: allocated {allocated} of {admission}"
            );
            assert!(
                matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
                "{container} {shape}: {outcome:?}"
            );
        }
    }
}

/// Namespace declarations `xmlns:n{first}` up to `xmlns:n{last - 1}`.
fn namespace_declarations(first: usize, last: usize) -> String {
    (first..last)
        .map(|index| format!(" xmlns:n{index}='urn:{index}'"))
        .collect::<Vec<String>>()
        .concat()
}

/// GDAL_METADATA that declares `declarations` namespaces, half on the root and
/// half on its Item, to stay within the per-element attribute bound, and whose
/// Item text and attribute value repeat `xmlns` 1,200 times.
fn namespace_gdal_metadata(declarations: usize) -> Vec<u8> {
    let lookalike = " xmlns xmlns:p='u'".repeat(1200);
    let split = declarations / 2;
    let root = namespace_declarations(0, split);
    let item = namespace_declarations(split, declarations);
    let mut text = format!(
        "<GDALMetadata{root}><Item name=\"NOTE\" note=\"{lookalike}\"{item}>{lookalike}</Item></GDALMetadata>"
    )
    .into_bytes();
    text.push(0);
    text
}

/// Namespace-looking text and attribute values declare nothing and open;
/// declared namespaces are charged their in-scope copies, so six
/// directories sharing 500 declarations exceed the admission.
#[test]
fn only_declared_xml_namespaces_are_charged() {
    let lookalikes = shared_text_value(6, 42112, 2, &namespace_gdal_metadata(0));
    for (container, outcome) in open_tiff_and_geojp2("namespace-lookalikes", &lookalikes) {
        outcome.unwrap_or_else(|error| panic!("{container}: {error:?}"));
    }
    let declared = shared_text_value(6, 42112, 2, &namespace_gdal_metadata(500));
    for (container, outcome) in open_tiff_and_geojp2("namespace-declarations", &declared) {
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
            "{container}: {outcome:?}"
        );
    }
}

/// GDAL_METADATA of Items that each carry one of `attribute_groups`.
fn itemized_gdal_metadata(attribute_groups: Vec<String>) -> Vec<u8> {
    let items: String = attribute_groups
        .iter()
        .map(|attributes| format!("<Item name='n'{attributes}>v</Item>"))
        .collect::<Vec<String>>()
        .concat();
    let mut text = format!("<GDALMetadata>{items}</GDALMetadata>").into_bytes();
    text.push(0);
    text
}

/// Attribute names count as namespace declarations only when their prefix or
/// local name is `xmlns`: 1,025 `axmlnsN` attributes declare nothing, and
/// 513 `xmlns:nxmlnsN` declarations count once each, both within the
/// 1,024-declaration limit. Each Item stays within the per-element attribute
/// bound.
#[test]
fn xmlns_inside_other_attribute_names_is_not_a_declaration() {
    let groups = |count: usize, per_item: usize, name: fn(usize) -> String| {
        (0..count)
            .collect::<Vec<_>>()
            .chunks(per_item)
            .map(|chunk| chunk.iter().map(|&index| name(index)).collect())
            .collect::<Vec<String>>()
    };
    let ordinary = groups(1025, 205, |index| format!(" axmlns{index}='v'"));
    let declared = groups(513, 171, |index| {
        format!(" xmlns:nxmlns{index}='urn:{index}'")
    });
    for (name, attributes) in [("axmlns", ordinary), ("nxmlns", declared)] {
        let tiff = shared_text_value(1, 42112, 2, &itemized_gdal_metadata(attributes));
        for (container, outcome) in open_tiff_and_geojp2(name, &tiff) {
            outcome.unwrap_or_else(|error| panic!("{container} {name}: {error:?}"));
        }
    }
}

/// 250 root namespace declarations and 3,000 elements that each declare a
/// default namespace through the local name `xmlns` (`p:xmlns`), copying every
/// in-scope declaration. Counting every `xmlns` name in tags refuses it at the
/// namespace limit before the parser allocates.
#[test]
fn local_name_xmlns_declarations_count_toward_the_namespace_limit() {
    let declarations = namespace_declarations(0, 250);
    let items = "<Item name='a' p:xmlns=''/>".repeat(3000);
    let mut text = format!("<GDALMetadata{declarations}>{items}</GDALMetadata>").into_bytes();
    text.push(0);
    let tiff = shared_text_value(1, 42112, 2, &text);
    let admission = metadata_admission(tiff.len());
    let path = temporary_path("local-name-xmlns");
    std::fs::write(&path, &tiff).unwrap();
    let opened = crate::allocation::allocated_bytes(|| RasterSource::open(&path).map(|_| ()));
    std::fs::remove_file(&path).unwrap();
    let jp2 = temporary_path("local-name-xmlns.jp2");
    std::fs::write(&jp2, geojp2_with_embedded_tiff(&tiff)).unwrap();
    let embedded =
        crate::allocation::allocated_bytes(|| cugeo_raster::Jpeg2000Source::open(&jp2).map(|_| ()));
    std::fs::remove_file(&jp2).unwrap();
    for (container, (outcome, allocated)) in [("TIFF", opened), ("GeoJP2", embedded)] {
        assert!(
            allocated != 0 && allocated <= admission,
            "{container}: allocated {allocated} of {admission}"
        );
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::Unsupported(_))),
            "{container}: {outcome:?}"
        );
    }
}

/// Format validation precedes admission: a directory or value extent outside
/// the source is an I/O error even when its size would exceed the admission.
#[test]
fn out_of_source_extents_refuse_as_io_before_admission() {
    let mut truncated = Vec::new();
    truncated.extend(b"II");
    truncated.extend(42u16.to_le_bytes());
    truncated.extend(8u32.to_le_bytes());
    truncated.extend(100u16.to_le_bytes());

    let mut beyond = shared_text_value(1, 270, 2, b"d\0");
    let entry = 8 + 2 + 9 * 12;
    beyond[entry + 4..entry + 8].copy_from_slice(&(1u32 << 20).to_le_bytes());

    for (label, bytes) in [
        ("truncated-ifd", truncated),
        ("value-beyond-source", beyond),
    ] {
        let path = temporary_path(&format!("extent-{label}"));
        std::fs::write(&path, &bytes).unwrap();
        let outcome = RasterSource::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(
            matches!(outcome, Err(cugeo_raster::Error::Io(_))),
            "{label}: {:?}",
            outcome.map(|_| ())
        );
    }
}

/// Classic little-endian 1 x 1 images in `directories` chained directories,
/// each declaring `bands` contiguous samples with one stored BitsPerSample
/// value and sharing one strip of `bands` bytes.
fn one_value_samples(directories: u32, bands: u32) -> Vec<u8> {
    let ifd_size = 2 + 10 * 12 + 4;
    let pixel = 8 + directories * ifd_size;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    for index in 0..directories {
        bytes.extend(10u16.to_le_bytes());
        for entry in [
            classic_u32(256, 1),
            classic_u32(257, 1),
            classic_u16(258, 8),
            classic_u16(259, 1),
            classic_u16(262, 1),
            classic_u32(273, pixel),
            classic_u32(277, bands),
            classic_u32(278, 1),
            classic_u32(279, bands),
            classic_u16(284, 1),
        ] {
            bytes.extend(entry);
        }
        let next = if index + 1 < directories {
            8 + (index + 1) * ifd_size
        } else {
            0
        };
        bytes.extend(next.to_le_bytes());
    }
    bytes.extend(vec![0; bands as usize]);
    bytes
}

/// A small file whose one directory stores one BitsPerSample value for up to
/// the most samples a SHORT declares opens under the admission floor, as a
/// TIFF and as GeoJP2's embedded TIFF.
#[test]
fn one_stored_value_for_many_samples_opens_under_the_admission_floor() {
    for (bands, length) in [(2000, 2134), (65535, 65669)] {
        let tiff = one_value_samples(1, bands);
        assert_eq!(tiff.len(), length);
        let path = temporary_path(&format!("one-value-{bands}-samples"));
        std::fs::write(&path, &tiff).unwrap();
        let source = RasterSource::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let image = &source.info().images[0];
        assert_eq!(image.bands, bands as usize);
        assert_eq!(image.bits_per_sample, vec![8; bands as usize]);
        assert_eq!(image.sample_format, vec![1; bands as usize]);

        let path = temporary_path(&format!("one-value-{bands}-samples.jp2"));
        std::fs::write(&path, geojp2_with_embedded_tiff(&tiff)).unwrap();
        let outcome = cugeo_raster::Jpeg2000Source::open(&path);
        std::fs::remove_file(&path).unwrap();
        outcome.unwrap();
    }
}

/// The floor admits one directory's expansion per source: three directories
/// each expanding one stored value to 65535 samples exhaust it.
#[test]
fn repeated_many_sample_expansions_exhaust_the_admission_floor() {
    let tiff = one_value_samples(3, 65535);
    let path = temporary_path("one-value-65535-samples");
    std::fs::write(&path, &tiff).unwrap();
    let outcome = RasterSource::open(&path);
    std::fs::remove_file(&path).unwrap();
    assert!(
        matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
        "{:?}",
        outcome.map(|_| ())
    );

    let path = temporary_path("one-value-65535-samples.jp2");
    std::fs::write(&path, geojp2_with_embedded_tiff(&tiff)).unwrap();
    let outcome = cugeo_raster::Jpeg2000Source::open(&path);
    std::fs::remove_file(&path).unwrap();
    assert!(
        matches!(outcome, Err(cugeo_raster::Error::ResourceLimit(_))),
        "GeoJP2: {:?}",
        outcome.map(|_| ())
    );
}
