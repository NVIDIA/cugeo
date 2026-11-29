// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::inspect_channel_definitions;
use super::parse_jp2_header;
use super::read_box_header;
use super::ChannelValidity;
use super::SliceReader;
use crate::tiff::writer_session::AdmissionScope;
use crate::ColorInterpretation;
use crate::Error;
use crate::MemoryAdmission;

#[test]
fn channel_table_storage_refuses_before_allocation_and_releases_temporary_flags() {
    let bytes = include_bytes!("../../tests/data/jpeg2000_masks/color_cdef.jp2");
    let reader = SliceReader(bytes);
    let offset = bytes.windows(4).position(|value| value == b"cdef").unwrap() - 4;
    let header = read_box_header(&reader, offset as u64, bytes.len() as u64, "cdef").unwrap();
    // Three byte-sized coverage flags and three LP64 associations coexist;
    // the flags are temporary, and the association table survives return.
    assert_eq!(std::mem::size_of::<usize>(), 8);
    let refused = MemoryAdmission::try_new(26, 8).unwrap();
    {
        let _scope = AdmissionScope::enter(&refused);
        assert!(matches!(
            inspect_channel_definitions(&reader, header, 3),
            Err(Error::ResourceLimit(_))
        ));
    }
    assert_eq!(refused.info().unwrap().current_bytes, 0);
    let admitted = MemoryAdmission::try_new(27, 8).unwrap();
    let table = {
        let _scope = AdmissionScope::enter(&admitted);
        let (validity, table) = inspect_channel_definitions(&reader, header, 3).unwrap();
        assert_eq!(validity, ChannelValidity::Color);
        assert_eq!(&*table, &[1, 2, 3]);
        table
    };
    assert_eq!(admitted.info().unwrap().peak_bytes, 27);
    assert_eq!(admitted.info().unwrap().current_bytes, 24);
    drop(table);
    assert_eq!(admitted.info().unwrap().current_bytes, 0);
}

#[test]
fn complete_header_retains_color_storage_after_component_workspaces_drop() {
    let bytes = include_bytes!("../../tests/data/jpeg2000_masks/color_cdef.jp2");
    let reader = SliceReader(bytes);
    let offset = bytes.windows(4).position(|value| value == b"jp2h").unwrap() - 4;
    let header = read_box_header(&reader, offset as u64, bytes.len() as u64, "jp2h").unwrap();
    let admission = MemoryAdmission::try_new(1000, 16).unwrap();
    let colors = {
        let _scope = AdmissionScope::enter(&admission);
        let (info, validity, colors) = parse_jp2_header(&reader, header).unwrap();
        assert_eq!(info.components, 3);
        assert_eq!(validity, ChannelValidity::Color);
        assert_eq!(
            &*colors,
            &[
                ColorInterpretation::Red,
                ColorInterpretation::Green,
                ColorInterpretation::Blue
            ]
        );
        colors
    };
    assert!(admission.info().unwrap().current_bytes > 0);
    drop(colors);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}
