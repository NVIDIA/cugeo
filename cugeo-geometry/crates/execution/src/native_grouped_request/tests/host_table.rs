// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of the checks that turn native host column storage into a
//! columnar host table column against its Arrow format.

use super::super::host_table::{geoarrow_schema_fits, host_column};
use super::*;

fn field(value_type: ValueType) -> Field {
    Field {
        id: FieldId(7),
        name: "value".into(),
        value_type,
    }
}

fn refused(
    result: Result<HostResultColumn, NativeGroupedRequestError>,
    detail: &str,
) -> NativeGroupedRequestError {
    let Err(error) = result else {
        panic!("the storage was admitted; expected `{detail}`");
    };
    assert_eq!(error.status(), None);
    assert!(error.to_string().contains(detail), "{error}");
    error
}

#[test]
fn boolean_bytes_pack_into_an_arrow_bitmap_with_validity() {
    let column = host_column(
        field(ValueType::boolean(true)),
        HostColumnStorage::Boolean {
            values: vec![1, 0, 1, 1, 0, 0, 0, 0, 1],
            validity: Some(vec![1, 1, 0, 1, 1, 1, 1, 1, 1]),
        },
        b"b",
    )
    .unwrap();
    let HostResultValues::Boolean(bitmap) = column.values() else {
        panic!("a boolean column has a bitmap");
    };
    assert_eq!(&bitmap[..], &[0b0000_1101, 0b0000_0001]);
    assert_eq!(column.null_count(), 1);
    assert!(column.is_valid(1));
    assert!(!column.is_valid(2));
}

#[test]
fn a_boolean_byte_other_than_zero_or_one_is_refused() {
    refused(
        host_column(
            field(ValueType::boolean(false)),
            HostColumnStorage::Boolean {
                values: vec![0, 2],
                validity: None,
            },
            b"b",
        ),
        "neither 0 nor 1",
    );
}

#[test]
fn storage_of_another_arrow_format_is_refused() {
    refused(
        host_column(
            field(ValueType::int64(false)),
            HostColumnStorage::Int64 {
                values: vec![1],
                validity: None,
            },
            b"g",
        ),
        "differs from its Arrow format",
    );
}

#[test]
fn validity_of_another_length_is_refused() {
    refused(
        host_column(
            field(ValueType::int64(true)),
            HostColumnStorage::Int64 {
                values: vec![1, 2],
                validity: Some(vec![1]),
            },
            b"l",
        ),
        "validity length",
    );
}

#[test]
fn text_offsets_must_cover_the_bytes_in_order() {
    for offsets in [vec![0, 3, 2], vec![0, 4], vec![1, 3]] {
        refused(
            host_column(
                field(ValueType::text(false)),
                HostColumnStorage::Text {
                    offsets,
                    chars: b"abc".to_vec(),
                    validity: None,
                },
                b"U",
            ),
            "",
        );
    }
}

#[test]
fn text_rows_must_be_utf8_at_every_offset() {
    let split = "é".as_bytes().to_vec();
    refused(
        host_column(
            field(ValueType::text(false)),
            HostColumnStorage::Text {
                offsets: vec![0, 1, 2],
                chars: split,
                validity: None,
            },
            b"U",
        ),
        "not valid UTF-8",
    );
    refused(
        host_column(
            field(ValueType::text(false)),
            HostColumnStorage::Text {
                offsets: vec![0, 1],
                chars: vec![0xff],
                validity: None,
            },
            b"U",
        ),
        "not valid UTF-8",
    );
}

#[test]
fn text_and_binary_keep_int64_offsets_and_bytes() {
    let text = host_column(
        field(ValueType::text(true)),
        HostColumnStorage::Text {
            offsets: vec![0, 3, 3, 5],
            chars: "héllo".as_bytes()[..5].to_vec(),
            validity: Some(vec![1, 0, 1]),
        },
        b"U",
    )
    .unwrap();
    let HostResultValues::Text { offsets, bytes } = text.values() else {
        panic!("a text column keeps offsets and bytes");
    };
    assert_eq!(offsets, &[0, 3, 3, 5]);
    assert_eq!(bytes, "héll".as_bytes());
    assert_eq!(text.null_count(), 1);
    let binary = host_column(
        field(ValueType::binary(false)),
        HostColumnStorage::Binary {
            offsets: vec![0, 0, 3],
            bytes: vec![1, 2, 3],
            validity: None,
            layout: 0,
        },
        b"Z",
    )
    .unwrap();
    assert!(
        matches!(binary.values(), HostResultValues::Binary { offsets, .. } if offsets == &[0, 0, 3])
    );
    assert_eq!(binary.null_count(), 0);
}

#[test]
fn a_child_moved_out_of_a_host_batch_keeps_its_buffers_and_the_table() {
    use super::super::host_table::HostResultTable;
    use crate::data::arrow::{ArrowArray, ArrowArrayStream, ArrowSchema, SchemaCopy};

    unsafe extern "C" fn release_borrowed(schema: *mut ArrowSchema) {
        // SAFETY: called with the live test schema, whose strings are static.
        unsafe { (*schema).release = None };
    }
    let mut child = ArrowSchema {
        format: c"l".as_ptr(),
        name: c"value".as_ptr(),
        release: Some(release_borrowed),
        ..ArrowSchema::default()
    };
    let mut children = [ptr::from_mut(&mut child)];
    let root = ArrowSchema {
        format: c"+s".as_ptr(),
        n_children: 1,
        children: children.as_mut_ptr(),
        release: Some(release_borrowed),
        ..ArrowSchema::default()
    };
    // SAFETY: `root` is a live, well-formed schema for this call.
    let schema = Arc::new(unsafe { SchemaCopy::of(&root) }.unwrap());
    let table = Arc::new(
        HostResultTable::new(
            3,
            &[field(ValueType::int64(false))],
            vec![HostColumnStorage::Int64 {
                values: vec![10, 20, 30],
                validity: None,
            }],
            schema,
        )
        .unwrap(),
    );
    let mut stream: ArrowArrayStream = HostResultTable::arrow_stream(&table).unwrap();
    let mut batch = ArrowArray::default();
    // SAFETY: the stream is live and `batch` is writable storage for one array.
    assert_eq!(
        unsafe { stream.get_next.unwrap()(&mut stream, &mut batch) },
        0
    );
    // Move the child out as the Arrow C data interface allows: copy it and
    // mark the slot released.
    // SAFETY: the batch is live with one child.
    let mut moved = unsafe {
        let slot = *batch.children;
        let moved = ptr::read(slot);
        (*slot).release = None;
        moved
    };
    let weak = Arc::downgrade(&table);
    drop(table);
    // SAFETY: the batch and stream are live and released once each.
    unsafe {
        batch.release.unwrap()(&mut batch);
        stream.release.unwrap()(&mut stream);
    }
    assert!(weak.upgrade().is_some(), "the moved child keeps the table");
    // SAFETY: the moved child is live; buffer 1 holds its three Int64 values.
    let values = unsafe { std::slice::from_raw_parts((*moved.buffers.add(1)).cast::<i64>(), 3) };
    assert_eq!(values, &[10, 20, 30]);
    // SAFETY: the moved child is live and released once.
    unsafe { moved.release.unwrap()(&mut moved) };
    assert!(moved.release.is_none() && moved.private_data.is_null());
    assert!(weak.upgrade().is_none(), "the last release frees the table");
}

/// A GeoArrow field's device export schema fits a host column only when it
/// nests one large list per level around a struct of one binary64 child per
/// ordinate: a MultiLineString XY schema (two lists, x and y) fits two
/// levels of two ordinates and nothing else, and not with another innermost
/// format than `+s` or another ordinate format than `g`.
// Tier: every merge.
#[test]
fn a_geoarrow_schema_fits_only_its_levels_and_ordinates() {
    use crate::data::arrow::ArrowSchema;
    use std::ffi::CStr;
    use std::ptr;

    fn node(format: &'static CStr, children: &mut [*mut ArrowSchema]) -> ArrowSchema {
        ArrowSchema {
            format: format.as_ptr(),
            n_children: children.len() as i64,
            children: if children.is_empty() {
                ptr::null_mut()
            } else {
                children.as_mut_ptr()
            },
            ..ArrowSchema::default()
        }
    }
    let mut x = node(c"g", &mut []);
    let mut y = node(c"g", &mut []);
    let mut ordinates = [ptr::from_mut(&mut x), ptr::from_mut(&mut y)];
    let mut vertex = node(c"+s", &mut ordinates);
    let mut vertices = [ptr::from_mut(&mut vertex)];
    let mut inner = node(c"+L", &mut vertices);
    let mut lines = [ptr::from_mut(&mut inner)];
    let outer = node(c"+L", &mut lines);
    // SAFETY: every node and child array above is live for the calls.
    unsafe {
        assert!(geoarrow_schema_fits(&outer, 2, 2));
        assert!(!geoarrow_schema_fits(&outer, 1, 2));
        assert!(!geoarrow_schema_fits(&outer, 3, 2));
        assert!(!geoarrow_schema_fits(&outer, 2, 3));
        assert!(!geoarrow_schema_fits(&inner, 2, 2));
        // The right counts under a wrong innermost or ordinate format.
        let vertex = vertices[0];
        for format in [c"+L", c"+l"] {
            (*vertex).format = format.as_ptr();
            assert!(!geoarrow_schema_fits(&outer, 2, 2));
        }
        (*vertex).format = c"+s".as_ptr();
        (*ordinates[1]).format = c"f".as_ptr();
        assert!(!geoarrow_schema_fits(&outer, 2, 2));
        (*ordinates[1]).format = c"g".as_ptr();
        assert!(geoarrow_schema_fits(&outer, 2, 2));
    }
}
