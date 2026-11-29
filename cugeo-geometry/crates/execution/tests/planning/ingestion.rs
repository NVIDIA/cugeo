// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{framed, ErrorKind, PointBuilder, ZoneBuilder};

fn uint(out: &mut Vec<u8>, n: u32, little: bool) {
    out.extend(if little {
        n.to_le_bytes()
    } else {
        n.to_be_bytes()
    });
}
fn header(family: u32, dimensions: u32, little: bool, iso: bool, srid: Option<i32>) -> Vec<u8> {
    let mut out = vec![u8::from(little)];
    let ty = if iso {
        family + 1000 * dimensions
    } else {
        family
            | if dimensions & 1 != 0 { 0x80000000 } else { 0 }
            | if dimensions & 2 != 0 { 0x40000000 } else { 0 }
            | if srid.is_some() { 0x20000000 } else { 0 }
    };
    uint(&mut out, ty, little);
    if let Some(srid) = srid {
        uint(&mut out, srid as u32, little);
    }
    out
}
fn point(bits: [u64; 4], dimensions: u32, little: bool, iso: bool) -> Vec<u8> {
    let mut out = header(
        1,
        dimensions,
        little,
        iso,
        if iso { None } else { Some(4326) },
    );
    for (i, bits) in bits.into_iter().enumerate() {
        if i < 2 || i == 2 && dimensions & 1 != 0 || i == 3 && dimensions & 2 != 0 {
            out.extend(if little {
                bits.to_le_bytes()
            } else {
                bits.to_be_bytes()
            });
        }
    }
    out
}
fn polygon() -> Vec<u8> {
    let mut out = header(3, 0, true, true, None);
    uint(&mut out, 1, true);
    uint(&mut out, 5, true);
    for c in [0f64, 0., 4., 0., 4., 4., 0., 4., 0., 0.] {
        out.extend(c.to_le_bytes());
    }
    out
}

#[test]
fn original_bits_dimensions_orders_and_srid() {
    let bits = [
        (-0f64).to_bits(),
        1,
        0x7ff8000000001234,
        f64::NEG_INFINITY.to_bits(),
    ];
    for dim in 0..4 {
        for little in [false, true] {
            for iso in [false, true] {
                let mut b = PointBuilder::new(4326);
                b.push(Some(&point(bits, dim, little, iso))).unwrap();
                let p = b.finish().unwrap();
                let c = p.coordinates();
                assert_eq!(c[0].to_bits(), bits[0]);
                assert_eq!(c[1].to_bits(), bits[1]);
                assert_eq!(c[2].to_bits(), if dim & 1 != 0 { bits[2] } else { 0 });
                assert_eq!(c[3].to_bits(), if dim & 2 != 0 { bits[3] } else { 0 });
                assert_eq!(p.dimensions(), &[dim as u8]);
                assert!(p.assurance_reason().is_none());
            }
        }
    }
    let mut b = PointBuilder::new(3857);
    assert_eq!(
        b.push(Some(&point(bits, 0, true, false))).unwrap_err().kind,
        ErrorKind::InvalidInput
    );
}

#[test]
fn null_empty_and_ambiguous_point() {
    let mut b = PointBuilder::new(4326);
    b.push(None).unwrap();
    b.push(Some(&point([f64::NAN.to_bits(); 4], 3, true, false)))
        .unwrap();
    let mut bits = [f64::NAN.to_bits(); 4];
    bits[3] = 1f64.to_bits();
    assert!(b.push(Some(&point(bits, 3, true, false))).is_err());
    let p = b.finish().unwrap();
    assert_eq!(p.states(), &[0, 1]);
    assert_eq!(p.dimensions(), &[0, 3]);
    assert_eq!(p.coordinates(), &[0.; 8]);
}

#[test]
fn multipart_empty_children_and_atomic_failed_append() {
    let mut b = ZoneBuilder::new(0);
    let poly = polygon();
    b.push(Some(&poly), Some(i64::MIN)).unwrap();
    for end in 0..poly.len() {
        assert!(b.push(Some(&poly[..end]), None).is_err());
        assert_eq!(b.len(), 1);
    }
    let mut trailing = poly.clone();
    trailing.push(0);
    assert!(b.push(Some(&trailing), None).is_err());
    let mut multi = header(6, 0, false, true, None);
    uint(&mut multi, 2, false);
    let mut empty = header(3, 0, false, true, None);
    uint(&mut empty, 0, false);
    multi.extend(empty);
    multi.extend(poly);
    b.push(Some(&multi), None).unwrap();
    b.push(None, Some(i64::MAX)).unwrap();
    let z = b.finish().unwrap();
    assert_eq!(z.row_parts(), &[0, 1, 3, 3]);
    assert_eq!(z.part_rings(), &[0, 1, 1, 2]);
    assert_eq!(z.ring_coordinates(), &[0, 5, 10]);
    assert_eq!(z.families(), &[3, 6, 3]);
    assert_eq!(z.states(), &[2, 2, 0]);
    assert_eq!(z.id_valid(), &[1, 0, 1]);
    assert_eq!(z.ids(), &[i64::MIN, 0, i64::MAX]);
}

#[test]
fn malformed_counts_flags_and_type_barriers() {
    let mut b = ZoneBuilder::new(0);
    let mut bad = header(3, 0, true, true, None);
    uint(&mut bad, u32::MAX, true);
    assert!(b.push(Some(&bad), None).is_err());
    for ty in [0, 8, 4001, 0x10000001, 0x200003e9] {
        let mut raw = vec![1];
        uint(&mut raw, ty, true);
        assert!(b.push(Some(&raw), None).is_err());
    }
    for family in [2, 4, 5, 7] {
        assert_eq!(
            b.push(Some(&header(family, 0, true, true, None)), None)
                .unwrap_err()
                .kind,
            ErrorKind::Unsupported
        );
    }
    let mut wrong_child = header(6, 0, true, true, None);
    uint(&mut wrong_child, 1, true);
    wrong_child.extend(point([0; 4], 0, true, true));
    assert!(b.push(Some(&wrong_child), None).is_err());
    assert!(b.is_empty());
}

#[test]
fn assurance_is_version_bound_and_never_decoded() {
    let a = PointBuilder::new(0).finish().unwrap();
    let b = PointBuilder::new(0).finish().unwrap();
    assert_ne!(a.version(), b.version());
    assert!(a.declare_validity(" ", true).is_err());
    let valid = a
        .declare_validity("externally checked original version", true)
        .unwrap();
    assert_eq!(a.version(), valid.version());
    assert!(a.assurance_reason().is_none());
    assert_eq!(
        valid.assurance_reason(),
        Some("externally checked original version")
    );
}

#[test]
fn framed_limits_truncation_and_nulls() {
    let mut bytes = b"SXWKB\x01P\0".to_vec();
    bytes.extend(0i32.to_le_bytes());
    bytes.extend(u64::MAX.to_le_bytes());
    assert_eq!(
        framed::read_points(bytes.as_slice(), 32).unwrap().states(),
        &[0]
    );
    let mut oversized = bytes.clone();
    oversized.extend(100u64.to_le_bytes());
    assert_eq!(
        framed::read_points(oversized.as_slice(), 32)
            .err()
            .unwrap()
            .kind,
        ErrorKind::Capacity
    );
    bytes.push(1);
    assert!(framed::read_points(bytes.as_slice(), 32).is_err());
    assert!(framed::read_zones(bytes.as_slice(), 32).is_err());
}

#[test]
fn bounded_malformed_input_sweep_never_panics() {
    // Deterministic mutation of independent valid wire bytes, including length
    // fields. Rejections must leave a fresh builder usable, without huge allocs.
    let original = polygon();
    for i in 0..original.len() {
        for byte in [0, 1, 0x7f, 0xff] {
            let mut raw = original.clone();
            raw[i] = byte;
            let mut b = ZoneBuilder::new(0);
            if b.push(Some(&raw), None).is_err() {
                assert!(b.is_empty());
            }
            b.push(None, Some(7)).unwrap();
            assert_eq!(b.finish().unwrap().ids().last(), Some(&7));
        }
    }
}
