// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Geometry ORDER BY keys past 2^31 - 1 bytes through Sort, Top-K and a
//! window on the GPU, over LineStrings registered from host Arrow.
//!
//! Keys totaling 2,147,483,634 bytes (the most these rows reach below
//! 2^31) and 2,147,483,650, ordered as the reference orders them; one key of
//! 2,147,483,634 bytes, ordered after EMPTY; and one key of 2,147,483,650
//! bytes, longer than a libcudf string holds, refused with
//! `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` (a missing capability).
//!
//! Row i is a LineString of `counts[i]` points: (x, 0.5) with x the
//! `firsts[i]`-th double after 0.5, then (0, 0), (1, 1) and (0.25, 0.75)
//! repeated; then an EMPTY row and a NULL row. Every nonempty row has the box
//! [0, 1]^2, so the reference's btree order ties on the box's hash and compares the
//! serialized bodies bytewise: the type, the point count's little-endian
//! bytes, then the first point's little-endian ordinates; rows equal there
//! are equal. EMPTY sorts first and NULL last. The model of that order is
//! checked against PostgreSQL's order of the fixture's `lines`, which
//! `tools/geometry_functions_file_fixture.py` writes and these rows must
//! equal byte for byte.

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::{
        arrow::{ArrowArray, ArrowDeviceArray, ArrowSchema, ARROW_FLAG_NULLABLE},
        c_abi::cugeo_geometry_cudf_status_name,
        HostColumnValues,
    },
    file_query::{RejectionLayer, ResultGeometryEncoding},
    native_grouped_request::{ArrowGeometryColumn, ArrowGeometryEncoding, ArrowProducerRecords},
    query_cli::{
        write_tsv, LocalFileQueryError, NativeQueryBootstrap, QuerySession, SessionMemory,
    },
    source::{FileRelation, LocalFileCatalog},
};
use std::{ffi::c_void, fs, path::PathBuf, ptr};

const ORDER: &str = "ST_GeomFromWKB(g), id";

struct Lines {
    ids: Vec<i64>,
    validity: Vec<u8>,
    offsets: Vec<i64>,
    data: Vec<u8>,
    /// The ids in the modeled reference order.
    ordered: Vec<i64>,
}

impl Lines {
    fn new(counts: &[u32], firsts: &[u32]) -> Self {
        let rows = counts.len();
        let bytes: usize = counts.iter().map(|&n| 9 + 16 * n as usize).sum::<usize>() + 9;
        let mut data = Vec::with_capacity(bytes);
        let mut offsets = vec![0_i64];
        let mut keys = Vec::with_capacity(rows + 1);
        for (i, (&count, &first)) in counts.iter().zip(firsts).enumerate() {
            let mut x = 0.5_f64;
            for _ in 0..first {
                x = f64::from_bits(x.to_bits() + 1);
            }
            let start = data.len();
            data.push(1);
            data.extend_from_slice(&2_u32.to_le_bytes());
            data.extend_from_slice(&count.to_le_bytes());
            for point in [(x, 0.5_f64), (0.0, 0.0), (1.0, 1.0)] {
                data.extend_from_slice(&point.0.to_le_bytes());
                data.extend_from_slice(&point.1.to_le_bytes());
            }
            let rest: Vec<u8> = [0.25_f64.to_le_bytes(), 0.75_f64.to_le_bytes()].concat();
            for _ in 3..count {
                data.extend_from_slice(&rest);
            }
            keys.push((1_u8, data[start + 1..start + 25].to_vec(), i as i64));
            offsets.push(data.len() as i64);
        }
        data.push(1);
        data.extend_from_slice(&2_u32.to_le_bytes());
        data.extend_from_slice(&0_u32.to_le_bytes());
        offsets.push(data.len() as i64);
        offsets.push(data.len() as i64);
        keys.push((0, Vec::new(), rows as i64));
        keys.sort();
        let mut ordered: Vec<i64> = keys.iter().map(|key| key.2).collect();
        ordered.push(rows as i64 + 1);
        let mut validity = vec![0xff_u8; (rows + 2).div_ceil(8)];
        validity[(rows + 1) / 8] &= !(1 << ((rows + 1) % 8));
        Self {
            ids: (0..rows as i64 + 2).collect(),
            validity,
            offsets,
            data,
            ordered,
        }
    }

    fn key_bytes(&self) -> u64 {
        // A key is the WKB's 9-byte header replaced by 18 bytes, then the
        // same 16 bytes per point; the NULL row has none.
        self.data.len() as u64 + 9 * (self.ids.len() as u64 - 1)
    }
}

/// The rows of the fixture's `lines`.
fn fixture_lines() -> Lines {
    let counts = [3, 4, 259, 260, 3, 4, 259, 260, 3, 260, 4, 259, 3];
    let firsts: Vec<u32> = (0..13)
        .map(|i| if i < 12 { (i * 7) % 13 } else { 0 })
        .collect();
    Lines::new(&counts, &firsts)
}

/// Panics unless `fixture_lines` holds the rows of the fixture's
/// `lines.parquet` byte for byte and the model orders them as PostgreSQL does.
fn check_model() {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geometry-functions");
    let lines = fixture_lines();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("lines", fixtures.join("lines.parquet"))
        .unwrap();
    let host = session()
        .execute(
            "SELECT id, geom FROM lines ORDER BY id",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap()
        .export_host()
        .unwrap();
    let [ids, geoms] = host.columns() else {
        panic!("lines.parquet: expected the columns id and geom");
    };
    let (HostColumnValues::Int64(ids), HostColumnValues::Binary(geoms)) =
        (ids.values(), geoms.values())
    else {
        panic!("lines.parquet: expected an Int64 id and a binary geom");
    };
    assert_eq!(&ids[..], &lines.ids[..], "lines.parquet ids");
    let valid = host.columns()[1].validity();
    for (row, geom) in geoms.iter().enumerate() {
        let present = (lines.validity[row / 8] >> (row % 8)) & 1 == 1;
        assert_eq!(
            valid.is_none_or(|valid| valid[row] != 0),
            present,
            "row {row} validity"
        );
        if present {
            let bytes = &lines.data[lines.offsets[row] as usize..lines.offsets[row + 1] as usize];
            assert_eq!(&geom[..], bytes, "row {row} WKB");
        }
    }
    let expected = fs::read_to_string(fixtures.join("order-by-line-count-bytes.tsv")).unwrap();
    let expected: Vec<i64> = expected.lines().map(|id| id.parse().unwrap()).collect();
    assert_eq!(lines.ordered, expected);
}

struct Owned {
    _lines: Lines,
    root_buffers: [*const c_void; 1],
    id_buffers: [*const c_void; 2],
    g_buffers: [*const c_void; 3],
    children: [ArrowArray; 2],
    child_pointers: [*mut ArrowArray; 2],
}

unsafe extern "C" fn release_child(array: *mut ArrowArray) {
    // SAFETY: the consumer releases a live child once; the root owns its storage.
    unsafe { (*array).release = None };
}

unsafe extern "C" fn release_root(array: *mut ArrowArray) {
    // SAFETY: private_data is the Box this array's builder leaked.
    unsafe {
        drop(Box::from_raw((*array).private_data.cast::<Owned>()));
        (*array).release = None;
    }
}

struct SchemaOwned {
    children: [ArrowSchema; 2],
    child_pointers: [*mut ArrowSchema; 2],
}

unsafe extern "C" fn release_child_schema(schema: *mut ArrowSchema) {
    // SAFETY: as release_child.
    unsafe { (*schema).release = None };
}

unsafe extern "C" fn release_root_schema(schema: *mut ArrowSchema) {
    // SAFETY: private_data is the Box this schema's builder leaked.
    unsafe {
        drop(Box::from_raw((*schema).private_data.cast::<SchemaOwned>()));
        (*schema).release = None;
    }
}

/// `lines` as one host Arrow batch: `id` Int64, `g` LargeBinary WKB.
fn records(lines: Lines) -> ArrowProducerRecords {
    let rows = lines.ids.len() as i64;
    let mut owned = Box::new(Owned {
        root_buffers: [ptr::null()],
        id_buffers: [ptr::null(), lines.ids.as_ptr().cast()],
        g_buffers: [
            lines.validity.as_ptr().cast(),
            lines.offsets.as_ptr().cast(),
            lines.data.as_ptr().cast(),
        ],
        _lines: lines,
        children: [ArrowArray::default(), ArrowArray::default()],
        child_pointers: [ptr::null_mut(); 2],
    });
    for (child, (buffers, nulls)) in [
        (owned.id_buffers.as_mut_ptr(), (2, 0)),
        (owned.g_buffers.as_mut_ptr(), (3, 1)),
    ]
    .into_iter()
    .enumerate()
    {
        owned.children[child] = ArrowArray {
            length: rows,
            null_count: nulls.1,
            n_buffers: nulls.0,
            buffers,
            release: Some(release_child),
            ..ArrowArray::default()
        };
    }
    owned.child_pointers = [&mut owned.children[0], &mut owned.children[1]];
    let array = ArrowArray {
        length: rows,
        n_buffers: 1,
        n_children: 2,
        buffers: owned.root_buffers.as_mut_ptr(),
        children: owned.child_pointers.as_mut_ptr(),
        release: Some(release_root),
        private_data: Box::into_raw(owned).cast(),
        ..ArrowArray::default()
    };
    let mut fields = Box::new(SchemaOwned {
        children: [
            ArrowSchema {
                format: c"l".as_ptr(),
                name: c"id".as_ptr(),
                release: Some(release_child_schema),
                ..ArrowSchema::default()
            },
            ArrowSchema {
                format: c"Z".as_ptr(),
                name: c"g".as_ptr(),
                flags: ARROW_FLAG_NULLABLE,
                release: Some(release_child_schema),
                ..ArrowSchema::default()
            },
        ],
        child_pointers: [ptr::null_mut(); 2],
    });
    fields.child_pointers = [&mut fields.children[0], &mut fields.children[1]];
    let schema = ArrowSchema {
        format: c"+s".as_ptr(),
        name: c"".as_ptr(),
        n_children: 2,
        children: fields.child_pointers.as_mut_ptr(),
        release: Some(release_root_schema),
        private_data: Box::into_raw(fields).cast(),
        ..ArrowSchema::default()
    };
    let batch = ArrowDeviceArray {
        array,
        ..ArrowDeviceArray::default()
    };
    // SAFETY: both roots are live, owned only here, and own their storage.
    unsafe { ArrowProducerRecords::new(schema, vec![batch]) }
}

fn session() -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap()
}

/// Sort, Top-K and window queries over `lines` registered as `t`: each
/// query's first column, or its failure.
fn run_orders(lines: Lines) -> Vec<(&'static str, Result<Vec<i64>, LocalFileQueryError>)> {
    let mut session = session();
    let geometry = [ArrowGeometryColumn {
        name: "g".to_owned(),
        encoding: ArrowGeometryEncoding::Wkb,
    }];
    let table = session
        .register_arrow(records(lines), &geometry, false)
        .unwrap();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_registered(FileRelation::new("t").unwrap(), table)
        .unwrap();
    let queries = [
        ("sort", format!("SELECT id FROM t ORDER BY {ORDER}")),
        (
            "top-k",
            format!("SELECT id FROM t ORDER BY {ORDER} LIMIT 5"),
        ),
        (
            "window",
            format!("SELECT id, row_number() OVER (ORDER BY {ORDER}) AS r FROM t ORDER BY r"),
        ),
    ];
    queries
        .into_iter()
        .map(|(label, sql)| {
            let outcome = session
                .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
                .map(|mut result| {
                    let host = result.export_host().unwrap();
                    let mut tsv = Vec::new();
                    write_tsv(&host, &mut tsv).unwrap();
                    String::from_utf8(tsv)
                        .unwrap()
                        .lines()
                        .skip(1)
                        .map(|row| row.split('\t').next().unwrap().parse().unwrap())
                        .collect()
                });
            (label, outcome)
        })
        .collect()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; tier:on-demand (about 8 GiB of device and 4 GiB of host memory); run tools/live_tests.py"]
fn geometry_order_keys_past_2_31_bytes_order_as_postgis() {
    check_model();
    let rows = 64_u64;
    for past in [false, true] {
        let points = (i32::MAX as u64 - 18 * (rows + 1)) / 16 + u64::from(past);
        let counts: Vec<u32> = (0..rows)
            .map(|i| (points / rows + u64::from(i < points % rows)) as u32)
            .collect();
        let firsts: Vec<u32> = (0..rows as u32).collect();
        let lines = Lines::new(&counts, &firsts);
        let key_bytes = lines.key_bytes();
        assert_eq!(key_bytes, if past { 2_147_483_650 } else { 2_147_483_634 });
        let ordered = lines.ordered.clone();
        for (query, outcome) in run_orders(lines) {
            let ids = outcome.unwrap_or_else(|error| panic!("{query} at {key_bytes}: {error}"));
            let want = if query == "top-k" {
                &ordered[..5]
            } else {
                &ordered[..]
            };
            assert_eq!(ids, want, "{query} at {key_bytes} key bytes");
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; tier:on-demand (about 8 GiB of device and 4 GiB of host memory); run tools/live_tests.py"]
fn a_geometry_order_key_below_2_31_bytes_sorts_after_empty() {
    let lines = Lines::new(&[134_217_726], &[0]);
    assert_eq!(lines.key_bytes(), 2_147_483_634 + 18);
    assert_eq!(lines.ordered, [1, 0, 2]);
    for (query, outcome) in run_orders(lines) {
        let ids = outcome.unwrap_or_else(|error| panic!("{query}: {error}"));
        assert_eq!(ids, [1, 0, 2], "{query}");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; tier:on-demand (about 8 GiB of device and 4 GiB of host memory); run tools/live_tests.py"]
fn a_geometry_order_key_past_2_31_bytes_is_refused() {
    let lines = Lines::new(&[134_217_727], &[0]);
    assert_eq!(lines.key_bytes(), 18 + 16 * 134_217_727 + 18);
    for (query, outcome) in run_orders(lines) {
        let error = outcome.expect_err(query);
        let failure = error
            .stage_failure()
            .unwrap_or_else(|| panic!("{query}: no query stage raised the failure: {error}"));
        assert_eq!(
            (
                failure.layer(),
                failure
                    .native_status()
                    .and_then(cugeo_geometry_cudf_status_name),
                failure.refusal_class(),
            ),
            (
                RejectionLayer::Native,
                Some("CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED"),
                Some(RefusalClass::MissingCapability),
            ),
            "{query}: {error}"
        );
    }
}
