// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Spatial value errors and guarded full rows through Arrow registration,
//! ordinary SQL lowering and native execution, against the stage oracle.

use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    data::{
        arrow::{
            ArrowArray, ArrowDeviceArray, ArrowSchema, ArrowStreamReader, ARROW_FLAG_NULLABLE,
        },
        c_abi::{
            CUGEO_GEOMETRY_CUDF_MIXED_SRID, CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS,
            CUGEO_GEOMETRY_CUDF_SRID_MISMATCH,
        },
        HostColumnValues,
    },
    file_query::{RejectionLayer, ResultGeometryEncoding},
    native_grouped_request::{
        ArrowGeometryColumn, ArrowGeometryEncoding, ArrowProducerRecords, HostResultTable,
    },
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{
        write_tsv, LocalFileQueryError, NativeQueryBootstrap, QuerySession, SessionMemory,
    },
    source::{FileRelation, LocalFileCatalog},
};
use serde_json::Value;
use std::{
    ffi::{c_void, CString},
    fmt::Write as _,
    fs,
    path::PathBuf,
    process::Command,
    ptr,
    sync::Arc,
};

const CHILD: &str = "SPATIAL_EXECUTION_ERROR_PARITY_CHILD";

struct Column {
    validity: Vec<u8>,
    integers: Vec<i64>,
    decimals: Vec<i128>,
    offsets: Vec<i64>,
    bytes: Vec<u8>,
    buffers: Vec<*const c_void>,
}
struct Batch {
    _columns: Vec<Column>,
    root_buffers: [*const c_void; 1],
    children: Vec<ArrowArray>,
    pointers: Vec<*mut ArrowArray>,
}
struct Schema {
    _names: Vec<CString>,
    _formats: Vec<CString>,
    _metadata: Vec<Vec<u8>>,
    children: Vec<ArrowSchema>,
    pointers: Vec<*mut ArrowSchema>,
}
unsafe extern "C" fn release_child(array: *mut ArrowArray) {
    // SAFETY: a live child is released once; its root owns the buffers.
    unsafe {
        (*array).release = None;
    }
}
unsafe extern "C" fn release_batch(array: *mut ArrowArray) {
    // SAFETY: the builder transferred this Box to the one live root.
    unsafe {
        drop(Box::from_raw((*array).private_data.cast::<Batch>()));
        (*array).release = None;
    }
}
unsafe extern "C" fn release_field(schema: *mut ArrowSchema) {
    // SAFETY: a live field is released once; its root owns the strings.
    unsafe {
        (*schema).release = None;
    }
}
unsafe extern "C" fn release_schema(schema: *mut ArrowSchema) {
    // SAFETY: the builder transferred this Box to the one live root.
    unsafe {
        drop(Box::from_raw((*schema).private_data.cast::<Schema>()));
        (*schema).release = None;
    }
}
fn hex(text: &str) -> Vec<u8> {
    assert_eq!(text.len() % 2, 0);
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
fn metadata(srid: Option<i64>) -> Vec<u8> {
    let mut out = 3_i32.to_le_bytes().to_vec();
    let crs = match srid {
        Some(srid) => serde_json::json!({"crs":{"type":"GeographicCRS","name":"WGS 84","id":{"authority":"EPSG","code":srid}}}).to_string(),
        None => "{\"crs\":null}".to_owned(),
    };
    for (key, value) in [
        ("ARROW:extension:name", "geoarrow.wkb"),
        ("ARROW:extension:metadata", crs.as_str()),
        ("spatial-cudf.geometry-encoding", "ewkb"),
    ] {
        for text in [key.as_bytes(), value.as_bytes()] {
            out.extend_from_slice(&(text.len() as i32).to_le_bytes());
            out.extend_from_slice(text);
        }
    }
    out
}
fn records(
    table: &Value,
    chunked: bool,
    declared: Option<i64>,
) -> (ArrowSchema, Vec<ArrowDeviceArray>) {
    let fields = table["columns"].as_array().unwrap();
    let rows = table["rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    let mut schema = Box::new(Schema {
        _names: fields
            .iter()
            .map(|f| CString::new(f["name"].as_str().unwrap()).unwrap())
            .collect(),
        _formats: fields
            .iter()
            .map(|f| {
                CString::new(match f["tag"].as_str().unwrap() {
                    "i" => "l",
                    "d" => "d:15,5",
                    "g" => "Z",
                    other => panic!("input tag {other}"),
                })
                .unwrap()
            })
            .collect(),
        _metadata: fields
            .iter()
            .map(|f| {
                if f["tag"] == "g" {
                    metadata(declared)
                } else {
                    Vec::new()
                }
            })
            .collect(),
        children: Vec::new(),
        pointers: Vec::new(),
    });
    for (slot, field) in fields.iter().enumerate() {
        schema.children.push(ArrowSchema {
            name: schema._names[slot].as_ptr(),
            format: schema._formats[slot].as_ptr(),
            metadata: if schema._metadata[slot].is_empty() {
                ptr::null()
            } else {
                schema._metadata[slot].as_ptr().cast()
            },
            flags: if field["nullable"].as_bool().unwrap_or(true) {
                ARROW_FLAG_NULLABLE
            } else {
                0
            },
            release: Some(release_field),
            ..ArrowSchema::default()
        });
    }
    schema.pointers = schema.children.iter_mut().map(|c| c as *mut _).collect();
    let schema_root = ArrowSchema {
        format: c"+s".as_ptr(),
        name: c"".as_ptr(),
        n_children: fields.len() as i64,
        children: schema.pointers.as_mut_ptr(),
        release: Some(release_schema),
        private_data: Box::into_raw(schema).cast(),
        ..ArrowSchema::default()
    };
    let ranges: Vec<_> = if chunked {
        std::iter::once((0, 0))
            .chain((0..rows.len()).map(|i| (i, i + 1)))
            .collect()
    } else {
        vec![(0, rows.len())]
    };
    let mut batches = Vec::new();
    for (first, last) in ranges {
        let count = last - first;
        let mut columns = Vec::new();
        let mut children = Vec::new();
        for (slot, field) in fields.iter().enumerate() {
            let mut column = Column {
                validity: vec![0; count.div_ceil(8)],
                integers: Vec::new(),
                decimals: Vec::new(),
                offsets: vec![0],
                bytes: Vec::new(),
                buffers: Vec::new(),
            };
            let mut nulls = 0;
            for (row, values) in rows[first..last].iter().enumerate() {
                let cell = &values[slot];
                if cell.is_null() {
                    nulls += 1;
                } else {
                    column.validity[row / 8] |= 1 << (row % 8);
                }
                match field["tag"].as_str().unwrap() {
                    "i" => column
                        .integers
                        .push(cell.as_str().map(|v| v.parse().unwrap()).unwrap_or(0)),
                    "d" => column
                        .decimals
                        .push(cell.as_str().map(|v| v.parse().unwrap()).unwrap_or(0)),
                    "g" => {
                        if let Some(text) = cell.as_str() {
                            column.bytes.extend(hex(text));
                        }
                        column.offsets.push(column.bytes.len() as i64);
                    }
                    _ => unreachable!(),
                }
            }
            column.buffers.push(if nulls == 0 {
                ptr::null()
            } else {
                column.validity.as_ptr().cast()
            });
            match field["tag"].as_str().unwrap() {
                "i" => column.buffers.push(column.integers.as_ptr().cast()),
                "d" => column.buffers.push(column.decimals.as_ptr().cast()),
                "g" => {
                    column.buffers.push(column.offsets.as_ptr().cast());
                    column.buffers.push(column.bytes.as_ptr().cast());
                }
                _ => unreachable!(),
            }
            children.push(ArrowArray {
                length: count as i64,
                null_count: nulls,
                n_buffers: column.buffers.len() as i64,
                buffers: column.buffers.as_mut_ptr(),
                release: Some(release_child),
                ..ArrowArray::default()
            });
            columns.push(column);
        }
        let mut batch = Box::new(Batch {
            _columns: columns,
            root_buffers: [ptr::null()],
            children,
            pointers: Vec::new(),
        });
        batch.pointers = batch.children.iter_mut().map(|c| c as *mut _).collect();
        let array = ArrowArray {
            length: count as i64,
            n_buffers: 1,
            n_children: fields.len() as i64,
            buffers: batch.root_buffers.as_mut_ptr(),
            children: batch.pointers.as_mut_ptr(),
            release: Some(release_batch),
            private_data: Box::into_raw(batch).cast(),
            ..ArrowArray::default()
        };
        batches.push(ArrowDeviceArray {
            array,
            ..ArrowDeviceArray::default()
        });
    }
    (schema_root, batches)
}
fn session(fusion: Fusion) -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap()
    .with_select_options(SelectOptions {
        fusion,
        ..SelectOptions::default()
    })
}
fn check_error(
    error: &LocalFileQueryError,
    status: &str,
    sqlstate: &str,
    message: &str,
    evaluated: bool,
) {
    let expected = ErrorCase::parse(&serde_json::json!({
        "postgresql":{"sqlstate":sqlstate,"message":message},
        "code":status,"sqlstate":sqlstate,"divergence":null,
    }));
    let failure = expected.check_condition("spatial error parity", error);
    assert_eq!(failure.layer(), RejectionLayer::Native, "{error}");
    let code = failure.native_status().unwrap();
    assert!(
        failure.sql_code().is_none()
            && failure.refusal_class().is_none()
            && failure.select_refusal().is_none()
            && !failure.exhausts_resources(),
        "{error}"
    );
    if evaluated {
        assert!(matches!(
            code,
            CUGEO_GEOMETRY_CUDF_MIXED_SRID | CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS
        ));
        assert_eq!(sqlstate, "XX000");
    } else {
        assert_eq!(code, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH);
        assert_eq!(sqlstate, "22023");
    }
}
fn root_srid(bytes: &[u8]) -> i64 {
    assert!(bytes.len() >= 5);
    let word = |at: usize| {
        let value: [u8; 4] = bytes[at..at + 4].try_into().unwrap();
        match bytes[0] {
            0 => u32::from_be_bytes(value),
            1 => u32::from_le_bytes(value),
            _ => panic!("WKB byte order"),
        }
    };
    if word(1) & 0x2000_0000 == 0 {
        0
    } else {
        word(5) as i32 as i64
    }
}
fn run(chunked: bool, conditions: bool, exported: bool) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/stage_oracle/parity/spatial_error_parity.json");
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(path).expect("normal generated parity manifest"))
            .unwrap();
    let cases: Vec<_> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let status = case["status"]
                .as_str()
                .unwrap()
                .strip_prefix("SCUDF_")
                .expect("captured cuDF status");
            (case, format!("CUGEO_GEOMETRY_CUDF_{status}"))
        })
        .filter(|(_, status)| (status != "CUGEO_GEOMETRY_CUDF_SUCCESS") == conditions)
        .collect();
    assert!(!cases.is_empty());
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = session(fusion);
        let mut catalog = LocalFileCatalog::new();
        for table in manifest["tables"].as_array().unwrap() {
            let name = table["name"].as_str().unwrap();
            let (schema, batches) = records(table, chunked, None);
            let registered = if chunked {
                let mut batches = batches.into_iter();
                session
                    .register_arrow_batches(schema, &[], false, || {
                        Ok::<_, std::convert::Infallible>(batches.next())
                    })
                    .unwrap()
            } else {
                // SAFETY: both records own their buffers and are moved exactly once.
                session
                    .register_arrow(
                        unsafe { ArrowProducerRecords::new(schema, batches) },
                        &[],
                        false,
                    )
                    .unwrap()
            };
            catalog
                .insert_registered(FileRelation::new(name).unwrap(), registered)
                .unwrap();
        }
        let mut roundtrip = LocalFileCatalog::new();
        if exported {
            for table in manifest["tables"].as_array().unwrap() {
                let name = table["name"].as_str().unwrap();
                let mut result = session
                    .execute(
                        &format!("SELECT * FROM {name}"),
                        &catalog,
                        ResultGeometryEncoding::Ewkb,
                    )
                    .unwrap();
                let host = Arc::new(result.export_host_table(None).unwrap());
                let stream = HostResultTable::arrow_stream(&host).unwrap();
                // SAFETY: the host owns a live stream; the reader takes it once.
                let mut reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
                let schema = reader.schema().unwrap();
                let registered = session
                    .register_arrow_batches(schema, &[], false, || reader.pull())
                    .unwrap();
                roundtrip
                    .insert_registered(FileRelation::new(name).unwrap(), registered)
                    .unwrap();
                let geometry: Vec<_> = table["columns"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|column| column["tag"] == "g")
                    .map(|column| ArrowGeometryColumn {
                        name: column["name"].as_str().unwrap().to_owned(),
                        encoding: ArrowGeometryEncoding::Ewkb,
                    })
                    .collect();
                let stream = HostResultTable::arrow_stream(&host).unwrap();
                // SAFETY: this fresh stream is owned by the same live host table.
                let mut reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
                let schema = reader.schema().unwrap();
                let declared = session
                    .register_arrow_batches(schema, &geometry, false, || reader.pull())
                    .unwrap();
                let mut declared_catalog = LocalFileCatalog::new();
                declared_catalog
                    .insert_registered(FileRelation::new(name).unwrap(), declared)
                    .unwrap();
                for column in &geometry {
                    let index = table["columns"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .position(|field| field["name"] == column.name)
                        .unwrap();
                    let expected = table["rows"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|row| !row[index].is_null())
                        .count() as i64;
                    let mut decoded = session
                        .execute(
                            &format!(
                                "SELECT COUNT(ST_GeomFromWKB({},0)) AS n FROM {name}",
                                column.name
                            ),
                            &declared_catalog,
                            ResultGeometryEncoding::Ewkb,
                        )
                        .unwrap();
                    let actual = decoded.export_host().unwrap();
                    assert_eq!(actual.row_count(), 1);
                    assert!(
                        matches!(actual.columns()[0].values(), HostColumnValues::Int64(values)
                        if values.as_ref() == [expected])
                    );
                    if table["labels"][&column.name]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|label| label.as_i64().is_some_and(|label| label != 0))
                    {
                        let error = session
                            .execute(
                                &format!("SELECT ST_GeomFromWKB({}) AS g FROM {name}", column.name),
                                &declared_catalog,
                                ResultGeometryEncoding::Ewkb,
                            )
                            .err()
                            .expect("undeclared per-value Binary decode is a capability gap");
                        assert_eq!(
                            error.refusal_class(),
                            Some(
                                cugeo_geometry_execution::failure::RefusalClass::MissingCapability
                            ),
                            "{error}"
                        );
                        assert_eq!(error.sqlstate(), Some("0A000"), "{error}");
                        eprintln!("declared exported Binary {name}.{}: {error}", column.name);
                    }
                }
            }
        }
        for source in [if exported { &roundtrip } else { &catalog }] {
            for table in manifest["tables"].as_array().unwrap() {
                let name = table["name"].as_str().unwrap();
                let columns = table["columns"].as_array().unwrap();
                let geometry: Vec<_> = columns
                    .iter()
                    .filter(|c| c["tag"] == "g")
                    .map(|c| c["name"].as_str().unwrap())
                    .collect();
                let sql = format!("SELECT id, {} FROM {name}", geometry.join(", "));
                let mut result = session
                    .execute(&sql, source, ResultGeometryEncoding::Ewkb)
                    .unwrap();
                let host = result.export_host().unwrap();
                let mut actual = Vec::new();
                for row in 0..host.row_count() as usize {
                    let mut cells = Vec::new();
                    for column in host.columns() {
                        if column.validity().is_some_and(|valid| valid[row] == 0) {
                            cells.push("\\N".to_owned());
                            continue;
                        }
                        cells.push(match column.values() {
                            HostColumnValues::Int64(ids) => ids[row].to_string(),
                            HostColumnValues::Binary(values) => root_srid(&values[row]).to_string(),
                            other => panic!("unexpected exported geometry column {other:?}"),
                        });
                    }
                    actual.push(cells.join("\t"));
                }
                let mut expected: Vec<_> = table["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        std::iter::once(row[0].as_str().unwrap_or("\\N").to_owned())
                            .chain(geometry.iter().map(|g| {
                                let label = &table["labels"][g][i];
                                if label.is_null() {
                                    "\\N".to_owned()
                                } else {
                                    label.to_string()
                                }
                            }))
                            .collect::<Vec<_>>()
                            .join("\t")
                    })
                    .collect();
                actual.sort();
                expected.sort();
                assert_eq!(
                    actual, expected,
                    "{name}: original per-value labels through SQL/export/registration"
                );
            }
            let mut checked = 0;
            for (case, status) in &cases {
                let label = format!(
                    "{} chunked={chunked} fusion={fusion:?} exported={exported}",
                    case["name"]
                );
                let outcome = session.execute(
                    case["sql"].as_str().unwrap(),
                    source,
                    ResultGeometryEncoding::Ewkb,
                );
                if conditions {
                    let error = outcome
                        .err()
                        .unwrap_or_else(|| panic!("{label}: query unexpectedly succeeded"));
                    check_error(
                        &error,
                        status,
                        case["sqlstate"].as_str().unwrap(),
                        case["message"].as_str().unwrap(),
                        true,
                    );
                } else {
                    assert!(case["sqlstate"].is_null());
                    let mut host = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                    let mut tsv = Vec::new();
                    write_tsv(&host.export_host().unwrap(), &mut tsv).unwrap();
                    let text = String::from_utf8(tsv).unwrap();
                    let mut actual: Vec<_> = text.lines().skip(1).map(str::to_owned).collect();
                    let mut expected: Vec<_> = case["rows"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|row| {
                            row.as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_str().unwrap_or("\\N"))
                                .collect::<Vec<_>>()
                                .join("\t")
                        })
                        .collect();
                    if !case["ordered"].as_bool().unwrap() {
                        actual.sort();
                        expected.sort();
                    }
                    assert_eq!(actual, expected, "{label}");
                }
                checked += 1;
                eprintln!("spatial-error-parity {label} condition={conditions}");
            }
            assert!(checked > 0, "no spatial parity comparisons");
        }
        if !conditions {
            continue;
        }
        let declaration = &manifest["declared_column"];
        let table =
            serde_json::json!({"columns":[{"name":"g","tag":"g"}],"rows":[[declaration["ewkb"]]]});
        let (schema, batches) = records(
            &table,
            false,
            Some(declaration["declared_srid"].as_i64().unwrap()),
        );
        // SAFETY: the records own their buffers and are moved exactly once.
        let error = session
            .register_arrow(
                unsafe { ArrowProducerRecords::new(schema, batches) },
                &[ArrowGeometryColumn {
                    name: "g".to_owned(),
                    encoding: ArrowGeometryEncoding::Ewkb,
                }],
                false,
            )
            .expect_err("a contradictory declared SRID must fail registration");
        check_error(
            &error,
            "CUGEO_GEOMETRY_CUDF_SRID_MISMATCH",
            declaration["postgresql"]["sqlstate"].as_str().unwrap(),
            declaration["postgresql"]["message"].as_str().unwrap(),
            false,
        );
    }
    eprintln!("spatial-error-parity-completed chunked={chunked} conditions={conditions} exported={exported}");
}
fn parent(test: &str, conditions: bool, exported: bool) {
    if let Ok(chunked) = std::env::var(CHILD) {
        run(chunked == "1", conditions, exported);
        return;
    }
    for chunked in [false, true] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", test, "--ignored", "--nocapture"])
            .env(CHILD, if chunked { "1" } else { "0" });
        if chunked {
            command.env("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "1");
        } else {
            command.env_remove("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "chunked={chunked}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .lines()
                .any(|line| line
                    == format!(
                        "spatial-error-parity-completed chunked={chunked} conditions={conditions} exported={exported}"
                    )),
            "no completed parity execution"
        );
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn spatial_error_conditions_match_postgresql() {
    parent(
        "spatial_error_parity_live::spatial_error_conditions_match_postgresql",
        true,
        false,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn spatial_guarded_rows_match_postgresql() {
    parent(
        "spatial_error_parity_live::spatial_guarded_rows_match_postgresql",
        false,
        false,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn spatial_exported_error_conditions_match_postgresql() {
    parent(
        "spatial_error_parity_live::spatial_exported_error_conditions_match_postgresql",
        true,
        true,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn spatial_exported_guarded_rows_match_postgresql() {
    parent(
        "spatial_error_parity_live::spatial_exported_guarded_rows_match_postgresql",
        false,
        true,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn spatial_nan_radius_labels_match_postgresql() {
    let directory =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/point-dwithin-srid");
    let captured = fs::read_to_string(directory.join("rows.jsonl")).unwrap();
    let cases: Vec<Value> = captured
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(!cases.is_empty());
    let point = |label: i64| {
        let mut point = String::from("0101000020");
        for byte in (label as i32).to_le_bytes() {
            write!(point, "{byte:02x}").unwrap();
        }
        point.push_str("000000000000f03f0000000000000040");
        point
    };
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        for chunked in [false, true] {
            for case in &cases {
                let join = case.get("left_srids").is_some();
                let labels = |side: &str| -> Vec<i64> {
                    if join {
                        case[format!("{side}_srids")]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_i64().unwrap())
                            .collect()
                    } else {
                        vec![case[format!("{side}_srid")].as_i64().unwrap()]
                    }
                };
                let left = labels("left");
                let right = labels("right");
                let mut session = session(fusion);
                let mut catalog = LocalFileCatalog::new();
                for (name, labels) in [("l", &left), ("r", &right)] {
                    if !join && name == "r" {
                        continue;
                    }
                    let mut columns = vec![
                        serde_json::json!({"name":"id","tag":"i"}),
                        serde_json::json!({"name":"p","tag":"g"}),
                    ];
                    if !join {
                        columns.push(serde_json::json!({"name":"q","tag":"g"}));
                    }
                    let rows: Vec<Value> = labels
                        .iter()
                        .enumerate()
                        .map(|(id, label)| {
                            let mut cells =
                                vec![serde_json::json!(id + 1), serde_json::json!(point(*label))];
                            if !join {
                                cells.push(serde_json::json!(point(right[0])));
                            }
                            Value::Array(cells)
                        })
                        .collect();
                    let table = serde_json::json!({"columns":columns,"rows":rows});
                    let (schema, batches) = records(&table, chunked, None);
                    // SAFETY: records transfers one live root owning all child buffers.
                    let registered = session
                        .register_arrow(
                            unsafe { ArrowProducerRecords::new(schema, batches) },
                            &[],
                            false,
                        )
                        .unwrap();
                    catalog
                        .insert_registered(FileRelation::new(name).unwrap(), registered)
                        .unwrap();
                }
                let radius = case.get("radius").and_then(Value::as_str).unwrap_or("NaN");
                let radius = if radius == "NaN" {
                    "'NaN'::float8"
                } else {
                    radius
                };
                let sql = if join {
                    format!("SELECT a.id,b.id FROM l a JOIN r b ON ST_DWithin(a.p,b.p,{radius})")
                } else {
                    format!("SELECT id FROM l WHERE ST_DWithin(p,q,{radius})")
                };
                let outcome = session.execute(&sql, &catalog, ResultGeometryEncoding::Ewkb);
                if let Some(sqlstate) = case["sqlstate"].as_str() {
                    check_error(
                        &outcome.err().unwrap(),
                        if radius == "-1" {
                            "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS"
                        } else {
                            "CUGEO_GEOMETRY_CUDF_MIXED_SRID"
                        },
                        sqlstate,
                        "",
                        true,
                    );
                } else {
                    if join {
                        assert_eq!(case["rows"], 0);
                    } else {
                        assert_eq!(case["result"], false);
                    }
                    let mut result = outcome.unwrap();
                    let mut tsv = Vec::new();
                    write_tsv(&result.export_host().unwrap(), &mut tsv).unwrap();
                    let text = String::from_utf8(tsv).unwrap();
                    assert_eq!(
                        text.split_once('\n').unwrap().1,
                        "",
                        "{} fusion={fusion:?} chunked={chunked}",
                        case["name"]
                    );
                }
            }
        }
    }
}

/// A radius column beside per-value labels. Rows 1 and 2 hold different
/// labels and fall outside `ORDER BY id DESC LIMIT 6`, so their mixed-SRID
/// errors are not demanded; the other rows keep their own radius and NULL
/// when the retry evaluates the compatible rows alone. Integer coordinates
/// and radii make ST_DWithin exact: |x| <= r, NULL for a NULL radius.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn dwithin_radius_column_keeps_row_radii_across_label_retry() {
    // (id, p label, q label, p x, radius); q is POINT (0 0).
    let rows: [(i64, i32, i32, i64, Option<i64>); 8] = [
        (1, 0, 4326, 1, Some(5)),
        (2, 3857, 0, 9, Some(9)),
        (3, 4326, 4326, 1, Some(0)),
        (4, 4326, 4326, 1, Some(2)),
        (5, 0, 0, 3, Some(1)),
        (6, 0, 0, 3, Some(4)),
        (7, 4326, 4326, 2, Some(3)),
        (8, 0, 0, 1, None),
    ];
    let point = |label: i32, x: i64| {
        let mut wkb = String::from("0101000020");
        for byte in label
            .to_le_bytes()
            .into_iter()
            .chain((x as f64).to_le_bytes())
            .chain(0f64.to_le_bytes())
        {
            write!(wkb, "{byte:02x}").unwrap();
        }
        wkb
    };
    let table = serde_json::json!({
        "columns": [
            {"name":"id","tag":"i"}, {"name":"p","tag":"g"}, {"name":"q","tag":"g"}, {"name":"r","tag":"i"},
        ],
        "rows": rows.iter().map(|&(id, pl, ql, x, r)| serde_json::json!(
            [id.to_string(), point(pl, x), point(ql, 0), r.map(|r| r.to_string())]
        )).collect::<Vec<_>>(),
    });
    let mut expected = String::new();
    for &(id, pl, ql, x, r) in rows.iter().rev().take(6) {
        assert_eq!(pl, ql);
        match r {
            Some(r) => writeln!(expected, "{id}\t{}", x.abs() <= r).unwrap(),
            None => writeln!(expected, "{id}\t\\N").unwrap(),
        }
    }
    let sql = "SELECT id, ST_DWithin(p, q, r::float8) FROM t ORDER BY id DESC LIMIT 6";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        for chunked in [false, true] {
            let mut session = session(fusion);
            let (schema, batches) = records(&table, chunked, None);
            // SAFETY: records transfers one live root owning all child buffers.
            let registered = session
                .register_arrow(
                    unsafe { ArrowProducerRecords::new(schema, batches) },
                    &[],
                    false,
                )
                .unwrap();
            let mut catalog = LocalFileCatalog::new();
            catalog
                .insert_registered(FileRelation::new("t").unwrap(), registered)
                .unwrap();
            let mut result = session
                .execute(sql, &catalog, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("{error} fusion={fusion:?} chunked={chunked}"));
            let mut tsv = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut tsv).unwrap();
            let text = String::from_utf8(tsv).unwrap();
            assert_eq!(
                text.split_once('\n').unwrap().1,
                expected,
                "fusion={fusion:?} chunked={chunked}"
            );
        }
    }
}
