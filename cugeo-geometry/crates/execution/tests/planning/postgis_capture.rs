// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stored COPY-binary capture; reference identity is checked independently by
//! tests/qualification/test_postgis_copy_capture_manifest.py. No server needed.
use crate::postgis_capture_fixture::{
    answer, answers, case, directory, family_cases, family_code, manifest, planned, resolve, scan,
    source,
};
use cugeo_geometry_execution::postgis::{
    BatchBounds, ColumnFacts, CopyBinaryDecoder, CopyError, GeometryLayout, GeometryTypmod,
    PgBatch, PgColumnValues, PgWireType, PlanError, PostgisScanPlan, PostgisSource, SridSource,
};
use std::{collections::BTreeMap, fs};

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap();
        out
    })
}

fn var_width(batch: &PgBatch, column: usize, row: usize) -> Option<&[u8]> {
    let column = &batch.columns()[column];
    if column.is_null(row) {
        return None;
    }
    let (offsets, data) = column.values().var_width().unwrap();
    Some(&data[offsets[row] as usize..offsets[row + 1] as usize])
}

fn int_value(batch: &PgBatch, column: usize, row: usize) -> i64 {
    match batch.columns()[column].values() {
        PgColumnValues::Int32(values) => i64::from(values[row]),
        PgColumnValues::Int64(values) => values[row],
        other => panic!("not an integer column: {other:?}"),
    }
}

/// The SQL oracle's per-row answers for `name`: id, little-endian EWKB hex and
/// `ST_SRID`, the last two NULL for a NULL geometry.
fn oracle_rows(name: &str) -> BTreeMap<i64, (Option<String>, Option<i64>)> {
    answer(name)["oracle"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row[0].as_i64().unwrap(),
                (row[1].as_str().map(str::to_string), row[2].as_i64()),
            )
        })
        .collect()
}

/// The SRID an EWKB value carries: the type word's SRID flag selects a
/// 4-byte SRID after it; otherwise the value is SRID 0.
fn ewkb_srid(ewkb: &[u8]) -> i64 {
    assert_eq!(ewkb[0], 1, "little-endian");
    let type_word = u32::from_le_bytes(ewkb[1..5].try_into().unwrap());
    if type_word & 0x2000_0000 == 0 {
        0
    } else {
        i64::from(i32::from_le_bytes(ewkb[5..9].try_into().unwrap()))
    }
}

fn assert_rows_match_postgis(name: &str, batches: &[PgBatch]) {
    let expected = oracle_rows(name);
    let mut seen = BTreeMap::new();
    for batch in batches {
        for row in 0..batch.rows() {
            let ewkb = var_width(batch, 1, row);
            if let (Some(ewkb), Some(srid)) = (ewkb, expected[&int_value(batch, 0, row)].1) {
                assert_eq!(ewkb_srid(ewkb), srid, "{name} row {row} SRID");
            }
            seen.insert(
                int_value(batch, 0, row),
                (ewkb.map(hex), expected[&int_value(batch, 0, row)].1),
            );
        }
    }
    assert_eq!(seen, expected, "{name}");
}

#[test]
fn postgis_capture_typmod_srid_matches_postgis() {
    let pairs = answers()["typmod_srid"].as_array().unwrap();
    assert!(!pairs.is_empty());
    for pair in pairs {
        let (typmod, srid) = (pair[0].as_i64().unwrap() as i32, pair[1].as_i64().unwrap());
        assert_eq!(
            GeometryTypmod::decode(typmod).map(|decoded| i64::from(decoded.srid)),
            Some(srid),
            "typmod {typmod:#x}"
        );
    }
    assert_eq!(GeometryTypmod::decode(-1), None);
}

#[test]
fn postgis_capture_six_families_by_four_dimensions_decode_to_postgis_ewkb() {
    for case in family_cases() {
        let name = case["name"].as_str().unwrap();
        let plan = planned(name);
        assert_eq!(
            plan.wire_types(),
            vec![PgWireType::Int4, PgWireType::Geometry]
        );
        let geometry = plan.columns()[1].geometry.unwrap();
        let typmod = geometry.typmod.unwrap();
        let postgis_srid = answer(name)["oracle"]["typmod_srid"].as_i64().unwrap();
        assert_eq!(
            (i64::from(geometry.srid), geometry.srid_source),
            (postgis_srid, SridSource::Typmod),
            "{name}"
        );
        let code = family_code(case["geometry_type"].as_str().unwrap());
        let dimension = case["dimension"].as_str().unwrap();
        assert_eq!(
            (typmod.family, typmod.z, typmod.m),
            (code, dimension.contains('Z'), dimension.contains('M')),
            "{name}"
        );
        assert_eq!(
            geometry.layout(),
            if code == 1 {
                GeometryLayout::Point
            } else {
                GeometryLayout::Region
            },
            "{name}"
        );

        // Three-row batches put a batch boundary between the NULL and EMPTY rows.
        let batches = scan(name, &plan, BatchBounds::new(3, 1 << 20).unwrap()).unwrap();
        let shape: Vec<_> = batches.iter().map(|b| (b.first_row(), b.rows())).collect();
        let total = oracle_rows(name).len();
        assert_eq!(
            shape,
            (0..total)
                .step_by(3)
                .map(|first| (first as u64, 3.min(total - first)))
                .collect::<Vec<_>>(),
            "{name}"
        );
        assert_rows_match_postgis(name, &batches);
    }
}

#[test]
fn postgis_capture_mixed_srids_keep_their_own_srid() {
    let bare = source("mixed-srid");
    // An unconstrained column never has its SRID inferred.
    match resolve("mixed-srid", &bare) {
        Err(PlanError::UndeclaredSrid { column }) => assert_eq!(column, "geom"),
        other => panic!("expected an undeclared SRID, found {other:?}"),
    }
    let plan = planned("mixed-srid");
    let geometry = plan.columns()[1].geometry.unwrap();
    assert_eq!(
        (geometry.srid, geometry.srid_source, geometry.layout()),
        (4326, SridSource::Declared, GeometryLayout::Any)
    );
    let batches = scan("mixed-srid", &plan, BatchBounds::default()).unwrap();
    assert_eq!(batches.len(), 1);
    // The SRID-0 row carries no SRID and the SRID-3857 row its own.
    assert_rows_match_postgis("mixed-srid", &batches);
    let srids: Vec<_> = oracle_rows("mixed-srid")
        .values()
        .map(|(_, srid)| *srid)
        .collect();
    assert_eq!(
        srids,
        vec![Some(4326), Some(4326), Some(3857), None, Some(0)]
    );
}

#[test]
fn postgis_capture_attribute_types_decode_exactly() {
    let plan = planned("attributes");
    assert_eq!(
        plan.wire_types(),
        vec![
            PgWireType::Bool,
            PgWireType::Int2,
            PgWireType::Int4,
            PgWireType::Int8,
            PgWireType::Float4,
            PgWireType::Float8,
            PgWireType::Numeric {
                precision: 12,
                scale: 3
            },
            PgWireType::Text,
            PgWireType::Text,
            PgWireType::Bytea,
            PgWireType::Date,
            PgWireType::Timestamp,
            PgWireType::Timestamptz
        ]
    );
    let batches = scan("attributes", &plan, BatchBounds::new(2, 1 << 20).unwrap()).unwrap();
    assert_eq!(batches.len(), 2);
    let first = &batches[0];
    let columns = first.columns();
    assert_eq!(columns[0].values(), &PgColumnValues::Bool(vec![1, 0]));
    assert_eq!(columns[1].values(), &PgColumnValues::Int16(vec![-3, 0]));
    assert_eq!(
        columns[3].values(),
        &PgColumnValues::Int64(vec![-9_000_000_000, 0])
    );
    assert_eq!(
        columns[6].values(),
        &PgColumnValues::Decimal128 {
            precision: 12,
            scale: 3,
            values: vec![12_345_678, 0]
        }
    );
    assert_eq!(var_width(first, 7, 0), Some("héllo".as_bytes()));
    assert_eq!(var_width(first, 9, 0), Some(&[0u8, 255][..]));
    assert_eq!(columns[10].values(), &PgColumnValues::Date32(vec![-1, 0]));
    assert_eq!(
        columns[11].values(),
        &PgColumnValues::TimestampMicros(vec![946_684_801_000_000, 0])
    );
    assert_eq!(
        columns[12].values(),
        &PgColumnValues::TimestampMicrosUtc(vec![946_684_799_999_999, 0])
    );
    assert!(columns
        .iter()
        .all(|column| column.null_count() == 1 && column.is_null(1)));
    let last = &batches[1];
    assert_eq!(last.first_row(), 2);
    assert_eq!(
        last.columns()[6].values(),
        &PgColumnValues::Decimal128 {
            precision: 12,
            scale: 3,
            values: vec![-1]
        }
    );
    assert_eq!(
        last.columns()[2].values(),
        &PgColumnValues::Int32(vec![i32::MIN])
    );
    assert_eq!(
        last.columns()[10].values(),
        &PgColumnValues::Date32(vec![19_782])
    );
    let PgColumnValues::Float32(nan) = last.columns()[4].values() else {
        panic!()
    };
    assert!(nan[0].is_nan());
    assert_eq!(
        last.columns()[5].values(),
        &PgColumnValues::Float64(vec![f64::INFINITY])
    );

    // A column projection reads only the named columns, in the given order.
    let projected = planned("attributes-projection");
    assert_eq!(
        projected.wire_types(),
        vec![PgWireType::Text, PgWireType::Int4]
    );
    let batches = scan("attributes-projection", &projected, BatchBounds::default()).unwrap();
    assert_eq!(batches[0].rows(), 3);
    assert_eq!(var_width(&batches[0], 0, 0), Some("héllo".as_bytes()));
    assert_eq!(int_value(&batches[0], 1, 2), i64::from(i32::MIN));
}

#[test]
fn postgis_capture_unsupported_sources_are_typed_plan_rejections() {
    let rejected = |name: &str| {
        let source = source(name);
        assert_eq!(source.describe_sql(), case(name)["select"], "{name}");
        resolve(name, &source).expect_err(name)
    };
    assert!(matches!(rejected("geography"), PlanError::Geography { .. }));
    assert!(matches!(
        rejected("unconstrained-numeric"),
        PlanError::UnconstrainedNumeric { .. }
    ));
    assert!(matches!(
        rejected("undeclared-computed"),
        PlanError::UndeclaredSrid { .. }
    ));
    assert!(matches!(
        rejected("jsonb"),
        PlanError::UnsupportedType { .. }
    ));
    // Two output columns of one name cannot be told apart by a projection.
    let int4 = ColumnFacts {
        name: "a".into(),
        type_oid: 23,
        type_name: "int4".into(),
        type_schema: "pg_catalog".into(),
        typmod: -1,
    };
    let duplicate = PostgisSource::query("SELECT 1 AS a, 2 AS a").unwrap();
    assert!(matches!(
        PostgisScanPlan::resolve(&duplicate, &[int4.clone(), int4], Some("public")),
        Err(PlanError::DuplicateColumn(column)) if column == "a"
    ));
}

#[test]
fn postgis_capture_computed_geometry_with_declared_srid_is_a_query_source() {
    let plan = planned("computed-srid");
    let batches = scan("computed-srid", &plan, BatchBounds::default()).unwrap();
    assert_eq!(
        var_width(&batches[0], 0, 0).map(hex).as_deref(),
        answer("computed-srid")["oracle"]["ewkb"].as_str()
    );
}

#[test]
fn postgis_capture_streams_in_bounded_batches() {
    let plan = planned("points");
    let bounded = scan("points", &plan, BatchBounds::new(700, 1 << 20).unwrap()).unwrap();
    let whole = scan("points", &plan, BatchBounds::default()).unwrap();
    assert!(bounded.len() > 1 && whole.len() == 1);
    let mut next = 0;
    for batch in &bounded {
        assert_eq!(batch.first_row(), next);
        assert!(batch.rows() <= 700);
        next += batch.rows() as u64;
    }
    let rows = |batches: &[PgBatch]| -> Vec<Option<Vec<u8>>> {
        batches
            .iter()
            .flat_map(|batch| {
                (0..batch.rows()).map(move |row| var_width(batch, 0, row).map(<[u8]>::to_vec))
            })
            .collect()
    };
    assert_eq!(rows(&bounded), rows(&whole));
    assert_eq!(next as usize, whole[0].rows());
    // NULL and EMPTY points are rows of the column, not gaps.
    assert!(rows(&whole).iter().any(Option::is_none));

    // A tuple larger than the byte bound fails the scan, by kind.
    let error = scan("points", &plan, BatchBounds::new(1000, 16).unwrap())
        .expect_err("a tuple over the byte bound");
    assert!(matches!(
        error,
        CopyError::TupleExceedsBatchBytes { row: 0, .. }
    ));
}

#[test]
fn postgis_capture_streams_refuse_a_corrupt_stream() {
    let plan = planned("attributes");
    let name = "attributes";
    let bytes = fs::read(directory().join(case(name)["copy"].as_str().unwrap())).unwrap();
    let decode = |bytes: &[u8]| {
        let mut decoder = CopyBinaryDecoder::new(plan.wire_types(), BatchBounds::default());
        decoder.push(bytes).and_then(|()| decoder.finish())
    };
    assert!(decode(&bytes).is_ok());
    assert!(matches!(
        decode(&bytes[..bytes.len() - 2]),
        Err(CopyError::Truncated)
    ));
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(matches!(decode(&trailing), Err(CopyError::TrailingData)));
    // Data in a later chunk than the trailer is refused as well.
    let mut decoder = CopyBinaryDecoder::new(plan.wire_types(), BatchBounds::default());
    decoder.push(&bytes).unwrap();
    assert!(matches!(decoder.push(&[0]), Err(CopyError::TrailingData)));
    let mut signature = bytes;
    signature[0] ^= 0xff;
    assert!(matches!(decode(&signature), Err(CopyError::BadSignature)));
}

/// The sha256 of `bytes`, lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex(&Sha256::digest(bytes))
}

fn recorded(manifest: &serde_json::Value, key: &str) -> BTreeMap<String, String> {
    manifest[key]
        .as_object()
        .unwrap_or_else(|| panic!("the manifest records no {key}"))
        .iter()
        .map(|(name, digest)| (name.clone(), digest.as_str().unwrap().to_string()))
        .collect()
}

/// Every stored file's sha256 against the manifest's record, and every file recorded.
fn check_stored_files(manifest: &serde_json::Value) -> Result<(), String> {
    let files = recorded(manifest, "sha256");
    let mut on_disk: Vec<String> = fs::read_dir(directory())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != "manifest.json")
        .collect();
    on_disk.sort();
    if on_disk != files.keys().cloned().collect::<Vec<_>>() {
        return Err(format!(
            "stored files {on_disk:?} differ from the recorded {:?}",
            files.keys().collect::<Vec<_>>()
        ));
    }
    for (name, digest) in &files {
        let actual = sha256_hex(&fs::read(directory().join(name)).unwrap());
        if &actual != digest {
            return Err(format!("{name} differs from its recorded sha256"));
        }
    }
    Ok(())
}

fn check_family_cases() -> Result<(), String> {
    let mut expected = Vec::new();
    for family in [
        "Point",
        "LineString",
        "Polygon",
        "MultiPoint",
        "MultiLineString",
        "MultiPolygon",
    ] {
        for dimension in ["", "Z", "M", "ZM"] {
            expected.push((family, dimension));
        }
    }
    let mut found: Vec<(&str, &str)> = family_cases()
        .iter()
        .map(|case| {
            (
                case["geometry_type"].as_str().unwrap(),
                case["dimension"].as_str().unwrap(),
            )
        })
        .collect();
    found.sort();
    expected.sort();
    if found != expected {
        return Err(format!("family cases {found:?} are not {expected:?}"));
    }
    for case in family_cases() {
        let (family, dimension) = (
            case["geometry_type"].as_str().unwrap(),
            case["dimension"].as_str().unwrap(),
        );
        let name = format!("{family}{dimension}").to_lowercase();
        if case["name"] != name.as_str() || case["copy"] != format!("{name}.copy").as_str() {
            return Err(format!("case {} is not {name}", case["name"]));
        }
        if answer(&name)["oracle"]["rows"]
            .as_array()
            .is_none_or(Vec::is_empty)
        {
            return Err(format!("{name} has no PostGIS rows"));
        }
    }
    Ok(())
}

/// The capture gaps are recorded.
fn check_gaps(manifest: &serde_json::Value) -> Result<(), String> {
    let gaps = manifest["gaps"].as_array().map_or(0, Vec::len);
    if gaps == 0 {
        return Err("the manifest lists no capture gap".into());
    }
    Ok(())
}

#[test]
fn postgis_capture_is_intact_and_complete() {
    let manifest = manifest();
    check_stored_files(manifest).unwrap();
    check_family_cases().unwrap();
    check_gaps(manifest).unwrap();
}
