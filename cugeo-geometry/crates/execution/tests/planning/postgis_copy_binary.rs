// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binary COPY decoder and PostgreSQL geometry source planning, without a server.
use cugeo_geometry_execution::postgis::{
    quote_identifier, BatchBounds, ColumnFacts, CopyBinaryDecoder, CopyError, GeometryLayout,
    GeometryTypmod, PgBatch, PgColumnValues, PgWireType, PlanError, PostgisCatalog,
    PostgisRelation, PostgisScanPlan, PostgisSource, SridSource,
};

const SIGNATURE: &[u8] = b"PGCOPY\n\xff\r\n\0";

fn header(flags: u32, extension: &[u8]) -> Vec<u8> {
    let mut out = SIGNATURE.to_vec();
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(&(extension.len() as i32).to_be_bytes());
    out.extend_from_slice(extension);
    out
}

fn tuple(fields: &[Option<Vec<u8>>]) -> Vec<u8> {
    let mut out = (fields.len() as i16).to_be_bytes().to_vec();
    for field in fields {
        match field {
            None => out.extend_from_slice(&(-1i32).to_be_bytes()),
            Some(bytes) => {
                out.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                out.extend_from_slice(bytes);
            }
        }
    }
    out
}

const TRAILER: [u8; 2] = [0xff, 0xff];

fn stream(tuples: &[Vec<u8>]) -> Vec<u8> {
    let mut out = header(0, &[]);
    for t in tuples {
        out.extend_from_slice(t);
    }
    out.extend_from_slice(&TRAILER);
    out
}

/// `numeric_send`: ndigits, weight, sign, dscale, base-10000 digits.
fn numeric(weight: i16, negative: bool, dscale: u16, digits: &[u16]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(digits.len() as u16).to_be_bytes());
    out.extend_from_slice(&weight.to_be_bytes());
    out.extend_from_slice(&(if negative { 0x4000u16 } else { 0 }).to_be_bytes());
    out.extend_from_slice(&dscale.to_be_bytes());
    for digit in digits {
        out.extend_from_slice(&digit.to_be_bytes());
    }
    out
}

fn special_numeric(sign: u16) -> Vec<u8> {
    let mut out = vec![0, 0, 0, 0];
    out.extend_from_slice(&sign.to_be_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

fn decode_all(
    types: Vec<PgWireType>,
    bounds: BatchBounds,
    bytes: &[u8],
    chunk: usize,
) -> Vec<PgBatch> {
    let mut decoder = CopyBinaryDecoder::new(types, bounds);
    let mut batches = Vec::new();
    for piece in bytes.chunks(chunk.max(1)) {
        decoder.push(piece).unwrap();
        while let Some(batch) = decoder.pop_batch() {
            batches.push(batch);
        }
    }
    while let Some(batch) = decoder.finish().unwrap() {
        batches.push(batch);
    }
    batches
}

fn decode_error(types: Vec<PgWireType>, bytes: &[u8]) -> CopyError {
    let mut decoder = CopyBinaryDecoder::new(types, BatchBounds::default());
    match decoder.push(bytes) {
        Err(error) => error,
        Ok(()) => loop {
            match decoder.finish() {
                Err(error) => break error,
                Ok(Some(_)) => continue,
                Ok(None) => panic!("stream decoded without error"),
            }
        },
    }
}

fn every_type() -> Vec<PgWireType> {
    vec![
        PgWireType::Bool,
        PgWireType::Int2,
        PgWireType::Int4,
        PgWireType::Int8,
        PgWireType::Float4,
        PgWireType::Float8,
        PgWireType::Numeric {
            precision: 10,
            scale: 3,
        },
        PgWireType::Text,
        PgWireType::Bytea,
        PgWireType::Date,
        PgWireType::Timestamp,
        PgWireType::Timestamptz,
        PgWireType::Geometry,
    ]
}

fn every_type_rows() -> Vec<Vec<u8>> {
    let ewkb = hex("0101000020e6100000000000000000f03f0000000000000040");
    vec![
        tuple(&[
            Some(vec![1]),
            Some((-7i16).to_be_bytes().to_vec()),
            Some(123_456i32.to_be_bytes().to_vec()),
            Some((-9_000_000_000i64).to_be_bytes().to_vec()),
            Some(1.5f32.to_be_bytes().to_vec()),
            Some((-2.25f64).to_be_bytes().to_vec()),
            Some(numeric(1, false, 3, &[1, 2345, 6780])),
            Some("héllo".as_bytes().to_vec()),
            Some(vec![0, 1, 2, 255]),
            // 2000-01-02 is day 1 of PostgreSQL's epoch.
            Some(1i32.to_be_bytes().to_vec()),
            Some(1_000_000i64.to_be_bytes().to_vec()),
            Some((-1i64).to_be_bytes().to_vec()),
            Some(ewkb.clone()),
        ]),
        tuple(&vec![None; 13]),
        tuple(&[
            Some(vec![0]),
            Some(i16::MIN.to_be_bytes().to_vec()),
            Some(i32::MAX.to_be_bytes().to_vec()),
            Some(i64::MAX.to_be_bytes().to_vec()),
            Some(f32::NEG_INFINITY.to_be_bytes().to_vec()),
            Some(f64::NAN.to_be_bytes().to_vec()),
            Some(numeric(-1, true, 1, &[5000])),
            Some(Vec::new()),
            Some(Vec::new()),
            Some((-10_957i32).to_be_bytes().to_vec()),
            Some(0i64.to_be_bytes().to_vec()),
            Some(0i64.to_be_bytes().to_vec()),
            Some(ewkb),
        ]),
    ]
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn decodes_every_supported_type_and_null() {
    let bytes = stream(&every_type_rows());
    let batches = decode_all(every_type(), BatchBounds::default(), &bytes, bytes.len());
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!((batch.first_row(), batch.rows()), (0, 3));
    assert_eq!(batch.wire_bytes(), bytes.len() - 19 - 2);
    let columns = batch.columns();
    for column in columns {
        assert_eq!(column.null_count(), 1);
        assert_eq!(column.validity(), Some(&[0b101u8][..]));
        assert!(!column.is_null(0) && column.is_null(1) && !column.is_null(2));
    }
    assert_eq!(columns[0].values(), &PgColumnValues::Bool(vec![1, 0, 0]));
    assert_eq!(
        columns[1].values(),
        &PgColumnValues::Int16(vec![-7, 0, i16::MIN])
    );
    assert_eq!(
        columns[2].values(),
        &PgColumnValues::Int32(vec![123_456, 0, i32::MAX])
    );
    assert_eq!(
        columns[3].values(),
        &PgColumnValues::Int64(vec![-9_000_000_000, 0, i64::MAX])
    );
    assert_eq!(
        columns[4].values(),
        &PgColumnValues::Float32(vec![1.5, 0.0, f32::NEG_INFINITY])
    );
    let PgColumnValues::Float64(doubles) = columns[5].values() else {
        panic!("float8 column");
    };
    assert_eq!(&doubles[..2], &[-2.25, 0.0]);
    assert!(doubles[2].is_nan());
    assert_eq!(
        columns[6].values(),
        &PgColumnValues::Decimal128 {
            precision: 10,
            scale: 3,
            values: vec![12_345_678, 0, -500],
        }
    );
    assert_eq!(
        columns[7].values(),
        &PgColumnValues::Utf8 {
            offsets: vec![0, 6, 6, 6],
            data: "héllo".as_bytes().to_vec(),
        }
    );
    assert_eq!(
        columns[8].values(),
        &PgColumnValues::Binary {
            offsets: vec![0, 4, 4, 4],
            data: vec![0, 1, 2, 255],
        }
    );
    // Dates and timestamps move to the Unix epoch.
    assert_eq!(
        columns[9].values(),
        &PgColumnValues::Date32(vec![10_958, 0, 0])
    );
    assert_eq!(
        columns[10].values(),
        &PgColumnValues::TimestampMicros(vec![946_684_801_000_000, 0, 946_684_800_000_000])
    );
    assert_eq!(
        columns[11].values(),
        &PgColumnValues::TimestampMicrosUtc(vec![946_684_799_999_999, 0, 946_684_800_000_000])
    );
    let (offsets, data) = columns[12].values().var_width().unwrap();
    assert_eq!(offsets, &[0, 25, 25, 50]);
    assert_eq!(&data[..25], &data[25..]);
}

#[test]
fn every_chunking_and_batch_split_yields_the_same_rows() {
    let rows: Vec<Vec<u8>> = (0..7i32)
        .map(|i| {
            tuple(&[
                Some(i.to_be_bytes().to_vec()),
                (i % 3 != 1).then(|| vec![b'x'; i as usize]),
            ])
        })
        .collect();
    let bytes = stream(&rows);
    let types = vec![PgWireType::Int4, PgWireType::Text];
    let whole = decode_all(types.clone(), BatchBounds::default(), &bytes, bytes.len());
    for chunk in [1, 2, 3, 5, 7, 19, 64] {
        assert_eq!(
            decode_all(types.clone(), BatchBounds::default(), &bytes, chunk),
            whole,
            "chunk {chunk}"
        );
    }
    // Row bound: 3 + 3 + 1, each batch self-contained with its own offsets.
    let by_rows = decode_all(
        types.clone(),
        BatchBounds::new(3, 1 << 20).unwrap(),
        &bytes,
        1,
    );
    assert_eq!(
        by_rows
            .iter()
            .map(|b| (b.first_row(), b.rows()))
            .collect::<Vec<_>>(),
        vec![(0, 3), (3, 3), (6, 1)]
    );
    assert_eq!(
        by_rows[1].columns()[0].values(),
        &PgColumnValues::Int32(vec![3, 4, 5])
    );
    assert_eq!(
        by_rows[1].columns()[1].values(),
        &PgColumnValues::Utf8 {
            offsets: vec![0, 3, 3, 8],
            data: b"xxxxxxxx".to_vec(),
        }
    );
    assert_eq!(by_rows[1].columns()[1].validity(), Some(&[0b101u8][..]));
    assert_eq!(by_rows[0].columns()[1].validity(), Some(&[0b101u8][..]));
    assert_eq!(by_rows[2].columns()[1].validity(), None);
    // Byte bound: tuple i is 14 + i bytes, or 14 with a NULL text; a batch
    // closes before the tuple that would pass 40 bytes (14+14 | 16+17 |
    // 14+19 | 20).
    let by_bytes = decode_all(types.clone(), BatchBounds::new(100, 40).unwrap(), &bytes, 4);
    for batch in &by_bytes {
        assert!(batch.wire_bytes() <= 40 && batch.rows() > 0);
    }
    assert_eq!(by_bytes.iter().map(PgBatch::rows).sum::<usize>(), 7);
    assert_eq!(
        by_bytes.iter().map(PgBatch::rows).collect::<Vec<_>>(),
        vec![2, 2, 2, 1]
    );
}

#[test]
fn empty_result_and_header_extension() {
    let mut bytes = header(0x8000 | 1, b"ext!");
    bytes.extend_from_slice(&TRAILER);
    let mut decoder = CopyBinaryDecoder::new(vec![PgWireType::Int4], BatchBounds::default());
    decoder.push(&bytes).unwrap();
    assert!(decoder.is_done());
    assert_eq!(decoder.finish().unwrap(), None);
}

#[test]
fn non_critical_header_flags_are_ignored() {
    for flags in [1, 0x8000, 0xffff] {
        let mut bytes = header(flags, &[]);
        bytes.extend_from_slice(&TRAILER);
        let mut decoder = CopyBinaryDecoder::new(vec![PgWireType::Int4], BatchBounds::default());
        decoder.push(&bytes).unwrap();
        assert!(decoder.is_done());
        assert_eq!(decoder.finish().unwrap(), None);
    }
}

#[test]
fn bad_headers_are_typed_errors() {
    let int4 = || vec![PgWireType::Int4];
    assert_eq!(decode_error(int4(), b"PGCOPX"), CopyError::BadSignature);
    assert_eq!(decode_error(int4(), b"COPY"), CopyError::BadSignature);
    assert_eq!(
        decode_error(int4(), &header(1 << 16, &[])),
        CopyError::UnsupportedHeaderFlags(1 << 16)
    );
    for flags in [1 << 17, 1 << 31, 0xffff_0000] {
        assert_eq!(
            decode_error(int4(), &header(flags, &[])),
            CopyError::UnsupportedHeaderFlags(flags)
        );
    }
    let mut negative = SIGNATURE.to_vec();
    negative.extend_from_slice(&0u32.to_be_bytes());
    negative.extend_from_slice(&(-1i32).to_be_bytes());
    assert_eq!(
        decode_error(int4(), &negative),
        CopyError::InvalidHeaderExtension(-1)
    );
    // The extension length is capped rather than buffered.
    let mut huge = SIGNATURE.to_vec();
    huge.extend_from_slice(&0u32.to_be_bytes());
    huge.extend_from_slice(&i32::MAX.to_be_bytes());
    assert_eq!(
        decode_error(int4(), &huge),
        CopyError::InvalidHeaderExtension(i32::MAX)
    );
    let mut capped = header(0, &vec![0; 1 << 16]);
    capped.extend_from_slice(&TRAILER);
    let mut decoder = CopyBinaryDecoder::new(int4(), BatchBounds::default());
    decoder.push(&capped).unwrap();
    assert!(decoder.is_done());
    assert_eq!(
        decode_error(int4(), &header(0, &vec![0; (1 << 16) + 1])),
        CopyError::InvalidHeaderExtension((1 << 16) + 1)
    );
}

#[test]
fn truncated_streams_are_typed_errors() {
    let bytes = stream(&[tuple(&[Some(5i32.to_be_bytes().to_vec())])]);
    for cut in [0, 5, 11, 18, 19, 20, 24, 27, bytes.len() - 1] {
        assert_eq!(
            decode_error(vec![PgWireType::Int4], &bytes[..cut]),
            CopyError::Truncated,
            "cut at {cut}"
        );
    }
}

#[test]
fn malformed_tuples_are_typed_errors() {
    let int4 = || vec![PgWireType::Int4];
    let wrong_count = stream(&[tuple(&[None, None])]);
    assert_eq!(
        decode_error(int4(), &wrong_count),
        CopyError::FieldCount {
            row: 0,
            expected: 1,
            found: 2
        }
    );
    let mut bad_length = header(0, &[]);
    bad_length.extend_from_slice(&1i16.to_be_bytes());
    bad_length.extend_from_slice(&(-2i32).to_be_bytes());
    assert_eq!(
        decode_error(int4(), &bad_length),
        CopyError::InvalidFieldLength {
            row: 0,
            column: 0,
            length: -2
        }
    );
    let wide = stream(&[tuple(&[Some(vec![0; 8])])]);
    assert_eq!(
        decode_error(int4(), &wide),
        CopyError::FieldWidth {
            row: 0,
            column: 0,
            ty: PgWireType::Int4,
            length: 8
        }
    );
    let mut trailing = stream(&[]);
    trailing.push(0);
    assert_eq!(decode_error(int4(), &trailing), CopyError::TrailingData);

    let invalid_one = |ty: PgWireType, value: Vec<u8>| {
        let bytes = stream(&[tuple(&[Some(value)])]);
        match decode_error(vec![ty], &bytes) {
            CopyError::InvalidValue { reason, .. } => reason,
            other => panic!("expected an invalid value, found {other:?}"),
        }
    };
    assert_eq!(
        invalid_one(PgWireType::Bool, vec![2]),
        "boolean byte is neither 0 nor 1"
    );
    assert_eq!(
        invalid_one(PgWireType::Text, vec![0xff, 0xfe]),
        "text is not valid UTF-8"
    );
    assert_eq!(
        invalid_one(PgWireType::Date, i32::MAX.to_be_bytes().to_vec()),
        "infinite date"
    );
    assert_eq!(
        invalid_one(PgWireType::Timestamptz, i64::MIN.to_be_bytes().to_vec()),
        "infinite timestamp"
    );
    let n = |value| {
        invalid_one(
            PgWireType::Numeric {
                precision: 5,
                scale: 2,
            },
            value,
        )
    };
    assert_eq!(
        n(special_numeric(0xC000)),
        "numeric NaN has no decimal representation"
    );
    assert_eq!(
        n(special_numeric(0xD000)),
        "numeric infinity has no decimal representation"
    );
    // 1000.00 needs precision 6.
    assert_eq!(
        n(numeric(0, false, 0, &[1000])),
        "numeric exceeds the declared precision"
    );
    // 0.001 needs scale 3.
    assert_eq!(
        n(numeric(-1, false, 3, &[10])),
        "numeric has more fractional digits than the declared scale"
    );
    assert_eq!(n(vec![0, 1, 0, 0]), "numeric header is truncated");
    assert_eq!(
        n(numeric(0, false, 0, &[10_000])),
        "numeric digit is not base 10000"
    );
}

#[test]
fn numeric_values_are_exact_at_the_declared_scale() {
    let decode = |precision: u8, scale: u8, value: Vec<u8>| {
        let bytes = stream(&[tuple(&[Some(value)])]);
        let batches = decode_all(
            vec![PgWireType::Numeric { precision, scale }],
            BatchBounds::default(),
            &bytes,
            bytes.len(),
        );
        match batches[0].columns()[0].values() {
            PgColumnValues::Decimal128 { values, .. } => values[0],
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(decode(5, 2, numeric(0, false, 0, &[])), 0);
    assert_eq!(decode(9, 0, numeric(2, false, 0, &[1])), 100_000_000);
    assert_eq!(decode(4, 3, numeric(-1, false, 3, &[10])), 1);
    assert_eq!(decode(6, 4, numeric(-1, true, 4, &[1234])), -1234);
    // 1.2300 with trailing zero groups beyond the scale.
    assert_eq!(decode(5, 2, numeric(0, false, 4, &[1, 2300, 0])), 123);
    assert_eq!(
        decode(
            38,
            0,
            numeric(
                9,
                false,
                0,
                &[99, 9999, 9999, 9999, 9999, 9999, 9999, 9999, 9999, 9999]
            )
        ),
        99_999_999_999_999_999_999_999_999_999_999_999_999
    );
    // One more digit is 39 digits, beyond numeric(38).
    let bytes = stream(&[tuple(&[Some(numeric(
        9,
        false,
        0,
        &[999, 9999, 9999, 9999, 9999, 9999, 9999, 9999, 9999, 9999],
    ))])]);
    let mut decoder = CopyBinaryDecoder::new(
        vec![PgWireType::Numeric {
            precision: 38,
            scale: 0,
        }],
        BatchBounds::default(),
    );
    assert!(matches!(
        decoder.push(&bytes),
        Err(CopyError::InvalidValue {
            reason: "numeric exceeds the declared precision",
            ..
        })
    ));
}

#[test]
fn oversized_tuple_and_bounds_are_rejected() {
    assert!(matches!(
        BatchBounds::new(0, 10),
        Err(CopyError::InvalidBounds { .. })
    ));
    assert!(matches!(
        BatchBounds::new(10, 1usize << 31),
        Err(CopyError::InvalidBounds { .. })
    ));
    let bytes = stream(&[tuple(&[Some(vec![b'a'; 64])])]);
    let mut decoder =
        CopyBinaryDecoder::new(vec![PgWireType::Text], BatchBounds::new(10, 32).unwrap());
    assert_eq!(
        decoder.push(&bytes),
        Err(CopyError::TupleExceedsBatchBytes {
            row: 0,
            bytes: 70,
            max_bytes: 32
        })
    );
    assert_eq!(decoder.push(&[]), Err(CopyError::Closed));
    assert_eq!(decoder.finish(), Err(CopyError::Closed));

    // Field counts, length words, NULLs and empty values all count: under a
    // 4-byte bound, no tuple with a field fits.
    let tiny = || BatchBounds::new(10, 4).unwrap();
    for (label, field) in [("null", None), ("empty", Some(Vec::new()))] {
        let mut decoder = CopyBinaryDecoder::new(vec![PgWireType::Text], tiny());
        assert_eq!(
            decoder.push(&stream(&[tuple(&[field])])),
            Err(CopyError::TupleExceedsBatchBytes {
                row: 0,
                bytes: 6,
                max_bytes: 4
            }),
            "{label}"
        );
    }
    let mut decoder = CopyBinaryDecoder::new(
        vec![PgWireType::Int4, PgWireType::Int4],
        BatchBounds::new(10, 8).unwrap(),
    );
    assert_eq!(
        decoder.push(&stream(&[tuple(&[None, None])])),
        Err(CopyError::TupleExceedsBatchBytes {
            row: 0,
            bytes: 10,
            max_bytes: 8
        })
    );
    // At exactly the bound a tuple fits, one per batch.
    let mut decoder =
        CopyBinaryDecoder::new(vec![PgWireType::Text], BatchBounds::new(10, 6).unwrap());
    decoder
        .push(&stream(&[tuple(&[None]), tuple(&[Some(Vec::new())])]))
        .unwrap();
    let mut rows = Vec::new();
    while let Some(batch) = decoder.pop_batch() {
        assert!(batch.wire_bytes() <= 6);
        rows.push(batch.rows());
    }
    rows.extend(decoder.finish().unwrap().map(|batch| batch.rows()));
    assert_eq!(rows, [1, 1]);
}

fn fact(name: &str, oid: u32, type_name: &str, schema: &str, typmod: i32) -> ColumnFacts {
    ColumnFacts {
        name: name.into(),
        type_oid: oid,
        type_name: type_name.into(),
        type_schema: schema.into(),
        typmod,
    }
}

/// `geometry(<family>[Z][M], srid)` as the SQL oracle packs it.
fn geometry_typmod(family: i32, z: bool, m: bool, srid: i32) -> i32 {
    ((srid & 0x1F_FFFF) << 8) | (family << 2) | (i32::from(z) << 1) | i32::from(m)
}

#[test]
fn identifiers_are_always_quoted_exactly() {
    assert_eq!(quote_identifier("Zones").unwrap(), "\"Zones\"");
    assert_eq!(quote_identifier("a\"b").unwrap(), "\"a\"\"b\"");
    assert_eq!(
        quote_identifier("x; DROP TABLE t; --").unwrap(),
        "\"x; DROP TABLE t; --\""
    );
    assert!(quote_identifier("").is_err());
    assert!(quote_identifier("a\0b").is_err());
    assert!(quote_identifier(&"x".repeat(64)).is_err());
    let relation = PostgisRelation::new("My Schema", "t\"1").unwrap();
    assert_eq!(relation.to_string(), "\"My Schema\".\"t\"\"1\"");
    let source = PostgisSource::table_columns(relation, ["Geom", "id"]).unwrap();
    assert_eq!(
        source.describe_sql(),
        "SELECT \"Geom\", \"id\" FROM \"My Schema\".\"t\"\"1\""
    );
    assert!(matches!(
        PostgisSource::table_columns(PostgisRelation::new("s", "t").unwrap(), ["a", "a"]),
        Err(PlanError::DuplicateColumn(_))
    ));
    assert_eq!(
        PostgisSource::query("SELECT 1 ;; \n")
            .unwrap()
            .describe_sql(),
        "SELECT 1"
    );
    assert!(PostgisSource::query(" ;").is_err());
}

#[test]
fn geometry_typmods_decode_like_postgis() {
    let typmod = GeometryTypmod::decode(geometry_typmod(3, true, true, 4326)).unwrap();
    assert_eq!(
        (typmod.srid, typmod.family, typmod.z, typmod.m),
        (4326, 3, true, true)
    );
    assert_eq!(GeometryTypmod::decode(-1), None);
    let negative = GeometryTypmod::decode(geometry_typmod(1, false, false, -1)).unwrap();
    assert_eq!(negative.srid, -1);
}

#[test]
fn planning_types_columns_and_enforces_the_srid_policy() {
    let postgis = Some("public");
    let table = PostgisSource::table(PostgisRelation::new("s", "t").unwrap());
    let facts = vec![
        fact("id", 20, "int8", "pg_catalog", -1),
        fact("price", 1700, "numeric", "pg_catalog", ((12 << 16) | 2) + 4),
        fact("name", 1043, "varchar", "pg_catalog", 36),
        fact(
            "geom",
            90_001,
            "geometry",
            "public",
            geometry_typmod(1, false, false, 4326),
        ),
    ];
    let plan = PostgisScanPlan::resolve(&table, &facts, postgis).unwrap();
    assert_eq!(
        PostgisScanPlan::resolve(&PostgisSource::query("SELECT").unwrap(), &[], postgis)
            .unwrap_err(),
        PlanError::InvalidQuery("a source must produce at least one column")
    );
    assert_eq!(
        plan.wire_types(),
        vec![
            PgWireType::Int8,
            PgWireType::Numeric {
                precision: 12,
                scale: 2
            },
            PgWireType::Text,
            PgWireType::Geometry
        ]
    );
    let geometry = plan.columns()[3].geometry.unwrap();
    assert_eq!(
        (geometry.srid, geometry.srid_source, geometry.layout()),
        (4326, SridSource::Typmod, GeometryLayout::Point)
    );
    assert_eq!(
        plan.copy_sql(),
        "COPY (\nSELECT \"id\", \"price\", \"name\", \"geom\" FROM \"s\".\"t\"\n) TO STDOUT (FORMAT binary)"
    );

    let resolve = |source: &PostgisSource, facts: &[ColumnFacts]| {
        PostgisScanPlan::resolve(source, facts, postgis)
    };
    let unconstrained = [fact("g", 90_001, "geometry", "public", -1)];
    assert_eq!(
        resolve(&table, &unconstrained),
        Err(PlanError::UndeclaredSrid { column: "g".into() })
    );
    let declared = resolve(&table.clone().with_srid("g", 3857), &unconstrained).unwrap();
    let g = declared.columns()[0].geometry.unwrap();
    assert_eq!(
        (g.srid, g.srid_source, g.layout()),
        (3857, SridSource::Declared, GeometryLayout::Any)
    );
    // A family-only typmod still needs the SRID declared.
    let family_only = [fact(
        "g",
        90_001,
        "geometry",
        "public",
        geometry_typmod(6, false, false, 0),
    )];
    assert_eq!(
        resolve(&table, &family_only),
        Err(PlanError::UndeclaredSrid { column: "g".into() })
    );
    let region = resolve(&table.clone().with_srid("g", 0), &family_only).unwrap();
    assert_eq!(
        region.columns()[0].geometry.unwrap().layout(),
        GeometryLayout::Region
    );
    assert_eq!(
        resolve(&table.clone().with_srid("geom", 3857), &facts[3..]),
        Err(PlanError::SridConflict {
            column: "geom".into(),
            typmod_srid: 4326,
            declared_srid: 3857
        })
    );
    assert!(resolve(&table.clone().with_srid("geom", 4326), &facts[3..]).is_ok());
    assert_eq!(
        resolve(&table.clone().with_srid("id", 4326), &facts[..1]),
        Err(PlanError::UnknownSridDeclaration("id".into()))
    );
    assert_eq!(
        resolve(
            &table,
            &[fact(
                "c",
                90_001,
                "geometry",
                "public",
                geometry_typmod(7, false, false, 4326)
            )]
        ),
        Err(PlanError::UnsupportedGeometryFamily {
            column: "c".into(),
            family: "GeometryCollection"
        })
    );
    assert_eq!(
        resolve(&table, &[fact("geo", 90_002, "geography", "public", -1)]),
        Err(PlanError::Geography {
            column: "geo".into()
        })
    );
    // Only types owned by the spatial extension are spatial.
    assert!(matches!(
        resolve(&table, &[fact("g", 90_003, "geometry", "elsewhere", -1)]),
        Err(PlanError::UnsupportedType { .. })
    ));
    assert_eq!(
        resolve(&table, &[fact("n", 1700, "numeric", "pg_catalog", -1)]),
        Err(PlanError::UnconstrainedNumeric { column: "n".into() })
    );
    assert!(matches!(
        resolve(
            &table,
            &[fact(
                "n",
                1700,
                "numeric",
                "pg_catalog",
                ((40 << 16) | 2) + 4
            )]
        ),
        Err(PlanError::NumericOutOfRange { precision: 40, .. })
    ));
    // numeric(5,-2): negative scales (PostgreSQL 15+) are rejected.
    assert!(matches!(
        resolve(
            &table,
            &[fact(
                "n",
                1700,
                "numeric",
                "pg_catalog",
                ((5 << 16) | 0x7fe) + 4
            )]
        ),
        Err(PlanError::NumericOutOfRange { scale: -2, .. })
    ));
    assert!(matches!(
        resolve(&table, &[fact("j", 3802, "jsonb", "pg_catalog", -1)]),
        Err(PlanError::UnsupportedType { .. })
    ));
    assert_eq!(
        resolve(&table, &[facts[0].clone(), facts[0].clone()]),
        Err(PlanError::DuplicateColumn("id".into()))
    );
    // A query source's COPY wraps the caller SQL verbatim on its own lines.
    let query = PostgisSource::query("SELECT id FROM t -- comment").unwrap();
    assert_eq!(
        resolve(&query, &facts[..1]).unwrap().copy_sql(),
        "COPY (\nSELECT id FROM t -- comment\n) TO STDOUT (FORMAT binary)"
    );
}

#[test]
fn catalog_maps_relations_to_sources() {
    let mut catalog = PostgisCatalog::new();
    let relation = PostgisRelation::new("public", "zones").unwrap();
    let source = PostgisSource::table(PostgisRelation::new("gis", "zone_polygons").unwrap());
    catalog.insert(relation.clone(), source.clone()).unwrap();
    assert_eq!(catalog.get(&relation), Some(&source));
    assert_eq!(
        catalog.insert(relation.clone(), source),
        Err(PlanError::DuplicateRelation(relation))
    );
    assert_eq!(catalog.len(), 1);
}
