// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of host result export: exact text, decimal, float, boolean, integer, binary, timestamp and duration columns and their layout checks.

use super::*;

#[test]
fn numeric_host_result_preserves_exact_utf8_descriptor() {
    let field = Field {
        id: FieldId(41),
        name: "average_duration".into(),
        value_type: ValueType::numeric(true),
    };
    let metadata = crate::data::c_abi::logical_type_metadata(&field.value_type).unwrap();
    let name = field.name.as_bytes();
    let layout = CugeoGeometryCudfHostColumnLayout {
        field_id: field.id.0,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
        decimal_precision: metadata.decimal_precision,
        decimal_scale: metadata.decimal_scale,
        time_unit: metadata.time_unit,
        timestamp_adjusted_to_utc: metadata.timestamp_adjusted_to_utc,
        type_digest: metadata.type_digest,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
        field_name: bytes(name),
        row_count: 2,
        values_bytes: 0,
        text_offsets_bytes: 3 * size_of::<i64>() as u64,
        text_chars_bytes: 7,
        validity_bytes: 2,
        ..CugeoGeometryCudfHostColumnLayout::new()
    };

    let mut storage = HostColumnStorage::from_layout(&field, &layout, 2).unwrap();
    let descriptor = host_column_desc(&field, 2, &mut storage).unwrap();
    assert_eq!(descriptor.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC);
    assert_eq!(descriptor.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT);
    assert_eq!(descriptor.type_digest, metadata.type_digest);

    let mut wrong = layout;
    wrong.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    assert!(HostColumnStorage::from_layout(&field, &wrong, 2).is_err());

    let duration = Field {
        id: FieldId(42),
        name: "trip_duration".into(),
        value_type: ValueType::duration(TimeUnit::Microsecond, true),
    };
    let duration_metadata =
        crate::data::c_abi::logical_type_metadata(&duration.value_type).unwrap();
    let duration_layout = CugeoGeometryCudfHostColumnLayout {
        field_id: duration.id.0,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: duration_metadata.type_digest,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: bytes(duration.name.as_bytes()),
        row_count: 2,
        values_bytes: 2 * size_of::<i64>() as u64,
        text_offsets_bytes: 0,
        text_chars_bytes: 0,
        validity_bytes: 2,
        ..CugeoGeometryCudfHostColumnLayout::new()
    };
    let mut duration_storage =
        HostColumnStorage::from_layout(&duration, &duration_layout, 2).unwrap();
    let duration_descriptor = host_column_desc(&duration, 2, &mut duration_storage).unwrap();
    assert_eq!(
        duration_descriptor.logical_type,
        CUGEO_GEOMETRY_CUDF_TYPE_DURATION
    );
    assert_eq!(
        duration_descriptor.time_unit,
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND
    );
    assert_eq!(
        duration_descriptor.layout,
        CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
    );

    let timestamp = Field {
        id: FieldId(43),
        name: "pickup_month".into(),
        value_type: ValueType::timestamp(TimeUnit::Microsecond, false),
    };
    let timestamp_metadata =
        crate::data::c_abi::logical_type_metadata(&timestamp.value_type).unwrap();
    let timestamp_layout = CugeoGeometryCudfHostColumnLayout {
        field_id: timestamp.id.0,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
        type_digest: timestamp_metadata.type_digest,
        nullable: 0,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: bytes(timestamp.name.as_bytes()),
        row_count: 2,
        values_bytes: 2 * size_of::<i64>() as u64,
        text_offsets_bytes: 0,
        text_chars_bytes: 0,
        validity_bytes: 0,
        ..CugeoGeometryCudfHostColumnLayout::new()
    };
    let mut timestamp_storage =
        HostColumnStorage::from_layout(&timestamp, &timestamp_layout, 2).unwrap();
    let timestamp_descriptor = host_column_desc(&timestamp, 2, &mut timestamp_storage).unwrap();
    assert_eq!(
        timestamp_descriptor.logical_type,
        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
    );
    assert_eq!(
        timestamp_descriptor.time_unit,
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND
    );
    assert_eq!(
        timestamp_descriptor.layout,
        CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
    );
}

fn fixed_width_layout(field: &Field, rows: usize) -> CugeoGeometryCudfHostColumnLayout {
    let metadata = crate::data::c_abi::logical_type_metadata(&field.value_type).unwrap();
    CugeoGeometryCudfHostColumnLayout {
        field_id: field.id.0,
        logical_type: metadata.logical_type,
        decimal_precision: metadata.decimal_precision,
        decimal_scale: metadata.decimal_scale,
        time_unit: metadata.time_unit,
        timestamp_adjusted_to_utc: metadata.timestamp_adjusted_to_utc,
        type_digest: metadata.type_digest,
        nullable: u32::from(field.value_type.nullable),
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: bytes(field.name.as_bytes()),
        row_count: rows as u64,
        values_bytes: (rows * size_of::<u64>()) as u64,
        text_offsets_bytes: 0,
        text_chars_bytes: 0,
        validity_bytes: if field.value_type.nullable {
            rows as u64
        } else {
            0
        },
        ..CugeoGeometryCudfHostColumnLayout::new()
    }
}

unsafe extern "C" fn decimal_result_to_host_mock(
    _result: *mut CugeoGeometryCudfResult,
    table: *mut CugeoGeometryCudfMutableHostTableDesc,
    _diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    if table.is_null() {
        return 91;
    }
    // SAFETY: the test passes one live, writable table descriptor.
    let table = unsafe { &mut *table };
    if table.column_count != 3 || table.row_count != 4 || table.columns.is_null() {
        return 92;
    }
    let payloads = [
        [i64::MIN, i64::MAX, -42, 0],
        [1_234_000, i64::MIN, -1, 0],
        [0, 1, -12_345, 99_999],
    ];
    let precisions = [18, 15, 5];
    let scales = [0, 5, 5];
    let nullability = [0, 1, 0];
    for column_index in 0..3 {
        // SAFETY: column_count is exactly three and the caller supplied a
        // live contiguous descriptor array.
        let column = unsafe { &mut *table.columns.add(column_index) };
        if column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
            || column.decimal_precision != precisions[column_index]
            || column.decimal_scale != scales[column_index]
            || column.nullable != nullability[column_index]
            || column.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
            || column.row_count != 4
            || column.values_bytes != 4 * size_of::<i64>() as u64
            || column.values.is_null()
            || (column.values as usize) % std::mem::align_of::<i64>() != 0
            || !column.text_offsets.is_null()
            || column.text_offsets_bytes != 0
            || !column.text_chars.is_null()
            || column.text_chars_bytes != 0
        {
            return 93;
        }
        // SAFETY: the checked destination is aligned and has exact space
        // for the four-element source payload.
        unsafe {
            std::ptr::copy_nonoverlapping(
                payloads[column_index].as_ptr(),
                column.values.cast::<i64>(),
                4,
            );
        }
        if column_index == 1 {
            if column.validity.is_null() || column.validity_bytes != 4 {
                return 94;
            }
            // SAFETY: the nullable descriptor exposes four validity bytes.
            unsafe {
                std::ptr::copy_nonoverlapping([1_u8, 0, 1, 1].as_ptr(), column.validity, 4);
            }
        } else if !column.validity.is_null() || column.validity_bytes != 0 {
            return 95;
        }
    }
    CUGEO_GEOMETRY_CUDF_SUCCESS
}

#[test]
fn decimal64_host_export_live_c_abi_mock_preserves_exact_scaled_text() {
    let fields = [
        Field {
            id: FieldId(71),
            name: "whole_extremes".into(),
            value_type: ValueType::decimal(18, 0, false),
        },
        Field {
            id: FieldId(72),
            name: "reported_distance".into(),
            value_type: ValueType::decimal(15, 5, true),
        },
        Field {
            id: FieldId(73),
            name: "fraction_only".into(),
            value_type: ValueType::decimal(5, 5, false),
        },
    ];
    let layouts = fields
        .iter()
        .map(|field| fixed_width_layout(field, 4))
        .collect::<Vec<_>>();
    let mut storage = fields
        .iter()
        .zip(&layouts)
        .map(|(field, layout)| HostColumnStorage::from_layout(field, layout, 4).unwrap())
        .collect::<Vec<_>>();
    {
        let mut columns = fields
            .iter()
            .zip(&mut storage)
            .map(|(field, storage)| host_column_desc(field, 4, storage).unwrap())
            .collect::<Vec<_>>();
        for ((field, layout), column) in fields.iter().zip(&layouts).zip(&columns) {
            let metadata = crate::data::c_abi::logical_type_metadata(&field.value_type).unwrap();
            assert_eq!(column.field_id, field.id.0);
            assert_eq!(column.type_digest, metadata.type_digest);
            assert_eq!(column.decimal_precision, layout.decimal_precision);
            assert_eq!(column.decimal_scale, layout.decimal_scale);
            assert_eq!(column.field_name.size, field.name.len() as u64);
        }
        let mut table = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: 4,
            column_count: columns.len() as u64,
            columns: columns.as_mut_ptr(),
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        let mut diagnostic = new_diagnostic();
        // SAFETY: the mock receives the exact public C-ABI descriptor and
        // all typed destination buffers remain live through the call.
        let status =
            unsafe { decimal_result_to_host_mock(ptr::null_mut(), &mut table, &mut diagnostic) };
        assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
    }

    let observed = storage
        .into_iter()
        .map(HostColumnStorage::into_values)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        observed[0],
        (
            HostColumnValues::Text(
                vec![
                    "-9223372036854775808".into(),
                    "9223372036854775807".into(),
                    "-42".into(),
                    "0".into(),
                ]
                .into(),
            ),
            None,
        )
    );
    assert_eq!(
        observed[1],
        (
            HostColumnValues::Text(
                vec![
                    "12.34000".into(),
                    "-92233720368547.75808".into(),
                    "-0.00001".into(),
                    "0.00000".into(),
                ]
                .into(),
            ),
            Some(vec![1, 0, 1, 1]),
        )
    );
    assert_eq!(
        observed[2],
        (
            HostColumnValues::Text(
                vec![
                    "0.00000".into(),
                    "0.00001".into(),
                    "-0.12345".into(),
                    "0.99999".into(),
                ]
                .into(),
            ),
            None,
        )
    );
}

#[test]
fn decimal64_host_export_handles_zero_rows_and_rejects_malformed_layouts() {
    let field = Field {
        id: FieldId(74),
        name: "empty_decimal".into(),
        value_type: ValueType::decimal(15, 5, true),
    };
    let layout = fixed_width_layout(&field, 0);
    let mut storage = HostColumnStorage::from_layout(&field, &layout, 0).unwrap();
    let descriptor = host_column_desc(&field, 0, &mut storage).unwrap();
    assert!(descriptor.values.is_null());
    assert!(descriptor.validity.is_null());
    assert_eq!(descriptor.values_bytes, 0);
    assert_eq!(descriptor.validity_bytes, 0);
    assert_eq!(
        storage.into_values().unwrap(),
        (HostColumnValues::Text(Arc::from([])), Some(Vec::new()))
    );

    let base = fixed_width_layout(&field, 2);
    let mut malformed = Vec::new();
    let mut wrong = base;
    wrong.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.decimal_precision = 14;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.decimal_scale = 4;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.type_digest.bytes[0] ^= 1;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.nullable = 0;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.row_count = 3;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.values_bytes -= 1;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.text_offsets_bytes = size_of::<i32>() as u64;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.validity_bytes = 1;
    malformed.push(wrong);
    let mut wrong = base;
    wrong.geometry_type = 1;
    malformed.push(wrong);
    for layout in &malformed {
        assert!(HostColumnStorage::from_layout(&field, layout, 2).is_err());
    }

    let wrong_name = b"other";
    let mut wrong = base;
    wrong.field_name = bytes(wrong_name);
    assert!(HostColumnStorage::from_layout(&field, &wrong, 2).is_err());

    // Decimal 19..38 is stored in 16 bytes per value, never 8.
    for precision in [19, 38] {
        let decimal128 = Field {
            id: FieldId(75),
            name: "decimal128".into(),
            value_type: ValueType::decimal(precision, 5, false),
        };
        let mut layout = fixed_width_layout(&decimal128, 2);
        assert!(HostColumnStorage::from_layout(&decimal128, &layout, 2).is_err());
        layout.values_bytes = 2 * size_of::<i128>() as u64;
        assert!(matches!(
            HostColumnStorage::from_layout(&decimal128, &layout, 2),
            Ok(HostColumnStorage::Decimal128 { scale: 5, .. })
        ));
    }
    let mut decimal64 = fixed_width_layout(&field, 2);
    decimal64.values_bytes = 2 * size_of::<i128>() as u64;
    assert!(HostColumnStorage::from_layout(&field, &decimal64, 2).is_err());

    assert_eq!(decimal_text(i64::MIN.into(), 18), "-9.223372036854775808");
    assert_eq!(decimal_text(i64::MAX.into(), 18), "9.223372036854775807");
    assert_eq!(decimal_text(0, 0), "0");
    assert_eq!(decimal_text(-5, 3), "-0.005");
    assert_eq!(
        decimal_text(85_070_591_730_234_615_847_396_907_784_232_501_249, 0),
        "85070591730234615847396907784232501249"
    );
    assert_eq!(
        decimal_text(-(10_i128.pow(38) - 1), 38),
        "-0.99999999999999999999999999999999999999"
    );
    assert_eq!(
        decimal_text(i128::MIN, 2),
        "-1701411834604692317316873037158841057.28"
    );
    assert!(checked_byte_extent(usize::MAX, size_of::<i64>(), "decimal value").is_err());
}

#[test]
fn float64_host_export_live_c_abi_mock_copies_three_aligned_columns() {
    let fields = [
        Field {
            id: FieldId(51),
            name: "average_speed".into(),
            value_type: ValueType::float64(false),
        },
        Field {
            id: FieldId(52),
            name: "average_distance".into(),
            value_type: ValueType::float64(true),
        },
        Field {
            id: FieldId(53),
            name: "average_fare".into(),
            value_type: ValueType::float64(false),
        },
    ];
    let expected = [
        [1.25_f64, -0.0],
        [f64::from_bits(0x7ff8_0000_0000_0042), 42.5],
        [f64::NEG_INFINITY, f64::INFINITY],
    ];

    for (column, (field, expected)) in fields.iter().zip(expected).enumerate() {
        let layout = fixed_width_layout(field, expected.len());
        let mut storage = HostColumnStorage::from_layout(field, &layout, expected.len()).unwrap();
        {
            let descriptor = host_column_desc(field, expected.len() as u64, &mut storage).unwrap();
            assert_eq!(descriptor.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
            assert_eq!(descriptor.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
            assert_eq!(descriptor.values_bytes, 2 * size_of::<f64>() as u64);
            assert_eq!(
                (descriptor.values as usize) % std::mem::align_of::<f64>(),
                0
            );
            assert_eq!(descriptor.validity.is_null(), column != 1);

            // SAFETY: the descriptor was made from this live typed storage and
            // exposes exactly two f64 values plus, for column 1, two validity bytes.
            unsafe {
                std::slice::from_raw_parts_mut(descriptor.values.cast::<f64>(), expected.len())
                    .copy_from_slice(&expected);
                if column == 1 {
                    std::slice::from_raw_parts_mut(descriptor.validity, expected.len())
                        .copy_from_slice(&[1, 0]);
                }
            }
        }
        // The copied Rust allocation remains authoritative after the mock
        // native call's destination-descriptor lifetime has ended.
        let (values, validity) = storage.into_values().unwrap();
        let HostColumnValues::Float64(values) = values else {
            panic!("Float64 native output was mapped to the wrong host storage")
        };
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(validity, (column == 1).then(|| vec![1, 0]));
    }
}

#[test]
fn float64_host_export_accepts_zero_rows_and_rejects_layout_mismatches() {
    let field = Field {
        id: FieldId(54),
        name: "empty_average".into(),
        value_type: ValueType::float64(true),
    };
    let layout = fixed_width_layout(&field, 0);
    let mut storage = HostColumnStorage::from_layout(&field, &layout, 0).unwrap();
    let descriptor = host_column_desc(&field, 0, &mut storage).unwrap();
    assert!(descriptor.values.is_null());
    assert!(descriptor.validity.is_null());
    assert_eq!(descriptor.values_bytes, 0);
    assert_eq!(descriptor.validity_bytes, 0);
    let (values, validity) = storage.into_values().unwrap();
    assert_eq!(values, HostColumnValues::Float64(Arc::from([])));
    assert_eq!(validity, Some(Vec::new()));

    let mut wrong_width = fixed_width_layout(&field, 2);
    wrong_width.values_bytes -= 1;
    assert!(HostColumnStorage::from_layout(&field, &wrong_width, 2).is_err());

    let mut wrong_layout = fixed_width_layout(&field, 2);
    wrong_layout.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    assert!(HostColumnStorage::from_layout(&field, &wrong_layout, 2).is_err());

    let mut wrong_type = fixed_width_layout(&field, 2);
    wrong_type.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    assert!(HostColumnStorage::from_layout(&field, &wrong_type, 2).is_err());

    assert!(checked_byte_extent(usize::MAX, size_of::<f64>(), "test").is_err());
}

#[test]
fn boolean_int32_and_binary_host_exports_decode_their_storage() {
    let field = |id, value_type| Field {
        id: FieldId(id),
        name: format!("column_{id}"),
        value_type,
    };
    let boolean = field(1, ValueType::boolean(false));
    let mut layout = fixed_width_layout(&boolean, 3);
    layout.values_bytes = 3;
    let mut storage = HostColumnStorage::from_layout(&boolean, &layout, 3).unwrap();
    let descriptor = host_column_desc(&boolean, 3, &mut storage).unwrap();
    assert_eq!(descriptor.values_bytes, 3);
    let HostColumnStorage::Boolean { values, .. } = &mut storage else {
        panic!("boolean storage");
    };
    values.copy_from_slice(&[1, 0, 1]);
    assert_eq!(
        storage.into_values().unwrap().0,
        HostColumnValues::Boolean(Arc::from([1, 0, 1]))
    );
    let mut storage = HostColumnStorage::from_layout(&boolean, &layout, 3).unwrap();
    let HostColumnStorage::Boolean { values, .. } = &mut storage else {
        panic!("boolean storage");
    };
    values[1] = 2;
    assert!(storage.into_values().is_err());

    let int32 = field(2, ValueType::int32(true));
    let mut layout = fixed_width_layout(&int32, 2);
    layout.values_bytes = 2 * size_of::<i32>() as u64;
    let mut storage = HostColumnStorage::from_layout(&int32, &layout, 2).unwrap();
    assert_eq!(
        host_column_desc(&int32, 2, &mut storage)
            .unwrap()
            .values_bytes,
        8
    );
    layout.values_bytes = 2 * size_of::<i64>() as u64;
    assert!(HostColumnStorage::from_layout(&int32, &layout, 2).is_err());

    let binary = field(3, ValueType::binary(true));
    let mut layout = fixed_width_layout(&binary, 3);
    layout.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
    layout.values_bytes = 0;
    layout.text_offsets_bytes = 4 * size_of::<i64>() as u64;
    layout.text_chars_bytes = 3;
    let mut storage = HostColumnStorage::from_layout(&binary, &layout, 3).unwrap();
    let descriptor = host_column_desc(&binary, 3, &mut storage).unwrap();
    assert_eq!(descriptor.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL);
    assert_eq!(descriptor.text_chars_bytes, 3);
    let HostColumnStorage::Binary { offsets, bytes, .. } = &mut storage else {
        panic!("binary storage");
    };
    offsets.copy_from_slice(&[0, 2, 2, 3]);
    bytes.copy_from_slice(&[0x00, 0xff, 0xc3]);
    assert_eq!(
        storage.into_values().unwrap().0,
        HostColumnValues::Binary(Arc::from([vec![0x00, 0xff], vec![], vec![0xc3]]))
    );
    let mut wrong = layout;
    wrong.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    assert!(HostColumnStorage::from_layout(&binary, &wrong, 3).is_err());
    let storage = HostColumnStorage::from_layout(&binary, &layout, 3).unwrap();
    assert_eq!(storage.geometry_encoding(), None);

    assert!(offset_ranges(&[0, 2, 1, 3], 3).is_err());
    assert!(offset_ranges(&[1, 2, 3], 3).is_err());
    assert!(offset_ranges(&[0, 2, 2], 3).is_err());
}

#[test]
fn timestamp_and_duration_host_export_preserve_each_supported_unit() {
    for (index, value_type) in [
        ValueType::timestamp(TimeUnit::Millisecond, false),
        ValueType::timestamp(TimeUnit::Microsecond, false),
        ValueType::duration(TimeUnit::Millisecond, false),
        ValueType::duration(TimeUnit::Microsecond, false),
    ]
    .into_iter()
    .enumerate()
    {
        let field = Field {
            id: FieldId(60 + index as u32),
            name: format!("temporal_{index}"),
            value_type,
        };
        let layout = fixed_width_layout(&field, 2);
        let mut storage = HostColumnStorage::from_layout(&field, &layout, 2).unwrap();
        let descriptor = host_column_desc(&field, 2, &mut storage).unwrap();
        assert_eq!(descriptor.time_unit, layout.time_unit);
        assert_eq!(descriptor.logical_type, layout.logical_type);
        assert_eq!(descriptor.type_digest, layout.type_digest);
        assert_eq!(descriptor.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);

        let mut wrong_unit = layout;
        wrong_unit.time_unit = if layout.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND {
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND
        } else {
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
        };
        assert!(HostColumnStorage::from_layout(&field, &wrong_unit, 2).is_err());

        let (values, validity) = storage.into_values().unwrap();
        assert_eq!(values, HostColumnValues::Int64(Arc::from([0, 0])));
        assert_eq!(validity, None);
    }
}
