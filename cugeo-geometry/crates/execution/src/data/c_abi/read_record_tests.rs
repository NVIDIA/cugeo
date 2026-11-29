// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use cugeo_geometry_plan::{
    BoundField, Family, Field, FieldId, Presentation, RelationId, RowIdentity,
};

#[test]
fn read_decode_facts_accept_only_known_checked_layouts() {
    let mut record = CugeoGeometryCudfSemanticRecord::new();
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD;
    record.tag = 1;
    record.arguments[3] = 1;
    for fact in [
        CUGEO_GEOMETRY_CUDF_READ_DECODE_NONE,
        CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY,
    ] {
        record.arguments[7] = fact;
        validate_semantic_record_metadata(&record, b"", b"").unwrap();
    }
    for fact in [2, u64::MAX] {
        record.arguments[7] = fact;
        assert!(validate_semantic_record_metadata(&record, b"", b"").is_err());
    }
}

#[test]
fn geometry_records_bind_numeric_labels_to_exact_canonical_types() {
    for (srid, axes_mask) in [0_i32, 1, 3857, 4326, 999_999]
        .into_iter()
        .flat_map(|srid| (1_u64..=15).map(move |axes| (srid, axes)))
    {
        let mut value = ValueType::geometry([Family::Point], true);
        if srid != 0 {
            let DataType::Geometry(geometry) = &mut value.data else {
                unreachable!()
            };
            geometry.properties[0].value = PropertyState::Uniform(Some(
                cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: srid.to_string(),
                }),
            ));
        }
        let DataType::Geometry(geometry) = &mut value.data else {
            unreachable!()
        };
        geometry.axes = [
            (1, cugeo_geometry_plan::Axes::XY),
            (2, cugeo_geometry_plan::Axes::XYZ),
            (4, cugeo_geometry_plan::Axes::XYM),
            (8, cugeo_geometry_plan::Axes::XYZM),
        ]
        .into_iter()
        .filter_map(|(bit, axes)| (axes_mask & bit != 0).then_some(axes))
        .collect();
        let hex = digest_lower_hex(value_type_digest(&value).unwrap());
        let record = CugeoGeometryCudfSemanticRecord {
            kind: CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT,
            tag: 2,
            arguments: [
                0,
                u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
                1,
                u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA),
                u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR),
                0,
                0,
                0,
            ],
            geometry_family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            geometry_srid: srid,
            geometry_flags: 1 | (axes_mask << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT),
            text0: CugeoGeometryCudfBytes {
                data: hex.as_ptr(),
                size: hex.len() as u64,
            },
            ..CugeoGeometryCudfSemanticRecord::new()
        };
        validate_semantic_record_metadata(&record, &hex, b"").unwrap();
        let (mask, label, flags) = geometry_facts(&value).unwrap();
        assert_eq!(
            (mask, label, flags),
            (
                CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                srid,
                record.geometry_flags
            )
        );
        let encoded = CugeoGeometryCudfSemanticRecord {
            geometry_family_mask: mask,
            geometry_srid: label,
            geometry_flags: flags,
            ..record
        };
        assert!(geometry_record_valid(
            &encoded,
            value_type_digest(&value).unwrap()
        ));
        if srid == 0 && axes_mask == 2 {
            assert_eq!(
                std::str::from_utf8(&hex).unwrap(),
                "e76ee1c658a093578e1f99bb24615fa09c01ed1436ed70c5c47f099cf9edd5ad"
            );
        }
        for fact in 0..6 {
            let mut forged = record;
            match fact {
                0 => forged.geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                1 => forged.geometry_srid ^= 1,
                2 => forged.geometry_flags ^= 1,
                3 => forged.geometry_flags ^= 1 << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT,
                4 => forged.geometry_flags |= 1 << 6,
                _ => forged.geometry_flags |= 1 << 40,
            }
            assert_eq!(
                validate_semantic_record_metadata(&forged, &hex, b"")
                    .unwrap_err()
                    .code(),
                CugeoGeometryCudfStatusCode::InvalidArgument
            );
        }
        let mut incomplete = record;
        incomplete.geometry_family_mask = 0;
        assert_eq!(
            validate_semantic_record_metadata(&incomplete, &hex, b"")
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::ReservedNonzero
        );
        for identity in ["04326", "+4326", "0", "EPSG:4326"] {
            let mut malformed = value.clone();
            let DataType::Geometry(geometry) = &mut malformed.data else {
                unreachable!()
            };
            geometry.properties[0].value = PropertyState::Uniform(Some(
                cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: identity.into(),
                }),
            ));
            assert!(geometry_facts(&malformed).is_none());
            let hex = digest_lower_hex(value_type_digest(&malformed).unwrap());
            let mut forged = record;
            forged.text0 = CugeoGeometryCudfBytes {
                data: hex.as_ptr(),
                size: hex.len() as u64,
            };
            assert_eq!(
                validate_semantic_record_metadata(&forged, &hex, b"")
                    .unwrap_err()
                    .code(),
                CugeoGeometryCudfStatusCode::InvalidArgument
            );
        }
        let DataType::Geometry(geometry) = &mut value.data else {
            unreachable!()
        };
        geometry.properties[0].value = PropertyState::Uniform(Some(
            cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Authority {
                authority: "EPSG".into(),
                code: "4326".into(),
                definition_version: "1".into(),
            }),
        ));
        assert!(geometry_facts(&value).is_none());
    }
}

#[test]
fn read_geometry_source_and_output_arity_contracts() {
    let mut relation = relation();
    relation.fields.truncate(1);
    let mut value = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(geometry) = &mut value.data else {
        unreachable!()
    };
    geometry.properties[0].value = PropertyState::Uniform(Some(
        cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "4326".into(),
        }),
    ));
    relation.fields[0].field.value_type = value.clone();
    let mut records = SemanticBuilder::default();
    records.push(
        CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
        CUGEO_GEOMETRY_CUDF_OP_READ,
        [
            u64::from(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
            u64::from(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
            CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE,
            0,
            CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE
                | (CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE << 8)
                | (CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM << 16),
            1,
        ],
        b"",
        b"",
    );
    let hex = digest_lower_hex(value_type_digest(&value).unwrap());
    records.push(
        CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT,
        2,
        [
            0,
            u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
            1,
            u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA),
            u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR),
            0,
            0,
            0,
        ],
        &hex,
        b"",
    );
    records.records.last_mut().unwrap().geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    records.records.last_mut().unwrap().geometry_srid = 4326;
    records.records.last_mut().unwrap().geometry_flags =
        1 | (1 << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT);
    append_read_relation_binding(RelationId(7), &relation, &mut records).unwrap();
    let check = |records: &SemanticBuilder| {
        let text0: Vec<&[u8]> = records.text0.iter().map(Vec::as_slice).collect();
        let text1: Vec<&[u8]> = records.text1.iter().map(Vec::as_slice).collect();
        for ((record, a), b) in records.records.iter().zip(&text0).zip(&text1) {
            let mut record = *record;
            record.text0.data = if a.is_empty() {
                ptr::null()
            } else {
                a.as_ptr()
            };
            record.text1.data = if b.is_empty() {
                ptr::null()
            } else {
                b.as_ptr()
            };
            validate_semantic_record_metadata(&record, a, b).unwrap();
        }
        read_binding::ReadBindingValidator::default().validate(
            b"input",
            &records.records,
            &text0,
            &text1,
            None,
        )
    };
    check(&records).unwrap();
    records.records[3].arguments[7] = CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY;
    assert_eq!(
        check(&records).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    records.records[3].arguments[7] = 0;
    records.records[3].arguments[3] ^= 1;
    assert_eq!(
        check(&records).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    records.records[3].arguments[3] ^= 1;
    records.records.pop();
    records.text0.pop();
    records.text1.pop();
    records.records[2].arguments[1] = 0;
    assert_eq!(
        check(&records).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
}

fn field(output: u32, source: u32) -> BoundField {
    BoundField {
        field: Field {
            id: FieldId(output),
            name: format!("field-{source}"),
            value_type: ValueType::int32(true),
        },
        lineage: FieldLineage::Input {
            input: "input".into(),
            field: FieldId(source),
        },
    }
}

fn relation() -> BoundRelation {
    BoundRelation {
        literal_boundary: false,
        id: RelationId(7),
        kind: BoundRelationKind::Read {
            input: "input".into(),
            host: None,
        },
        fields: vec![field(10, 1), field(20, 2)],
        shape: Shape::Relation,
        active_geometry: None,
        row_identity: RowIdentity::Source {
            input: "input".into(),
            domain: "rows".into(),
            occurrence: RelationId(7),
        },
        presentation: Presentation::default(),
    }
}

fn serialize(relation: &BoundRelation) -> Result<SemanticBuilder, CAbiError> {
    let mut records = SemanticBuilder::default();
    append_read_relation_binding(RelationId(7), relation, &mut records)?;
    Ok(records)
}

#[test]
fn read_serializer_emits_header_and_ordered_source_mappings() {
    let records = serialize(&relation()).unwrap();
    assert_eq!(records.records.len(), 3);
    assert_eq!(
        records.records[0].kind,
        CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING
    );
    assert_eq!(
        records.records[0].arguments[0],
        u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION)
    );
    assert_eq!(records.records[0].arguments[1], 2);
    assert_eq!(records.text0[0], b"input");
    assert_eq!(records.text1[0], b"rows");
    assert_eq!(records.records[1].arguments[0..3], [0, 1, 10]);
    assert_eq!(records.records[2].arguments[0..3], [1, 2, 20]);
}

#[test]
fn read_serializer_distinguishes_all_input_shapes() {
    let mut relation = relation();
    let relation_records = serialize(&relation).unwrap();
    relation.shape = Shape::Vector;
    let vector_records = serialize(&relation).unwrap();
    relation.shape = Shape::Scalar;
    let scalar_records = serialize(&relation).unwrap();
    assert_eq!(
        relation_records.records[0].arguments[0],
        u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION)
    );
    assert_eq!(
        vector_records.records[0].arguments[0],
        u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR)
    );
    assert_eq!(
        scalar_records.records[0].arguments[0],
        u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR)
    );
    let digest =
        |records: &SemanticBuilder| digest_from_words_le(&records.records[0].arguments[2..6]);
    assert_ne!(digest(&relation_records), digest(&vector_records));
    assert_ne!(digest(&vector_records), digest(&scalar_records));
    assert_ne!(digest(&relation_records), digest(&scalar_records));
}

#[test]
fn read_serializer_rejects_non_bijective_or_wrong_input_lineage() {
    let mut duplicate_source = relation();
    duplicate_source.fields[1].lineage = FieldLineage::Input {
        input: "input".into(),
        field: FieldId(1),
    };
    assert_eq!(
        serialize(&duplicate_source).err().unwrap().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    let mut duplicate_output = relation();
    duplicate_output.fields[1].field.id = FieldId(10);
    assert_eq!(
        serialize(&duplicate_output).err().unwrap().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    let mut wrong_input = relation();
    wrong_input.fields[1].lineage = FieldLineage::Input {
        input: "other".into(),
        field: FieldId(2),
    };
    assert_eq!(
        serialize(&wrong_input).err().unwrap().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
}

#[test]
fn read_serializer_rejects_missing_property_inverse() {
    let mut missing = relation();
    let mut geometry = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(geometry_type) = &mut geometry.data else {
        unreachable!()
    };
    geometry_type.properties[0].value = PropertyState::PerValue(FieldId(999));
    missing.fields[0].field.value_type = geometry;
    assert_eq!(
        serialize(&missing).err().unwrap().code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
}

#[test]
fn read_serializer_inverse_maps_property_ids_and_preserves_digest_bytes() {
    let mut aliased = relation();
    let mut output_type = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(output_geometry) = &mut output_type.data else {
        unreachable!()
    };
    output_geometry.properties[0].value = PropertyState::PerValue(FieldId(20));
    output_geometry.properties[1].value = PropertyState::PerValue(FieldId(10));
    aliased.fields[0].field.value_type = output_type.clone();

    let records = serialize(&aliased).unwrap();
    let mut source_type = output_type;
    let DataType::Geometry(source_geometry) = &mut source_type.data else {
        unreachable!()
    };
    source_geometry.properties[0].value = PropertyState::PerValue(FieldId(2));
    source_geometry.properties[1].value = PropertyState::PerValue(FieldId(1));
    let expected = serialized_digest("spatial-execution/value-type", &source_type).unwrap();
    let encoded = &records.records[1].arguments[3..7];
    assert_eq!(digest_from_words_le(encoded), expected);
    for (word, bytes) in encoded.iter().zip(expected.bytes.chunks_exact(8)) {
        assert_eq!(&word.to_le_bytes(), bytes);
    }
}
