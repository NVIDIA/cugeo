// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_semantic_record_metadata(
    record: &CugeoGeometryCudfSemanticRecord,
    text0: &[u8],
    text1: &[u8],
) -> Result<(), CAbiError> {
    validate_header(
        record.struct_size,
        size_of::<CugeoGeometryCudfSemanticRecord>(),
        "semantic record",
    )?;
    if record.flags != 0
        || record.reserved0 != 0
        || record.reserved.iter().any(|v| *v != 0)
        || (!matches!(
            record.kind,
            CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT
                | CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT
                | CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD
        ) && record.geometry_family_mask != 0)
        || (record.geometry_family_mask == 0
            && (record.geometry_srid != 0 || record.geometry_flags != 0))
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ReservedNonzero,
            "semantic record",
        ));
    }
    if !(CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN..=CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY)
        .contains(&record.kind)
        || record.tag == 0
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "semantic record tag",
        ));
    }
    validate_text_span(
        record.text0,
        text0,
        CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize,
        true,
        "semantic record text0",
    )?;
    validate_text_span(
        record.text1,
        text1,
        CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize,
        true,
        "semantic record text1",
    )?;
    let valid_tag = match record.kind {
        CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN => {
            (CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR..=CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR)
                .contains(&record.tag)
                && text0.is_empty()
                && text1.is_empty()
                && match record.tag {
                    CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR => record.arguments.iter().all(|v| *v == 0),
                    CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS => {
                        record.arguments[1..].iter().all(|v| *v == 0)
                    }
                    CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS => {
                        record.arguments[3..].iter().all(|v| *v == 0)
                    }
                    CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR => {
                        record.arguments[2] <= 1
                            && record.arguments[3] <= 1
                            && (record.arguments[2] == 1 || record.arguments[0] == 0)
                            && (record.arguments[3] == 1 || record.arguments[1] == 0)
                            && record.arguments[4..].iter().all(|v| *v == 0)
                    }
                    _ => false,
                }
        }
        CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY => {
            (CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_SCALAR..=CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE)
                .contains(&record.tag)
                && text1.is_empty()
                && record.arguments[2..].iter().all(|v| *v == 0)
                && match record.tag {
                    CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST
                    | CUGEO_GEOMETRY_CUDF_PAIR_SINGLETON_BROADCAST => {
                        matches!(record.arguments[0], x if x == CUGEO_GEOMETRY_CUDF_SIDE_LEFT || x == CUGEO_GEOMETRY_CUDF_SIDE_RIGHT)
                            && record.arguments[1] == 0
                            && text0.is_empty()
                    }
                    CUGEO_GEOMETRY_CUDF_PAIR_EXTERNAL => {
                        record.arguments[0] == 0 && record.arguments[1] == 0 && !text0.is_empty()
                    }
                    CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE => {
                        record.arguments[0] == 0 && record.arguments[1] > 0 && !text0.is_empty()
                    }
                    _ => record.arguments[0] == 0 && record.arguments[1] == 0 && text0.is_empty(),
                }
        }
        CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY => {
            (CUGEO_GEOMETRY_CUDF_ROW_UNIT..=CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE).contains(&record.tag)
                && match record.tag {
                    CUGEO_GEOMETRY_CUDF_ROW_UNIT => {
                        record.arguments[1..].iter().all(|v| *v == 0)
                            && text0.is_empty()
                            && text1.is_empty()
                    }
                    CUGEO_GEOMETRY_CUDF_ROW_PRESERVE | CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE => {
                        record.arguments[1..].iter().all(|v| *v == 0)
                            && text0.is_empty()
                            && text1.is_empty()
                    }
                    CUGEO_GEOMETRY_CUDF_ROW_SOURCE => {
                        record.arguments[1..].iter().all(|v| *v == 0)
                            && !text0.is_empty()
                            && !text1.is_empty()
                    }
                    CUGEO_GEOMETRY_CUDF_ROW_JOIN => {
                        record.arguments[2] <= 1
                            && record.arguments[3..].iter().all(|v| *v == 0)
                            && text0.is_empty()
                            && text1.is_empty()
                    }
                    CUGEO_GEOMETRY_CUDF_ROW_GROUP => {
                        record.arguments[2..].iter().all(|v| *v == 0)
                            && text0.is_empty()
                            && text1.is_empty()
                    }
                    _ => false,
                }
        }
        CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY => {
            record.tag == 1
                && record.arguments[2..].iter().all(|v| *v == 0)
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX => {
            let representable = match record.arguments[0] {
                x if x == CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32 => u64::from(u32::MAX),
                x if x == CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64 => u64::MAX,
                x if x == CUGEO_GEOMETRY_CUDF_INDEX_SIGNED32 => i32::MAX as u64,
                x if x == CUGEO_GEOMETRY_CUDF_INDEX_SIGNED64 => i64::MAX as u64,
                _ => 0,
            };
            (CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT..=CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT)
                .contains(&record.tag)
                && (CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32..=CUGEO_GEOMETRY_CUDF_INDEX_SIGNED64)
                    .contains(&record.arguments[0])
                && record.arguments[3] <= 1
                && record.arguments[4] <= 1
                && record.arguments[5..].iter().all(|v| *v == 0)
                && text0.is_empty()
                && text1.is_empty()
                && record.arguments[1] <= representable
                && (record.arguments[3] == 1 || record.arguments[2] == 0)
                && (record.arguments[3] == 0 || record.arguments[2] <= representable)
                && (record.arguments[3] == 1) == (record.arguments[2] > record.arguments[1])
        }
        CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY => {
            let device = record.arguments[6] & 0xff;
            let pinned = (record.arguments[6] >> 8) & 0xff;
            let output = (record.arguments[6] >> 16) & 0xff;
            (CUGEO_GEOMETRY_CUDF_OP_UNIT..=CUGEO_GEOMETRY_CUDF_OP_WINDOW).contains(&record.tag)
                && (1..=4).contains(&record.arguments[0])
                && (u64::from(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED)
                    ..=u64::from(CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS))
                    .contains(&record.arguments[1])
                && (1..=CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE).contains(&record.arguments[2])
                && (record.arguments[2] == 6 && (1..=4).contains(&record.arguments[3])
                    || record.arguments[2] != 6 && record.arguments[3] == 0)
                && (1..=CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST)
                    .contains(&record.arguments[4])
                && (1..=2).contains(&record.arguments[5])
                && (1..=3).contains(&device)
                && (1..=2).contains(&pinned)
                && (1..=2).contains(&output)
                && record.arguments[6] >> 24 == 0
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN => {
            (CUGEO_GEOMETRY_CUDF_JOIN_INNER..=CUGEO_GEOMETRY_CUDF_JOIN_ANTI).contains(&record.tag)
                && (CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE
                    ..=CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH)
                    .contains(&record.arguments[0])
                && record.arguments[1..].iter().all(|v| *v == 0)
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_COUNT => {
            record.tag == 1
                && matches!(record.arguments[1], 1 | 2)
                && matches!(record.arguments[2], 1 | 2)
                && record.arguments[3] <= 1
                && record.arguments[4] == 1
                && record.arguments[5..].iter().all(|v| *v == 0)
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE => {
            record.tag == 1
                && record.arguments[5] == 1
                && record.arguments[6] == 1
                && record.arguments[7] == 0
                && text0.len() == 64
                && text1.len() == 64
                && text0
                    .iter()
                    .chain(text1)
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
                // PostgreSQL avg(int4/int8/numeric) is numeric division.
                && ((matches!(
                    u32::try_from(record.arguments[1]),
                    Ok(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC | CUGEO_GEOMETRY_CUDF_TYPE_INT32 | CUGEO_GEOMETRY_CUDF_TYPE_INT64)
                ) && record.arguments[2] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC)
                    && record.arguments[3] == 1
                    && record.arguments[4] == 1)
                    || (record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_DURATION)
                        && record.arguments[2] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_DURATION)
                        && record.arguments[3]
                            == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_INTERVAL_MICROSECOND_DIVISION
                        && record.arguments[4]
                            == CUGEO_GEOMETRY_CUDF_AVERAGE_ERROR_BEFORE_MICROSECOND_WRAP)
                    || (record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
                        && record.arguments[2] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
                        && (record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8
                            || record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8)
                        && record.arguments[4]
                            == CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW))
        }
        CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY => {
            record.tag == 1
                && record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                && record.arguments[2] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                && record.arguments[3..=6].iter().all(|value| *value == 1)
                && record.arguments[7] == 0
                && text0.len() == 64
                && text1.len() == 64
                && text0
                    .iter()
                    .chain(text1)
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        }
        CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY => {
            record.tag == 1
                && record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                && record.arguments[2] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                && record.arguments[3..=4].iter().all(|value| *value == 1)
                && record.arguments[5..=7].iter().all(|value| *value == 0)
                && text0.len() == 64
                && text1.len() == 64
                && text0
                    .iter()
                    .chain(text1)
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        }
        CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION => window_record_valid(record, text0, text1),
        CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE => {
            let (argument, result) = (
                u32::try_from(record.arguments[1]).unwrap_or(0),
                u32::try_from(record.arguments[2]).unwrap_or(0),
            );
            let types = match record.tag {
                CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM => {
                    matches!(
                        (argument, result),
                        (
                            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                            CUGEO_GEOMETRY_CUDF_TYPE_INT64
                        ) | (
                            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
                            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                        ) | (
                            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                        ) | (
                            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
                            CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                        ) | (
                            CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
                            CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                        ) | (
                            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                        ) | (
                            CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
                            CUGEO_GEOMETRY_CUDF_TYPE_DURATION
                        )
                    ) && record.arguments[3] == CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP
                }
                CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN | CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX => {
                    argument == result
                        && record.arguments[3] == 0
                        && matches!(
                            argument,
                            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                                | CUGEO_GEOMETRY_CUDF_TYPE_INT32
                                | CUGEO_GEOMETRY_CUDF_TYPE_INT64
                                | CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                                | CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                                | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                                | CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
                                | CUGEO_GEOMETRY_CUDF_TYPE_DURATION
                                | CUGEO_GEOMETRY_CUDF_TYPE_DATE
                                | CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                                | CUGEO_GEOMETRY_CUDF_TYPE_BINARY
                        )
                }
                _ => false,
            };
            types
                && record.arguments[4] == 1
                && record.arguments[5] == 1
                && record.arguments[6] == 0
                && record.arguments[7] == 0
                && text0.len() == 64
                && text1.len() == 64
                && text0
                    .iter()
                    .chain(text1)
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        }
        CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN => {
            record.tag == CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR
                && knn_selection_valid(record)
                && record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                && record.arguments[2] == CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE
                && record.arguments[3] == 1
                && record.arguments[4] == 1
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT => {
            (1..=5).contains(&record.tag)
                && ((record.tag == 5 && matches!(record.arguments[1], 1 | 2))
                    || (record.tag != 5 && record.arguments[1] == 0))
                && record.arguments[2] == 0
                && matches!(record.arguments[3], 1 | 2)
                && matches!(record.arguments[4], 1 | 2)
                && record.arguments[6] <= 1
                && (record.arguments[6] == 1 || record.arguments[7] == 0)
                && ((record.tag == 2 && !text0.is_empty()) || (record.tag != 2 && text0.is_empty()))
                && text1
                    == cugeo_geometry_plan::catalog::Profile::Postgis
                        .digest()
                        .to_string()
                        .as_bytes()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND => match record.tag {
            1 => {
                record.arguments[2..].iter().all(|v| *v == 0)
                    && text0.is_empty()
                    && text1.is_empty()
            }
            2 => {
                matches!(record.arguments[0], 1..=4)
                    && record.arguments[2..].iter().all(|v| *v == 0)
                    && (record.arguments[0] != 4 || record.arguments[1] == 0)
                    && ((record.arguments[0] == 4 && !text0.is_empty())
                        || (record.arguments[0] != 4 && text0.is_empty()))
                    && text1.is_empty()
            }
            101 | 104 | 105 | 106 => {
                record.arguments[1..].iter().all(|v| *v == 0)
                    && !text0.is_empty()
                    && text1.is_empty()
            }
            102 => {
                record.arguments[2..].iter().all(|v| *v == 0)
                    && text0.is_empty()
                    && text1.is_empty()
            }
            103 => {
                record.arguments[2..].iter().all(|v| *v == 0)
                    && !text0.is_empty()
                    && text1.is_empty()
            }
            _ => false,
        },
        CUGEO_GEOMETRY_CUDF_RECORD_RESULT => match record.tag {
            1 => {
                matches!(record.arguments[0], x if x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR) || x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR) || x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION))
                    && record.arguments[1] <= 1
                    && record.arguments[2..].iter().all(|v| *v == 0)
                    && !text0.is_empty()
                    && !text1.is_empty()
            }
            2 => record.arguments.iter().all(|v| *v == 0) && !text0.is_empty() && text1.is_empty(),
            _ => false,
        },
        CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION => {
            (CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE
                ..=CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE)
                .contains(&record.tag)
                && record.arguments.iter().all(|v| *v == 0)
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING => {
            let shape = match record.arguments[0] {
                value if value == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR) => {
                    Some(Shape::Scalar)
                }
                value if value == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR) => {
                    Some(Shape::Vector)
                }
                value if value == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION) => {
                    Some(Shape::Relation)
                }
                _ => None,
            };
            record.tag == 1
                && shape.is_some()
                && record.arguments[1] <= u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
                && record.arguments[6..].iter().all(|value| *value == 0)
                && !text0.is_empty()
                && !text1.is_empty()
                && digest_from_words_le(&record.arguments[2..6])
                    == read_source_contract_digest(shape.expect("checked"), text0, text1)
        }
        CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD => {
            record.tag == 1
                && record.arguments[1] <= u64::from(u32::MAX)
                && record.arguments[2] <= u64::from(u32::MAX)
                && record.arguments[7] <= CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY
                && matches!(
                    record.geometry_family_mask,
                    0 | CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION
                )
                && record.geometry_srid == 0
                && record.geometry_flags == 0
                && digest_from_words_le(&record.arguments[3..7]).bytes != [0; 32]
                && text0.is_empty()
                && text1.is_empty()
        }
        CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT | CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT => {
            let type_digest = digest_from_lower_hex_bytes(text0);
            let structurally_valid = record.tag == 2
                && (u64::from(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)
                    ..=u64::from(CUGEO_GEOMETRY_CUDF_TYPE_DATE))
                    .contains(&record.arguments[1])
                && record.arguments[2] <= 1
                && matches!(record.arguments[3], x if x == u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST) || x == u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA))
                && (u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL)
                    ..=u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB))
                    .contains(&record.arguments[4])
                && logical_type_layout_valid(
                    record.arguments[1] as u32,
                    record.arguments[4] as u32,
                )
                && record.arguments[5] <= u64::from(u32::MAX)
                && record.arguments[6] <= u64::from(u32::MAX)
                && type_digest.is_some_and(|digest| geometry_record_valid(record, digest))
                && text1.is_empty();
            if structurally_valid {
                validate_logical_type_contract(
                    record.arguments[1] as u32,
                    record.arguments[5] as u32 as i32,
                    record.arguments[6] as u32 as i32,
                    record.arguments[7] as u32,
                    (record.arguments[7] >> 32) as u32,
                    type_digest.expect("structurally validated"),
                    record.arguments[2] as u32,
                    false,
                    "semantic value logical type",
                )?;
            }
            structurally_valid
        }
        _ => false,
    };
    if !valid_tag {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "semantic record enum",
        ));
    }
    Ok(())
}

pub(super) fn validate_boundary_semantics(
    boundary: &CugeoGeometryCudfProgramBoundary,
    records: &[CugeoGeometryCudfSemanticRecord],
) -> Result<(), CAbiError> {
    if records
        .first()
        .is_none_or(|record| record.kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "boundary domain record",
        ));
    }
    let domain = &records[0];
    match boundary.domain_kind {
        CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR => {
            let expected_records = if domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR {
                2
            } else {
                1
            };
            if boundary.domain0 != 0
                || boundary.domain1 != 0
                || boundary.domain2 != 0
                || boundary.field_count != 0
                || records.len() != expected_records
                || !matches!(
                    domain.tag,
                    CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR
                        | CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS
                        | CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS
                        | CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR
                )
                || (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR)
                    != (records
                        .get(1)
                        .is_some_and(|r| r.kind == CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY))
                || (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR
                    && !pair_domain_policy_is_valid(domain, &records[1]))
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "scalar evaluation domain",
                ));
            }
        }
        CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS => {
            if domain.tag != CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS
                || domain.arguments[0] != boundary.domain0
                || boundary.domain1 != 0
                || boundary.domain2 != 0
                || records
                    .get(1)
                    .is_none_or(|record| record.kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY)
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "relation row identity",
                ));
            }
            let identity = &records[1];
            let key_count = if identity.tag == CUGEO_GEOMETRY_CUDF_ROW_GROUP {
                identity.arguments[1] as usize
            } else {
                0
            };
            if records.len() != 2 + key_count
                || records[2..].iter().enumerate().any(|(i, r)| {
                    r.kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY
                        || r.arguments[0] != i as u64
                })
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "row identity keys",
                ));
            }
        }
        CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS => {
            if records.len() != 3
                || domain.tag != CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS
                || domain.arguments[..3] != [boundary.domain0, boundary.domain1, boundary.domain2]
                || records[1].kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX
                || records[1].tag != CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT
                || records[2].kind != CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX
                || records[2].tag != CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "join-pair domain",
                ));
            }
        }
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "boundary domain",
            ))
        }
    }
    Ok(())
}

pub(super) fn pair_domain_policy_is_valid(
    domain: &CugeoGeometryCudfSemanticRecord,
    policy: &CugeoGeometryCudfSemanticRecord,
) -> bool {
    let left = domain.arguments[2] == 1;
    let right = domain.arguments[3] == 1;
    match policy.tag {
        CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_SCALAR => !left && !right,
        CUGEO_GEOMETRY_CUDF_PAIR_POSITIONAL | CUGEO_GEOMETRY_CUDF_PAIR_SINGLETON_BROADCAST => {
            left && right
        }
        CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST => match policy.arguments[0] {
            CUGEO_GEOMETRY_CUDF_SIDE_LEFT => !left && right,
            CUGEO_GEOMETRY_CUDF_SIDE_RIGHT => left && !right,
            _ => false,
        },
        CUGEO_GEOMETRY_CUDF_PAIR_EXTERNAL | CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE => left && right,
        _ => false,
    }
}

pub(super) fn validate_operation_records(
    operation: &CugeoGeometryCudfProgramOperation,
    operation_name: &[u8],
    operation_detail: &[u8],
    records: &[CugeoGeometryCudfSemanticRecord],
    text0: &[&[u8]],
    text1: &[&[u8]],
    references: &[CugeoGeometryCudfProgramReference],
) -> Result<(), CAbiError> {
    let Some(capability) = records.first() else {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "operation capability record",
        ));
    };
    if capability.kind != CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY
        || capability.tag != operation.operation_kind
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "operation capability record",
        ));
    }
    if !(1..=4).contains(&capability.arguments[0])
        || !(u64::from(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED)
            ..=u64::from(CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS))
            .contains(&capability.arguments[1])
        || !(1..=CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE).contains(&capability.arguments[2])
        || !(1..=CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST)
            .contains(&capability.arguments[4])
        || !(1..=2).contains(&capability.arguments[5])
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "capability common contract",
        ));
    }
    if !capability_cross_contract_is_valid(operation, capability) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "capability behavior contract",
        ));
    }
    if ((capability.arguments[6] >> 16) & 0xff)
        != if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT {
            1
        } else {
            2
        }
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "capability output ownership",
        ));
    }
    let inputs = (capability.arguments[7] >> 32) as usize;
    let outputs = capability.arguments[7] as u32 as usize;
    if records.len() < 1 + inputs + outputs {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "capability values",
        ));
    }
    if records[1..1 + inputs].iter().enumerate().any(|(i, r)| {
        r.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT || r.arguments[0] != i as u64
    }) || records[1 + inputs..1 + inputs + outputs]
        .iter()
        .enumerate()
        .any(|(i, r)| {
            r.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT || r.arguments[0] != i as u64
        })
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "capability value order",
        ));
    }
    let value_shape_valid = match operation.operation_kind {
        CUGEO_GEOMETRY_CUDF_OP_UNIT => inputs == 0 && outputs == 0,
        CUGEO_GEOMETRY_CUDF_OP_READ => inputs == 0,
        CUGEO_GEOMETRY_CUDF_OP_PROJECT => inputs as u64 == operation.input1,
        CUGEO_GEOMETRY_CUDF_OP_FIELD => inputs == 1 && outputs == 1,
        CUGEO_GEOMETRY_CUDF_OP_LITERAL | CUGEO_GEOMETRY_CUDF_OP_PARAMETER => {
            inputs == 0 && outputs == 1
        }
        CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL => inputs as u64 == operation.input0 && outputs == 1,
        CUGEO_GEOMETRY_CUDF_OP_FILTER => {
            inputs >= 1
                && records[inputs].arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)
        }
        CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN => {
            inputs >= 1
                && records[inputs].arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)
        }
        CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN => {
            inputs == outputs + 2
                && references.len() == 2
                && records[1 + outputs].arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                && records[2 + outputs].arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
        }
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE => {
            inputs
                == references
                    .iter()
                    .filter(|reference| reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE)
                    .count()
                && outputs as u64 == operation.input1 + operation.input2
        }
        CUGEO_GEOMETRY_CUDF_OP_SORT | CUGEO_GEOMETRY_CUDF_OP_TOP_K => {
            references.len() as u64 == operation.input1
                && inputs == outputs + references.len()
                && outputs > 0
        }
        CUGEO_GEOMETRY_CUDF_OP_LIMIT => inputs == outputs,
        CUGEO_GEOMETRY_CUDF_OP_SCALARIZE => inputs == 1 && outputs == 1,
        CUGEO_GEOMETRY_CUDF_OP_WINDOW => outputs > 0,
        CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION => inputs == 0 && outputs == 0,
        CUGEO_GEOMETRY_CUDF_OP_RESULT
            if operation.input0 == u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION) =>
        {
            inputs == outputs
        }
        CUGEO_GEOMETRY_CUDF_OP_RESULT => inputs == 1 && outputs == 1,
        _ => false,
    };
    if !value_shape_valid {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "capability value shape",
        ));
    }
    if matches!(
        operation.operation_kind,
        CUGEO_GEOMETRY_CUDF_OP_LITERAL
            | CUGEO_GEOMETRY_CUDF_OP_PARAMETER
            | CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
    ) && !operation_value_contract_equal(operation, &records[1 + inputs])
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "expression output type",
        ));
    }
    if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
        && operation_name == b"spatial:to_geography"
    {
        let source = &records[1];
        let result = &records[1 + inputs];
        let srid = if source.geometry_flags & 2 != 0 {
            0
        } else if source.geometry_srid == 0 {
            4326
        } else {
            source.geometry_srid
        };
        if source.geometry_family_mask != result.geometry_family_mask
            || source.geometry_flags != result.geometry_flags
            || result.geometry_srid != srid
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "geography construction facts",
            ));
        }
    }
    if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_AGGREGATE {
        let input_values = &records[1..1 + inputs];
        let output_values = &records[1 + inputs..1 + inputs + outputs];
        let key_count = operation.input1 as usize;
        let aggregate_records = &records[1 + inputs + outputs..];
        if input_values[..key_count]
            .iter()
            .zip(&output_values[..key_count])
            .any(|(input, output)| !value_contract_equal(input, output))
            || output_values[key_count..].len() != aggregate_records.len()
            || output_values[key_count..]
                .iter()
                .zip(aggregate_records)
                .any(|(output, aggregate)| match aggregate.kind {
                    CUGEO_GEOMETRY_CUDF_RECORD_COUNT => {
                        output.arguments[1] != u64::from(CUGEO_GEOMETRY_CUDF_TYPE_INT64)
                            || output.arguments[2] != 0
                    }
                    CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE
                    | CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE => {
                        output.arguments[1] != aggregate.arguments[2] || output.arguments[2] != 1
                    }
                    CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY
                    | CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY => {
                        output.arguments[1] != u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                            || output.arguments[2] != 1
                    }
                    _ => true,
                })
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "aggregate value layout",
            ));
        }
    }
    let tail_start = 1 + inputs + outputs;
    let tail = &records[tail_start..];
    let tail_text0 = &text0[tail_start..];
    let tail_text1 = &text1[tail_start..];
    let valid = match operation.operation_kind {
        CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL => {
            tail.is_empty()
                && validate_call_value_types(
                    operation_name,
                    operation_detail,
                    &records[1..1 + inputs],
                    operation,
                )
                && scalar_call_null_contract_is_valid(operation_name, capability.arguments[4])
        }
        CUGEO_GEOMETRY_CUDF_OP_READ => tail.first().is_some_and(|header| {
            header.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING
                && header.tag == 1
                && usize::try_from(header.arguments[1])
                    .ok()
                    .and_then(|count| count.checked_add(1))
                    == Some(tail.len())
                && tail[1..].iter().enumerate().all(|(ordinal, field)| {
                    field.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD
                        && field.tag == 1
                        && field.arguments[0] == ordinal as u64
                })
        }),
        CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN => {
            let expected_extension = match tail.first().map(|record| record.tag) {
                Some(CUGEO_GEOMETRY_CUDF_JOIN_LEFT) => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_RIGHT,
                Some(CUGEO_GEOMETRY_CUDF_JOIN_RIGHT) => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_LEFT,
                Some(CUGEO_GEOMETRY_CUDF_JOIN_FULL) => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH,
                Some(_) => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE,
                None => 0,
            };
            tail.len() == 1
                && tail[0].kind == CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN
                && (CUGEO_GEOMETRY_CUDF_JOIN_INNER..=CUGEO_GEOMETRY_CUDF_JOIN_ANTI)
                    .contains(&tail[0].tag)
                && tail[0].arguments[0] == expected_extension
                && capability.arguments[3] == tail[0].arguments[0]
        }
        CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN => {
            tail.len() == 1
                && tail[0].kind == CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN
                && tail[0].tag == CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR
                && knn_selection_valid(&tail[0])
                && (tail[0].arguments[5] != u64::from(CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM)
                    || capability.arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY)
                && tail[0].arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                && tail[0].arguments[2] == CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE
                && tail[0].arguments[3] == 1
                && tail[0].arguments[4] == 1
                && capability.arguments[3] == CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE
        }
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE => {
            let input_values = &records[1..1 + inputs];
            let aggregate_reference_count = references
                .iter()
                .filter(|reference| reference.kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE)
                .count();
            let mut aggregate_input = operation.input1 as usize;
            let records_valid = tail
                .iter()
                .zip(
                    references
                        .iter()
                        .filter(|reference| reference.kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE),
                )
                .enumerate()
                .all(|(ordinal, (record, reference))| {
                    let valid = record.arguments[0] == ordinal as u64
                        && ((record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT
                            && matches!(record.arguments[1], 1 | 2)
                            && matches!(record.arguments[2], 1 | 2)
                            && record.arguments[3] == 0
                            && record.arguments[4] == 1
                            && record.arguments[1] == reference.auxiliary
                            && (record.arguments[1] == 1 || record.arguments[2] == 1))
                            || (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE
                                && reference.auxiliary
                                    == u64::from(CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE)
                                && input_values.get(aggregate_input).is_some_and(|input| {
                                    input.arguments[1] == record.arguments[1]
                                        && tail_text0[ordinal] == text0[1 + aggregate_input]
                                        && tail_text1[ordinal]
                                            == text0
                                                [1 + inputs + operation.input1 as usize + ordinal]
                                }))
                            || (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE
                                && reference.auxiliary == u64::from(record.tag)
                                && input_values.get(aggregate_input).is_some_and(|input| {
                                    input.arguments[1] == record.arguments[1]
                                        && tail_text0[ordinal] == text0[1 + aggregate_input]
                                        && tail_text1[ordinal]
                                            == text0
                                                [1 + inputs + operation.input1 as usize + ordinal]
                                }))
                            || (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY
                                && reference.auxiliary
                                    == u64::from(CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY)
                                && record.arguments[1]
                                    == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                                && record.arguments[2]
                                    == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                                && input_values.get(aggregate_input).is_some_and(|input| {
                                    input.arguments[1] == record.arguments[1]
                                        && tail_text0[ordinal] == text0[1 + aggregate_input]
                                        && tail_text1[ordinal]
                                            == text0
                                                [1 + inputs + operation.input1 as usize + ordinal]
                                }))
                            || (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY
                                && reference.auxiliary
                                    == u64::from(CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY)
                                && record.arguments[1]
                                    == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                                && record.arguments[2]
                                    == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                                && input_values.get(aggregate_input).is_some_and(|input| {
                                    input.arguments[1] == record.arguments[1]
                                        && tail_text0[ordinal] == text0[1 + aggregate_input]
                                        && tail_text1[ordinal]
                                            == text0
                                                [1 + inputs + operation.input1 as usize + ordinal]
                                })));
                    if record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE
                        || record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE
                        || record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY
                        || record.kind == CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY
                        || (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT
                            && record.arguments[1] == 2)
                    {
                        aggregate_input += 1;
                    }
                    valid
                });
            tail.len() as u64 == operation.input2
                && (!tail.is_empty() || operation.input1 > 0)
                && tail.len() == aggregate_reference_count
                && records_valid
                && aggregate_input == input_values.len()
        }
        CUGEO_GEOMETRY_CUDF_OP_WINDOW => window_tail_valid(
            operation,
            references,
            &records[1..1 + inputs],
            &records[1 + inputs..1 + inputs + outputs],
            tail,
        ),
        CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION => {
            validate_requirement_record_tail(tail, tail_text0, tail_text1, references)
                && tail
                    .iter()
                    .find(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN)
                    .is_some_and(|domain| capability.arguments[0] == u64::from(domain.tag))
        }
        CUGEO_GEOMETRY_CUDF_OP_RESULT => validate_result_record_tail(
            operation,
            tail,
            tail_text0,
            tail_text1,
            capability,
            &records[1..1 + inputs],
            &records[1 + inputs..1 + inputs + outputs],
        ),
        _ => tail.is_empty(),
    };
    if !valid {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "opcode semantic payload",
        ));
    }
    Ok(())
}

fn knn_selection_valid(record: &CugeoGeometryCudfSemanticRecord) -> bool {
    let a = &record.arguments;
    match a[5] as u32 {
        CUGEO_GEOMETRY_CUDF_KNN_FIXED_K => {
            a[5] == u64::from(CUGEO_GEOMETRY_CUDF_KNN_FIXED_K)
                && (1..=i32::MAX as u64).contains(&a[0])
                && a[6] == 0
                && a[7] == 0
        }
        CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM => {
            a[0] == 0
                && a[5] == u64::from(CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM)
                && match a[6] {
                    0 => a[7] == 0,
                    1 => f64::from_bits(a[7]).is_finite() && f64::from_bits(a[7]) > 0.0,
                    _ => false,
                }
        }
        _ => false,
    }
}
