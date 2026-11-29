// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn hash_bytes(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

pub(super) struct OperationSemantic {
    pub(super) kind: u32,
    pub(super) logical_type: u32,
    pub(super) decimal_precision: i32,
    pub(super) decimal_scale: i32,
    pub(super) time_unit: u32,
    pub(super) timestamp_adjusted_to_utc: u32,
    pub(super) type_digest: CugeoGeometryCudfDigest256,
    pub(super) nullable: u32,
    pub(super) valid: u32,
    pub(super) bits: u64,
    pub(super) name: Vec<u8>,
    pub(super) detail: Vec<u8>,
    pub(super) digest: CugeoGeometryCudfDigest256,
}

#[derive(Clone, Copy)]
pub(crate) struct LogicalTypeMetadata {
    pub(crate) logical_type: u32,
    pub(crate) decimal_precision: i32,
    pub(crate) decimal_scale: i32,
    pub(crate) time_unit: u32,
    pub(crate) timestamp_adjusted_to_utc: u32,
    pub(crate) type_digest: CugeoGeometryCudfDigest256,
}

impl LogicalTypeMetadata {
    pub(super) const EMPTY: Self = Self {
        logical_type: 0,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
    };
}

pub(crate) fn logical_type_metadata(value: &ValueType) -> Result<LogicalTypeMetadata, CAbiError> {
    let (decimal_precision, decimal_scale) = match &value.data {
        DataType::Decimal { precision, scale } => (i32::from(*precision), i32::from(*scale)),
        _ => (0, 0),
    };
    let time_unit = match &value.data {
        DataType::Timestamp { unit } | DataType::Duration { unit } => match unit {
            cugeo_geometry_plan::TimeUnit::Millisecond => CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
            cugeo_geometry_plan::TimeUnit::Microsecond => CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
        },
        _ => CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
    };
    let timestamp_adjusted_to_utc = match &value.data {
        // Canonical Timestamp is PostgreSQL timestamp without time zone.
        DataType::Timestamp { .. } => CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
        _ => CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
    };
    Ok(LogicalTypeMetadata {
        logical_type: program_logical_type(&value.data),
        decimal_precision,
        decimal_scale,
        time_unit,
        timestamp_adjusted_to_utc,
        type_digest: value_type_digest(value)?,
    })
}

#[derive(Default)]
pub(super) struct SemanticBuilder {
    pub(super) records: Vec<CugeoGeometryCudfSemanticRecord>,
    pub(super) text0: Vec<Vec<u8>>,
    pub(super) text1: Vec<Vec<u8>>,
}

impl SemanticBuilder {
    pub(super) fn push(
        &mut self,
        kind: u32,
        tag: u32,
        arguments: [u64; 8],
        text0: &[u8],
        text1: &[u8],
    ) {
        self.text0.push(text0.to_vec());
        self.text1.push(text1.to_vec());
        self.records.push(CugeoGeometryCudfSemanticRecord {
            kind,
            tag,
            flags: 0,
            arguments,
            text0: CugeoGeometryCudfBytes {
                data: ptr::null(),
                size: text0.len() as u64,
            },
            text1: CugeoGeometryCudfBytes {
                data: ptr::null(),
                size: text1.len() as u64,
            },
            ..CugeoGeometryCudfSemanticRecord::new()
        });
    }
}

fn side_code(side: cugeo_geometry_plan::Side) -> u64 {
    match side {
        cugeo_geometry_plan::Side::Left => CUGEO_GEOMETRY_CUDF_SIDE_LEFT,
        cugeo_geometry_plan::Side::Right => CUGEO_GEOMETRY_CUDF_SIDE_RIGHT,
    }
}

pub(super) fn append_evaluation_domain(
    domain: &cugeo_geometry_plan::EvaluationDomain,
    out: &mut SemanticBuilder,
) {
    use cugeo_geometry_plan::{EvaluationDomain, PairPolicy};
    let mut args = [0; 8];
    match domain {
        EvaluationDomain::Scalar => out.push(
            CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
            CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR,
            args,
            &[],
            &[],
        ),
        EvaluationDomain::Rows { relation } => {
            args[0] = u64::from(relation.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                args,
                &[],
                &[],
            );
        }
        EvaluationDomain::JoinPairs { join, left, right } => {
            args[0] = u64::from(join.0);
            args[1] = u64::from(left.0);
            args[2] = u64::from(right.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
                args,
                &[],
                &[],
            );
        }
        EvaluationDomain::Pair {
            left,
            right,
            policy,
        } => {
            args[0] = left.map_or(0, |id| u64::from(id.0));
            args[1] = right.map_or(0, |id| u64::from(id.0));
            args[2] = u64::from(left.is_some());
            args[3] = u64::from(right.is_some());
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR,
                args,
                &[],
                &[],
            );
            let (tag, side, version, text) = match policy {
                PairPolicy::ScalarScalar => (CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_SCALAR, 0, 0, &[][..]),
                PairPolicy::Positional => (CUGEO_GEOMETRY_CUDF_PAIR_POSITIONAL, 0, 0, &[][..]),
                PairPolicy::ScalarBroadcast { scalar } => (
                    CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST,
                    side_code(*scalar),
                    0,
                    &[][..],
                ),
                PairPolicy::SingletonBroadcast { singleton } => (
                    CUGEO_GEOMETRY_CUDF_PAIR_SINGLETON_BROADCAST,
                    side_code(*singleton),
                    0,
                    &[][..],
                ),
                PairPolicy::External { pairing } => {
                    (CUGEO_GEOMETRY_CUDF_PAIR_EXTERNAL, 0, 0, pairing.as_bytes())
                }
                PairPolicy::Declarative { policy, version } => (
                    CUGEO_GEOMETRY_CUDF_PAIR_DECLARATIVE,
                    0,
                    u64::from(*version),
                    policy.as_bytes(),
                ),
            };
            let mut policy_args = [0; 8];
            policy_args[0] = side;
            policy_args[1] = version;
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY,
                tag,
                policy_args,
                text,
                &[],
            );
        }
    }
}

fn append_row_identity(identity: &cugeo_geometry_plan::RowIdentity, out: &mut SemanticBuilder) {
    use cugeo_geometry_plan::RowIdentity;
    let mut args = [0; 8];
    match identity {
        RowIdentity::Unit { occurrence } => {
            args[0] = u64::from(occurrence.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_UNIT,
                args,
                &[],
                &[],
            );
        }
        RowIdentity::Source {
            input,
            domain,
            occurrence,
        } => {
            args[0] = u64::from(occurrence.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_SOURCE,
                args,
                input.as_bytes(),
                domain.as_bytes(),
            );
        }
        RowIdentity::Preserve { input } => {
            args[0] = u64::from(input.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_PRESERVE,
                args,
                &[],
                &[],
            );
        }
        RowIdentity::Join {
            left,
            right,
            null_extended,
        } => {
            args[0] = u64::from(left.0);
            args[1] = u64::from(right.0);
            args[2] = u64::from(*null_extended);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_JOIN,
                args,
                &[],
                &[],
            );
        }
        RowIdentity::Group { input, keys } => {
            args[0] = u64::from(input.0);
            args[1] = keys.len() as u64;
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_GROUP,
                args,
                &[],
                &[],
            );
            for (ordinal, key) in keys.iter().enumerate() {
                let mut key_args = [0; 8];
                key_args[0] = ordinal as u64;
                key_args[1] = u64::from(key.0);
                out.push(
                    CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY_KEY,
                    1,
                    key_args,
                    &[],
                    &[],
                );
            }
        }
        RowIdentity::Scalarize { input } => {
            args[0] = u64::from(input.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE,
                args,
                &[],
                &[],
            );
        }
    }
}

fn row_index_type_code(index: crate::planning::physical::ir::RowIndexType) -> u64 {
    use crate::planning::physical::ir::RowIndexType;
    match index {
        RowIndexType::Unsigned32 => CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32,
        RowIndexType::Unsigned64 => CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64,
        RowIndexType::Signed32 => CUGEO_GEOMETRY_CUDF_INDEX_SIGNED32,
        RowIndexType::Signed64 => CUGEO_GEOMETRY_CUDF_INDEX_SIGNED64,
    }
}

fn append_row_index(
    role: u32,
    index: crate::planning::physical::ir::RowIndexContract,
    out: &mut SemanticBuilder,
) {
    let mut args = [0; 8];
    args[0] = row_index_type_code(index.index_type);
    args[1] = index.maximum_inclusive;
    args[2] = index.missing_sentinel.unwrap_or(0);
    args[3] = u64::from(index.missing_sentinel.is_some());
    args[4] = u64::from(index.checked_conversion);
    out.push(CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX, role, args, &[], &[]);
}

pub(super) fn append_boundary_semantics(
    domain: &BoundaryDomain,
    out: &mut SemanticBuilder,
) -> Result<(), CAbiError> {
    match domain {
        BoundaryDomain::Scalar { domain } => append_evaluation_domain(domain, out),
        BoundaryDomain::RelationRows {
            relation,
            row_identity,
        } => {
            let mut args = [0; 8];
            args[0] = u64::from(relation.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                args,
                &[],
                &[],
            );
            append_row_identity(row_identity, out);
        }
        BoundaryDomain::JoinPairs {
            join,
            left,
            right,
            left_index,
            right_index,
        } => {
            let mut args = [0; 8];
            args[0] = u64::from(join.0);
            args[1] = u64::from(left.0);
            args[2] = u64::from(right.0);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
                args,
                &[],
                &[],
            );
            append_row_index(CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT, *left_index, out);
            append_row_index(CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT, *right_index, out);
        }
    }
    Ok(())
}

fn read_shape_code(shape: Shape) -> u64 {
    u64::from(match shape {
        Shape::Scalar => CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR,
        Shape::Vector => CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR,
        Shape::Relation => CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
    })
}

fn digest_words_le(digest: CugeoGeometryCudfDigest256) -> [u64; 4] {
    std::array::from_fn(|word| {
        u64::from_le_bytes(
            digest.bytes[word * 8..word * 8 + 8]
                .try_into()
                .expect("fixed digest word"),
        )
    })
}

pub(super) fn digest_from_words_le(words: &[u64]) -> CugeoGeometryCudfDigest256 {
    debug_assert_eq!(words.len(), 4);
    let mut bytes = [0; 32];
    for (index, word) in words.iter().enumerate() {
        bytes[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
    }
    CugeoGeometryCudfDigest256 { bytes }
}

pub(super) fn read_source_contract_digest(
    shape: Shape,
    input: &[u8],
    row_domain: &[u8],
) -> CugeoGeometryCudfDigest256 {
    let mut hash = Sha256::new();
    hash.update(b"spatial-execution/read-source-contract\0");
    hash.update(read_shape_code(shape).to_le_bytes());
    hash_bytes(&mut hash, input);
    hash_bytes(&mut hash, row_domain);
    CugeoGeometryCudfDigest256 {
        bytes: hash.finalize().into(),
    }
}

fn inverse_read_properties(
    value_type: &mut ValueType,
    output_to_source: &BTreeMap<cugeo_geometry_plan::FieldId, cugeo_geometry_plan::FieldId>,
) -> Result<(), CAbiError> {
    if let DataType::Geometry(geometry) | DataType::Geography(geometry) = &mut value_type.data {
        for property in &mut geometry.properties {
            if let PropertyState::PerValue(field) = &mut property.value {
                *field = *output_to_source.get(field).ok_or_else(|| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "Read property inverse mapping",
                    )
                })?;
            }
        }
    }
    Ok(())
}

pub(super) fn append_read_binding(
    relation_id: cugeo_geometry_plan::RelationId,
    plan: &CanonicalPlan,
    out: &mut SemanticBuilder,
) -> Result<(), CAbiError> {
    let relation = plan
        .graph()
        .relations
        .iter()
        .find(|candidate| candidate.id == relation_id)
        .ok_or_else(|| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "Read relation",
            )
        })?;
    append_read_relation_binding(relation_id, relation, out)
}

pub(super) fn append_read_relation_binding(
    relation_id: cugeo_geometry_plan::RelationId,
    relation: &BoundRelation,
    out: &mut SemanticBuilder,
) -> Result<(), CAbiError> {
    let BoundRelationKind::Read { input, .. } = &relation.kind else {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "Read relation kind",
        ));
    };
    let cugeo_geometry_plan::RowIdentity::Source {
        input: row_input,
        domain,
        occurrence,
    } = &relation.row_identity
    else {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "Read row identity",
        ));
    };
    if row_input != input || *occurrence != relation_id {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "Read row identity echo",
        ));
    }

    let mut output_to_source = BTreeMap::new();
    let mut source_ids = BTreeSet::new();
    for field in &relation.fields {
        let FieldLineage::Input {
            input: lineage_input,
            field: source,
        } = &field.lineage
        else {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "Read field lineage",
            ));
        };
        if lineage_input != input
            || !source_ids.insert(*source)
            || output_to_source.insert(field.field.id, *source).is_some()
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "Read field one-to-one mapping",
            ));
        }
    }

    let source_contract =
        read_source_contract_digest(relation.shape, input.as_bytes(), domain.as_bytes());
    let source_words = digest_words_le(source_contract);
    let mut header = [0; 8];
    header[0] = read_shape_code(relation.shape);
    header[1] = relation.fields.len() as u64;
    header[2..6].copy_from_slice(&source_words);
    out.push(
        CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING,
        1,
        header,
        input.as_bytes(),
        domain.as_bytes(),
    );

    for (ordinal, field) in relation.fields.iter().enumerate() {
        let source = output_to_source[&field.field.id];
        let mut source_type = field.field.value_type.clone();
        inverse_read_properties(&mut source_type, &output_to_source)?;
        let digest = serialized_digest("spatial-execution/value-type", &source_type)?;
        let words = digest_words_le(digest);
        let mut arguments = [0; 8];
        arguments[0] = ordinal as u64;
        arguments[1] = u64::from(source.0);
        arguments[2] = u64::from(field.field.id.0);
        arguments[3..7].copy_from_slice(&words);
        out.push(
            CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD,
            1,
            arguments,
            &[],
            &[],
        );
    }
    Ok(())
}
