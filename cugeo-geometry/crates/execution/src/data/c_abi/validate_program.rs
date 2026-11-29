// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub struct CugeoGeometryCudfProgramMetadata<'a> {
    pub stages: &'a [CugeoGeometryCudfProgramStage],
    pub stage_inputs: &'a [u32],
    pub boundaries: &'a [CugeoGeometryCudfProgramBoundary],
    pub fields: &'a [CugeoGeometryCudfProgramField],
    pub field_names: &'a [&'a [u8]],
    pub operations: &'a [CugeoGeometryCudfProgramOperation],
    pub references: &'a [CugeoGeometryCudfProgramReference],
    pub semantic_names: &'a [&'a [u8]],
    pub semantic_details: &'a [&'a [u8]],
    pub semantics: &'a [CugeoGeometryCudfSemanticRecord],
    pub semantic_text0: &'a [&'a [u8]],
    pub semantic_text1: &'a [&'a [u8]],
    pub demands: &'a [CugeoGeometryCudfStageDemand],
}

/// # Errors
/// Returns a typed `CAbiError` for invalid ABI size/reserved fields, invalid
/// metadata values, inconsistent extents or identities, or exceeded metadata limits.
/// Validation reads the supplied metadata, without acquiring data ownership.
pub fn validate_program_metadata(
    desc: &CugeoGeometryCudfProgramDesc,
    metadata: CugeoGeometryCudfProgramMetadata<'_>,
) -> Result<(), CAbiError> {
    let CugeoGeometryCudfProgramMetadata {
        stages,
        stage_inputs,
        boundaries,
        fields,
        field_names,
        operations,
        references,
        semantic_names,
        semantic_details,
        semantics,
        semantic_text0,
        semantic_text1,
        demands,
    } = metadata;
    validate_header(
        desc.struct_size,
        size_of::<CugeoGeometryCudfProgramDesc>(),
        "program",
    )?;
    validate_reserved(&desc.reserved, "program")?;
    if desc.contract_digest != *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ContractMismatch,
            "program contract digest",
        ));
    }
    if desc.stage_count == 0
        || desc.stage_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.stage_input_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.boundary_count != desc.stage_count
        || desc.field_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.operation_count == 0
        || desc.operation_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.reference_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.semantic_count == 0
        || desc.semantic_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
        || desc.demand_count > u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            "program record count",
        ));
    }
    validate_array(desc.stages, desc.stage_count, stages, "program stages")?;
    validate_array(
        desc.stage_inputs,
        desc.stage_input_count,
        stage_inputs,
        "program stage inputs",
    )?;
    validate_array(
        desc.boundaries,
        desc.boundary_count,
        boundaries,
        "program boundaries",
    )?;
    validate_array(desc.fields, desc.field_count, fields, "program fields")?;
    validate_array(
        desc.operations,
        desc.operation_count,
        operations,
        "program operations",
    )?;
    if semantic_names.len() != operations.len() || semantic_details.len() != operations.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "program semantic spans",
        ));
    }
    if field_names.len() != fields.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "program field names",
        ));
    }
    validate_array(
        desc.references,
        desc.reference_count,
        references,
        "program references",
    )?;
    validate_array(
        desc.semantics,
        desc.semantic_count,
        semantics,
        "program semantics",
    )?;
    validate_array(desc.demands, desc.demand_count, demands, "program demands")?;
    if semantic_text0.len() != semantics.len() || semantic_text1.len() != semantics.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "semantic text spans",
        ));
    }
    for (digest, subject) in [
        (desc.canonical_plan_digest, "canonical plan digest"),
        (desc.declaration_digest, "declaration digest"),
        (desc.physical_program_seal, "physical program seal"),
        (desc.result_contract_digest, "result contract digest"),
        (desc.required_backend_digest, "required backend digest"),
    ] {
        validate_digest(digest, subject)?;
    }
    let mut text_bytes = 0usize;
    for ((record, text0), text1) in semantics.iter().zip(semantic_text0).zip(semantic_text1) {
        validate_semantic_record_metadata(record, text0, text1)?;
        add_program_text(&mut text_bytes, text0.len(), "program text")?;
        add_program_text(&mut text_bytes, text1.len(), "program text")?;
    }
    for name in field_names {
        add_program_text(&mut text_bytes, name.len(), "program text")?;
    }
    for (name, detail) in semantic_names.iter().zip(semantic_details) {
        add_program_text(&mut text_bytes, name.len(), "program text")?;
        add_program_text(&mut text_bytes, detail.len(), "program text")?;
    }

    let boundary_ids = boundaries
        .iter()
        .map(|boundary| boundary.boundary_id)
        .collect::<BTreeSet<_>>();
    let mut input_cursor = 0u64;
    let mut operation_cursor = 0u64;
    let mut semantic_cursor = 0u64;
    let mut demand_cursor = 0u64;
    let mut prior_boundaries = BTreeSet::new();
    for (expected_stage, stage) in stages.iter().enumerate() {
        validate_header(
            stage.struct_size,
            size_of::<CugeoGeometryCudfProgramStage>(),
            "program stage",
        )?;
        validate_stage_implementation(stage, expected_stage + 1 == stages.len())?;
        if stage.stage_id as usize != expected_stage
            || stage.input_offset != input_cursor
            || stage.operation_offset != operation_cursor
            || stage.operation_count == 0
            || stage.operation_count > desc.operation_count - operation_cursor
            || stage.output_boundary_id != stage.stage_id
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "program stage partition",
            ));
        }
        let result_stage = stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
        if result_stage && stage.operation_count != 1 {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "result stage operation count",
            ));
        }
        // Both cursors stay within their descriptor counts, so neither
        // subtraction nor addition can wrap.
        if stage.input_count > desc.stage_input_count - input_cursor {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "program stage range",
            ));
        }
        if stage.demand_offset != demand_cursor {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "program stage demand partition",
            ));
        }
        if stage.demand_count > desc.demand_count - demand_cursor {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "program stage demand range",
            ));
        }
        demand_cursor += stage.demand_count;
        input_cursor += stage.input_count;
        operation_cursor += stage.operation_count;
        let inputs = &stage_inputs[stage.input_offset as usize..input_cursor as usize];
        let unique_inputs = inputs.iter().copied().collect::<BTreeSet<_>>();
        if unique_inputs.len() != inputs.len()
            || inputs.iter().any(|input| !prior_boundaries.contains(input))
            || !prior_boundaries.insert(stage.output_boundary_id)
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "program stage topology",
            ));
        }
        let run = &operations[stage.operation_offset as usize..operation_cursor as usize];
        for (position, operation) in run.iter().enumerate() {
            if operation.stage_id != stage.stage_id
                || operation.operation_index as usize != position
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "operation stage binding",
                ));
            }
            if result_stage && operation.operation_kind != CUGEO_GEOMETRY_CUDF_OP_RESULT {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "result stage operation kind",
                ));
            }
        }
        let boundary = &boundaries[stage.stage_id as usize];
        if boundary.boundary_id != stage.stage_id || boundary.semantic_offset != semantic_cursor {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "canonical boundary semantic partition",
            ));
        }
        // Native checks each record range as it is reached, so a range
        // overrun is LENGTH_MISMATCH before any later partition mismatch.
        if boundary.semantic_count == 0
            || boundary.semantic_count > desc.semantic_count - semantic_cursor
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "boundary semantic range",
            ));
        }
        semantic_cursor += boundary.semantic_count;
        for operation in run {
            if operation.semantic_offset != semantic_cursor || operation.semantic_count == 0 {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "canonical operation semantic partition",
                ));
            }
            if operation.semantic_count > desc.semantic_count - semantic_cursor {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::LengthMismatch,
                    "operation semantic range",
                ));
            }
            semantic_cursor += operation.semantic_count;
        }
    }
    if input_cursor != desc.stage_input_count
        || demand_cursor != desc.demand_count
        || operation_cursor != desc.operation_count
        || semantic_cursor != desc.semantic_count
        || stage_inputs.iter().any(|id| !boundary_ids.contains(id))
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "program stage coverage",
        ));
    }
    // Native binds each term to the stage graph (program_validation_demands.cpp).
    for term in demands {
        validate_header(
            term.struct_size,
            size_of::<CugeoGeometryCudfStageDemand>(),
            "program demand",
        )?;
        validate_reserved(&term.reserved, "program demand")?;
        if !(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE..=CUGEO_GEOMETRY_CUDF_DEMAND_VALUE)
            .contains(&term.kind)
            || term.producer >= desc.operation_count
            || term.consumer >= desc.operation_count
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "program demand term",
            ));
        }
    }

    let mut field_cursor = 0u64;
    for boundary in boundaries {
        validate_header(
            boundary.struct_size,
            size_of::<CugeoGeometryCudfProgramBoundary>(),
            "program boundary",
        )?;
        validate_reserved(&boundary.reserved, "program boundary")?;
        if !(CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR..=CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS)
            .contains(&boundary.domain_kind)
            || !matches!(
                boundary.residency,
                CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST | CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA
            )
            || !(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED..=CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS)
                .contains(&boundary.ordering)
            || boundary.field_offset != field_cursor
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "program boundary",
            ));
        }
        field_cursor = field_cursor
            .checked_add(boundary.field_count)
            .ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "boundary field range",
                )
            })?;
        if field_cursor > desc.field_count {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "boundary field range",
            ));
        }
        validate_digest(boundary.domain_digest, "boundary domain digest")?;
        let semantic_range = checked_record_range(
            boundary.semantic_offset,
            boundary.semantic_count,
            semantics.len(),
            "boundary semantic range",
        )?;
        validate_boundary_semantics(boundary, &semantics[semantic_range])?;
        let range = &fields[boundary.field_offset as usize..field_cursor as usize];
        if (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR && range.len() > 1)
            || (boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS
                && !range.is_empty())
            || range
                .iter()
                .map(|field| field.field_id)
                .collect::<BTreeSet<_>>()
                .len()
                != range.len()
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "boundary field contract",
            ));
        }
    }
    if field_cursor != desc.field_count || boundary_ids.len() != boundaries.len() {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "program boundary coverage",
        ));
    }
    for (field, name) in fields.iter().zip(field_names) {
        validate_header(
            field.struct_size,
            size_of::<CugeoGeometryCudfProgramField>(),
            "program field",
        )?;
        validate_reserved(&field.reserved, "program field")?;
        validate_reserved(&[u64::from(field.reserved0)], "program field")?;
        validate_logical_type_contract(
            field.logical_type,
            field.decimal_precision,
            field.decimal_scale,
            field.time_unit,
            field.timestamp_adjusted_to_utc,
            field.type_digest,
            field.nullable,
            false,
            "program field logical type",
        )?;
        if !logical_type_layout_valid(field.logical_type, field.layout)
            || !layout_geometry_type_valid(field.layout, field.geometry_type)
            || !layout_srid_valid(field.layout, field.srid, field.srid_source)
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "program field type/layout",
            ));
        }
        validate_text_span(
            field.name,
            name,
            CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize,
            true,
            "program field name",
        )?;
    }

    let mut cursor = 0u64;
    let mut result_operations = 0u32;
    let mut read_bindings = read_binding::ReadBindingValidator::default();
    for (operation_position, ((operation, semantic_name), semantic_detail)) in operations
        .iter()
        .zip(semantic_names)
        .zip(semantic_details)
        .enumerate()
    {
        validate_header(
            operation.struct_size,
            size_of::<CugeoGeometryCudfProgramOperation>(),
            "program operation",
        )?;
        if operation.flags != 0 || operation.reserved.iter().any(|value| *value != 0) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ReservedNonzero,
                "program operation",
            ));
        }
        if !(CUGEO_GEOMETRY_CUDF_OP_UNIT..=CUGEO_GEOMETRY_CUDF_OP_WINDOW)
            .contains(&operation.operation_kind)
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "program operation kind",
            ));
        }
        if operation.stage_id as usize >= stages.len()
            || stages[operation.stage_id as usize].operation_offset
                + u64::from(operation.operation_index)
                != operation_position as u64
            || u64::from(operation.operation_index)
                >= stages[operation.stage_id as usize].operation_count
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "program operation coordinate",
            ));
        }
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT {
            result_operations += 1;
            if operation as *const _ != operations.last().expect("nonempty operations") as *const _
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "terminal result operation",
                ));
            }
        }
        validate_operation_semantic(operation, semantic_name, semantic_detail)?;
        validate_operation_fixed_fields(operation)?;
        if operation.reference_offset != cursor {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "program reference partition",
            ));
        }
        cursor = cursor
            .checked_add(operation.reference_count)
            .ok_or_else(|| {
                CAbiError::new(
                    CugeoGeometryCudfStatusCode::LimitExceeded,
                    "program reference range",
                )
            })?;
        if cursor > desc.reference_count {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LengthMismatch,
                "program reference range",
            ));
        }
        let reference_range = operation.reference_offset as usize..cursor as usize;
        // A stage-internal Aggregate or Project: no boundary lists its outputs.
        let stage = &stages[operation.stage_id as usize];
        let stage_end = (stage.operation_offset + stage.operation_count) as usize;
        let internal = operations
            .get(operation_position + 1..stage_end)
            .is_some_and(|later| {
                names_internal_outputs(
                    operation.operation_kind,
                    later.iter().map(|later| later.operation_kind),
                )
            });
        validate_operation_references(operation, &references[reference_range.clone()], internal)?;
        let semantic_range = checked_record_range(
            operation.semantic_offset,
            operation.semantic_count,
            semantics.len(),
            "operation semantic range",
        )?;
        validate_operation_records(
            operation,
            semantic_name,
            semantic_detail,
            &semantics[semantic_range.clone()],
            &semantic_text0[semantic_range.clone()],
            &semantic_text1[semantic_range.clone()],
            &references[reference_range],
        )?;
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
            && *semantic_name == b"spatial:buffer"
            && operation.input0 == 3
        {
            let producer = literal_operand(
                operations,
                semantic_details,
                call_references(references, operation),
                2,
            );
            let valid = producer.is_some_and(|index| {
                let literal = &operations[index];
                if *semantic_detail == b"geometry_float64_int32" {
                    literal.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                        && (1..=65536).contains(&literal.value_bits)
                        && semantic_names[index].is_empty()
                } else {
                    *semantic_detail == b"geometry_float64_text"
                        && literal.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                        && literal.value_bits == 0
                        && semantic_names[index] == b"invalid"
                }
            });
            if !valid {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "Buffer option literal",
                ));
            }
        }
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
            && matches!(*semantic_name, b"spatial:as_binary" | b"spatial:as_ewkb")
            && operation.input0 == 2
        {
            let valid = literal_operand(
                operations,
                semantic_details,
                call_references(references, operation),
                1,
            )
            .is_some_and(|index| {
                operations[index].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                    && operations[index].value_bits == 0
            });
            if !valid {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "WKB byte order literal",
                ));
            }
        }
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ {
            let boundary = (stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_READ).then(|| {
                let boundary = &boundaries[operation.stage_id as usize];
                let records = boundary.semantic_offset as usize
                    ..(boundary.semantic_offset + boundary.semantic_count) as usize;
                let field_range = boundary.field_offset as usize
                    ..(boundary.field_offset + boundary.field_count) as usize;
                read_binding::ReadBoundary {
                    records: &semantics[records.clone()],
                    text0: &semantic_text0[records.clone()],
                    text1: &semantic_text1[records],
                    fields: &fields[field_range],
                }
            });
            read_bindings.validate(
                semantic_name,
                &semantics[semantic_range.clone()],
                &semantic_text0[semantic_range.clone()],
                &semantic_text1[semantic_range],
                boundary,
            )?;
        }
        // The value contract must prove Point membership even for computed operands.
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
            && matches!(*semantic_name, b"spatial:x" | b"spatial:y")
            && !ordinate_argument_is_planar_point(
                operation,
                &semantics[semantic_range_start(operation)..],
                &semantic_text0[semantic_range_start(operation)..],
            )
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "spatial ordinate argument profile",
            ));
        }
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
            && *semantic_name == b"core:date_trunc"
            && !date_trunc_unit_is_canonical(
                &references[operation.reference_offset as usize..cursor as usize],
                operations,
                semantic_names,
                semantic_details,
            )
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "date_trunc unit literal",
            ));
        }
    }
    if cursor != desc.reference_count {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "program reference coverage",
        ));
    }
    if result_operations != 1 {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "program result operation",
        ));
    }
    for reference in references {
        validate_header(
            reference.struct_size,
            size_of::<CugeoGeometryCudfProgramReference>(),
            "program reference",
        )?;
        if reference.flags != 0 || reference.reserved.iter().any(|value| *value != 0) {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ReservedNonzero,
                "program reference",
            ));
        }
        if !(CUGEO_GEOMETRY_CUDF_REF_RELATION..=CUGEO_GEOMETRY_CUDF_REF_WINDOW)
            .contains(&reference.kind)
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "program reference kind",
            ));
        }
    }
    Ok(())
}

/// The unit argument of `core:date_trunc` is a non-null canonical text literal.
fn date_trunc_unit_is_canonical(
    references: &[CugeoGeometryCudfProgramReference],
    operations: &[CugeoGeometryCudfProgramOperation],
    semantic_names: &[&[u8]],
    semantic_details: &[&[u8]],
) -> bool {
    literal_operand(operations, semantic_details, references, 0).is_some_and(|producer| {
        let literal = &operations[producer];
        literal.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
            && literal.value_bits == 0
            && cugeo_geometry_plan::catalog::DATE_TRUNC_UNITS
                .iter()
                .any(|name| semantic_names[producer] == name.as_bytes())
    })
}

/// The references of `call`, or none when its range is out of bounds (the
/// reference range check reports that).
fn call_references<'a>(
    references: &'a [CugeoGeometryCudfProgramReference],
    call: &CugeoGeometryCudfProgramOperation,
) -> &'a [CugeoGeometryCudfProgramReference] {
    let start = call.reference_offset as usize;
    references
        .get(start..start.saturating_add(call.reference_count as usize))
        .unwrap_or(&[])
}

/// The index of the literal operation that produces operand `index` of a call
/// whose references are `call_references`: a non-null, valid
/// `CUGEO_GEOMETRY_CUDF_OP_LITERAL` with no semantic detail, or None when the operand is
/// anything else.
fn literal_operand(
    operations: &[CugeoGeometryCudfProgramOperation],
    semantic_details: &[&[u8]],
    call_references: &[CugeoGeometryCudfProgramReference],
    index: usize,
) -> Option<usize> {
    let reference = call_references
        .get(index)
        .filter(|reference| reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE)?;
    operations
        .iter()
        .position(|literal| {
            literal.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL
                && literal.subject_id == reference.id
        })
        .filter(|&producer| {
            let literal = &operations[producer];
            literal.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
                && literal.nullable == 0
                && literal.value_valid == 1
                && semantic_details[producer].is_empty()
        })
}

fn add_program_text(
    total: &mut usize,
    amount: usize,
    subject: &'static str,
) -> Result<(), CAbiError> {
    *total = total
        .checked_add(amount)
        .ok_or_else(|| CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, subject))?;
    if *total > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LimitExceeded,
            subject,
        ));
    }
    Ok(())
}

fn checked_record_range(
    offset: u64,
    count: u64,
    length: usize,
    subject: &'static str,
) -> Result<std::ops::Range<usize>, CAbiError> {
    let start = usize::try_from(offset)
        .map_err(|_| CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, subject))?;
    let count = usize::try_from(count)
        .map_err(|_| CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, subject))?;
    let end = start
        .checked_add(count)
        .ok_or_else(|| CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, subject))?;
    if count == 0 || end > length {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            subject,
        ));
    }
    Ok(start..end)
}

fn semantic_range_start(operation: &CugeoGeometryCudfProgramOperation) -> usize {
    operation.semantic_offset as usize
}

/// Whether the first VALUE_INPUT record of an operation (whose records start
/// at `records[0]`, validated) is a canonical planar geometry that may hold a
/// Point.
pub(super) fn ordinate_argument_is_planar_point(
    operation: &CugeoGeometryCudfProgramOperation,
    records: &[CugeoGeometryCudfSemanticRecord],
    text0: &[&[u8]],
) -> bool {
    let inputs = (records[0].arguments[7] >> 32) as usize;
    operation.semantic_count as usize > 1
        && inputs >= 1
        && digest_from_lower_hex_bytes(text0[1]).is_some_and(|digest| {
            records[1].geometry_family_mask & CUGEO_GEOMETRY_CUDF_FAMILY_POINT != 0
                && geometry_record_valid(&records[1], digest)
        })
}

fn semantic_type_digest_equal(
    record: &CugeoGeometryCudfSemanticRecord,
    digest: CugeoGeometryCudfDigest256,
) -> bool {
    if record.text0.size != 64 || record.text0.data.is_null() {
        return false;
    }
    // SAFETY: program metadata validation has already checked this exact
    // semantic text span before any cross-contract comparison is attempted.
    unsafe { std::slice::from_raw_parts(record.text0.data, 64) == digest_lower_hex(digest) }
}

pub(super) fn value_contract_equal(
    left: &CugeoGeometryCudfSemanticRecord,
    right: &CugeoGeometryCudfSemanticRecord,
) -> bool {
    left.arguments[1..] == right.arguments[1..]
        && left.geometry_family_mask == right.geometry_family_mask
        && left.geometry_srid == right.geometry_srid
        && left.geometry_flags == right.geometry_flags
        && left.text0.size == right.text0.size
        && if left.text0.size == 0 {
            true
        } else if left.text0.data.is_null() || right.text0.data.is_null() {
            false
        } else {
            // SAFETY: both semantic text spans were validated before topology
            // and dependency cross-checks run.
            unsafe {
                std::slice::from_raw_parts(left.text0.data, left.text0.size as usize)
                    == std::slice::from_raw_parts(right.text0.data, right.text0.size as usize)
            }
        }
}

pub(super) fn value_data_contract_equal(
    left: &CugeoGeometryCudfSemanticRecord,
    right: &CugeoGeometryCudfSemanticRecord,
) -> bool {
    left.arguments[1] == right.arguments[1] && left.arguments[3..] == right.arguments[3..]
}

pub(super) fn operation_value_contract_equal(
    operation: &CugeoGeometryCudfProgramOperation,
    value: &CugeoGeometryCudfSemanticRecord,
) -> bool {
    value.arguments[1] == u64::from(operation.logical_type)
        && value.arguments[2] == u64::from(operation.nullable)
        && value.arguments[5] == u64::from(operation.decimal_precision as u32)
        && value.arguments[6] == u64::from(operation.decimal_scale as u32)
        && value.arguments[7]
            == (u64::from(operation.time_unit)
                | (u64::from(operation.timestamp_adjusted_to_utc) << 32))
        && semantic_type_digest_equal(value, operation.type_digest)
}
