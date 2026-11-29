// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// One stage of a stage program, over the records of a lowered program
/// (see [`CugeoGeometryCudfLoweredProgram::into_stage_program`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CugeoGeometryCudfStageRegion {
    pub implementation: u64,
    pub output_kind: u64,
    /// `cugeo_geometry_cudf_program_stage::flags` (`CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED`).
    pub flags: u64,
    /// Lowered positions (one operation each), in emission order.
    pub operations: Vec<usize>,
    /// Lowered position whose output boundary this stage exposes.
    pub boundary: usize,
    /// Earlier stage indices this stage reads.
    pub inputs: Vec<u32>,
    /// (lowered position, aggregate ordinal) of each Float8 AVERAGE record in
    /// this region whose input order is defined: its rounding argument
    /// becomes `CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8` instead of the tolerance mode.
    pub ordered_averages: Vec<(usize, u64)>,
    /// Read columns whose source decode must validate original XY Point records.
    pub point_xy_decodes: std::collections::BTreeSet<String>,
    /// The READ_FIELD `geometry_family_mask` of each decoded Read column:
    /// `CUGEO_GEOMETRY_CUDF_FAMILY_POINT` for the Point-layout decode Select planned,
    /// `CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION` for the region-layout one; a column it does not
    /// name, or names in two Reads with different decodes, has 0 (the
    /// family-discovering decode).
    pub decode_families: std::collections::BTreeMap<String, u32>,
    /// This stage's consumer demand terms, in record order.
    pub demands: Vec<CugeoGeometryCudfRegionDemand>,
}

/// One consumer demand term of a stage region, its operations named by
/// lowered position; it becomes one `cugeo_geometry_cudf_stage_demand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CugeoGeometryCudfRegionDemand {
    /// `CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE`, `CUGEO_GEOMETRY_CUDF_DEMAND_BOUND` or `CUGEO_GEOMETRY_CUDF_DEMAND_VALUE`.
    pub kind: u32,
    pub producer: usize,
    pub consumer: usize,
}

/// Owned fixed-record C description of a stage program.
///
/// Native code validates and copies these records before minting an opaque
/// program handle. The handle is execution authority; caller-provided digests
/// remain expected-value assertions and are never authority by themselves.
pub struct CugeoGeometryCudfOwnedProgramDesc {
    desc: CugeoGeometryCudfProgramDesc,
    stages: Vec<CugeoGeometryCudfProgramStage>,
    stage_inputs: Vec<u32>,
    boundaries: Vec<CugeoGeometryCudfProgramBoundary>,
    fields: Vec<CugeoGeometryCudfProgramField>,
    field_names: Vec<Vec<u8>>,
    operations: Vec<CugeoGeometryCudfProgramOperation>,
    references: Vec<CugeoGeometryCudfProgramReference>,
    semantic_names: Vec<Vec<u8>>,
    semantic_details: Vec<Vec<u8>>,
    semantics: Vec<CugeoGeometryCudfSemanticRecord>,
    semantic_text0: Vec<Vec<u8>>,
    semantic_text1: Vec<Vec<u8>>,
    demands: Vec<CugeoGeometryCudfStageDemand>,
}

/// The one-operation-per-stage description of a verified physical program:
/// every operation with its own output boundary, in canonical topological
/// order, before Select partitions it into stages. It is not a program
/// descriptor; [`Self::into_stage_program`] regroups it into one.
pub struct CugeoGeometryCudfLoweredProgram {
    desc: CugeoGeometryCudfProgramDesc,
    boundaries: Vec<CugeoGeometryCudfProgramBoundary>,
    fields: Vec<CugeoGeometryCudfProgramField>,
    field_names: Vec<Vec<u8>>,
    operations: Vec<CugeoGeometryCudfProgramOperation>,
    references: Vec<CugeoGeometryCudfProgramReference>,
    semantic_names: Vec<Vec<u8>>,
    semantic_details: Vec<Vec<u8>>,
    semantics: Vec<CugeoGeometryCudfSemanticRecord>,
    semantic_text0: Vec<Vec<u8>>,
    semantic_text1: Vec<Vec<u8>>,
}

impl CugeoGeometryCudfLoweredProgram {
    /// Describe a verified physical program, one operation per lowered
    /// position. Its records are validated once regrouped.
    ///
    /// # Errors
    /// Returns `ProgramMismatch` if verification fails, or a typed C ABI metadata,
    /// layout, type, digest or extent error while describing the program.
    pub fn describe(
        program: &PhysicalProgram,
        plan: &CanonicalPlan,
        required_backend_digest: CugeoGeometryCudfDigest256,
    ) -> Result<Self, CAbiError> {
        program.verify(plan).map_err(|_| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "physical program verification",
            )
        })?;
        validate_digest(required_backend_digest, "required backend digest")?;
        let selections = program
            .selected_capabilities()
            .iter()
            .map(|selection| {
                (
                    (selection.stage().get(), selection.operation_index()),
                    selection,
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut boundaries = Vec::new();
        let mut fields = Vec::new();
        let mut field_names = Vec::new();
        let mut operations = Vec::new();
        let mut references = Vec::new();
        let mut semantic_names = Vec::new();
        let mut semantic_details = Vec::new();
        let mut semantic_builder = SemanticBuilder::default();
        for stage in program.graph().stages() {
            let field_offset = fields.len() as u64;
            for boundary_field in stage.output().fields() {
                let field = boundary_field.field();
                let type_metadata = logical_type_metadata(&field.value_type)?;
                let (srid, srid_source) = field_srid(boundary_field.layout(), &field.value_type)?;
                field_names.push(field.name.as_bytes().to_vec());
                fields.push(CugeoGeometryCudfProgramField {
                    field_id: field.id.0,
                    logical_type: type_metadata.logical_type,
                    decimal_precision: type_metadata.decimal_precision,
                    decimal_scale: type_metadata.decimal_scale,
                    time_unit: type_metadata.time_unit,
                    timestamp_adjusted_to_utc: type_metadata.timestamp_adjusted_to_utc,
                    nullable: u32::from(field.value_type.nullable),
                    layout: layout_code(boundary_field.layout()),
                    geometry_type: geoarrow_type_code(boundary_field.layout()),
                    srid,
                    srid_source,
                    name: CugeoGeometryCudfBytes {
                        data: ptr::null(),
                        size: field.name.len() as u64,
                    },
                    type_digest: type_metadata.type_digest,
                    ..CugeoGeometryCudfProgramField::new()
                });
            }
            let (domain_kind, domain0, domain1, domain2) = boundary_domain(stage.output().domain());
            let boundary_semantic_offset = semantic_builder.records.len() as u64;
            append_boundary_semantics(stage.output().domain(), &mut semantic_builder)?;
            let boundary_semantic_count =
                semantic_builder.records.len() as u64 - boundary_semantic_offset;
            boundaries.push(CugeoGeometryCudfProgramBoundary {
                boundary_id: stage.output().id().get(),
                domain_kind,
                residency: match stage.output().residency() {
                    Residency::Host => CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
                    Residency::Device => CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
                },
                ordering: ordering_code(stage.output().ordering()),
                domain0,
                domain1,
                domain2,
                field_offset,
                field_count: stage.output().fields().len() as u64,
                semantic_offset: boundary_semantic_offset,
                semantic_count: boundary_semantic_count,
                domain_digest: serialized_digest(
                    "spatial-execution/boundary-domain",
                    stage.output().domain(),
                )?,
                ..CugeoGeometryCudfProgramBoundary::new()
            });
            for (operation_index, operation) in stage.operations().iter().enumerate() {
                let operation_index = u32::try_from(operation_index).map_err(|_| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::LimitExceeded,
                        "operation index",
                    )
                })?;
                let selection = selections
                    .get(&(stage.id().get(), operation_index))
                    .ok_or_else(|| {
                        CAbiError::new(
                            CugeoGeometryCudfStatusCode::ProgramMismatch,
                            "selected capability coverage",
                        )
                    })?;
                let reference_offset = u64::try_from(references.len()).map_err(|_| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::LimitExceeded,
                        "program references",
                    )
                })?;
                let (operation_kind, subject_id, input0, input1, input2) =
                    append_operation_references(operation, program.graph(), &mut references)?;
                let semantic = operation_semantic(operation, plan)?;
                let operation_semantic_offset = semantic_builder.records.len() as u64;
                append_operation_contract_semantics(
                    operation,
                    selection.contract(),
                    plan,
                    program.graph(),
                    &mut semantic_builder,
                )?;
                let operation_semantic_count =
                    semantic_builder.records.len() as u64 - operation_semantic_offset;
                semantic_names.push(semantic.name);
                semantic_details.push(semantic.detail);
                let reference_count = u64::try_from(references.len()).map_err(|_| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::LimitExceeded,
                        "program references",
                    )
                })? - reference_offset;
                operations.push(CugeoGeometryCudfProgramOperation {
                    stage_id: stage.id().get(),
                    operation_index,
                    operation_kind,
                    flags: 0,
                    semantic_kind: semantic.kind,
                    logical_type: semantic.logical_type,
                    decimal_precision: semantic.decimal_precision,
                    decimal_scale: semantic.decimal_scale,
                    time_unit: semantic.time_unit,
                    timestamp_adjusted_to_utc: semantic.timestamp_adjusted_to_utc,
                    type_digest: semantic.type_digest,
                    nullable: semantic.nullable,
                    value_valid: semantic.valid,
                    value_bits: semantic.bits,
                    semantic_name: CugeoGeometryCudfBytes {
                        data: ptr::null(),
                        size: semantic_names.last().expect("just pushed").len() as u64,
                    },
                    semantic_detail: CugeoGeometryCudfBytes {
                        data: ptr::null(),
                        size: semantic_details.last().expect("just pushed").len() as u64,
                    },
                    semantic_digest: semantic.digest,
                    subject_id,
                    input0,
                    input1,
                    input2,
                    reference_offset,
                    reference_count,
                    semantic_offset: operation_semantic_offset,
                    semantic_count: operation_semantic_count,
                    ..CugeoGeometryCudfProgramOperation::new()
                });
            }
        }
        if operations.len() > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS as usize
            || references.len() > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS as usize
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::LimitExceeded,
                "program record count",
            ));
        }
        Ok(Self {
            desc: CugeoGeometryCudfProgramDesc {
                contract_digest: *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,

                stage_count: 0,
                stages: ptr::null(),
                stage_input_count: 0,
                stage_inputs: ptr::null(),
                boundary_count: 0,
                boundaries: ptr::null(),
                field_count: 0,
                fields: ptr::null(),
                operation_count: 0,
                operations: ptr::null(),
                reference_count: 0,
                references: ptr::null(),
                semantic_count: 0,
                semantics: ptr::null(),
                demand_count: 0,
                demands: ptr::null(),
                canonical_plan_digest: digest256_from_lower_hex(
                    program.canonical_plan_fingerprint(),
                )?,
                declaration_digest: digest256_from_lower_hex(program.declaration_fingerprint())?,
                physical_program_seal: digest256_from_lower_hex(program.seal())?,
                result_contract_digest: result_contract_digest(program.graph().result())?,
                required_backend_digest,
                ..CugeoGeometryCudfProgramDesc::new()
            },
            boundaries,
            fields,
            field_names,
            operations,
            references,
            semantic_names,
            semantic_details,
            semantics: semantic_builder.records,
            semantic_text0: semantic_builder.text0,
            semantic_text1: semantic_builder.text1,
        })
    }

    /// The lowered operations, one per position.
    pub fn operations(&self) -> &[CugeoGeometryCudfProgramOperation] {
        &self.operations
    }
    /// Each lowered position's output boundary.
    pub fn boundaries(&self) -> &[CugeoGeometryCudfProgramBoundary] {
        &self.boundaries
    }
    pub fn fields(&self) -> &[CugeoGeometryCudfProgramField] {
        &self.fields
    }
    pub fn references(&self) -> &[CugeoGeometryCudfProgramReference] {
        &self.references
    }
    pub fn semantics(&self) -> &[CugeoGeometryCudfSemanticRecord] {
        &self.semantics
    }

    /// Regroup into a stage program. Each region names its implementation
    /// and output kind, the lowered positions whose operations it owns (in
    /// emission order), the lowered position whose output boundary it
    /// exposes, and its input stages. Operation, reference and semantic
    /// records are copied unchanged apart from their stage coordinates and
    /// running offsets and the region's ordered Float8 AVERAGE records
    /// (tolerance -> ordered).
    ///
    /// # Errors
    /// Returns `ProgramMismatch` for invalid region boundaries, dependencies or
    /// operation ownership, `LimitExceeded` for stage overflow, or metadata validation errors.
    pub fn into_stage_program(
        self,
        regions: &[CugeoGeometryCudfStageRegion],
    ) -> Result<CugeoGeometryCudfOwnedProgramDesc, CAbiError> {
        let mismatch = |detail: &'static str| {
            CAbiError::new(CugeoGeometryCudfStatusCode::ProgramMismatch, detail)
        };
        let mut used = vec![false; self.operations.len()];
        let mut stages = Vec::with_capacity(regions.len());
        let mut stage_inputs = Vec::new();
        let mut boundaries = Vec::with_capacity(regions.len());
        let (mut fields, mut field_names) = (Vec::new(), Vec::new());
        let mut operations = Vec::with_capacity(self.operations.len());
        let mut references = Vec::with_capacity(self.references.len());
        let (mut semantic_names, mut semantic_details) = (Vec::new(), Vec::new());
        let mut semantics = Vec::with_capacity(self.semantics.len());
        let (mut text0, mut text1) = (Vec::new(), Vec::new());
        let mut program_index = vec![usize::MAX; self.operations.len()];
        let mut copy_semantics =
            |offset: u64, count: u64, into: &mut Vec<CugeoGeometryCudfSemanticRecord>| {
                let range = offset as usize..(offset + count) as usize;
                into.extend_from_slice(&self.semantics[range.clone()]);
                text0.extend_from_slice(&self.semantic_text0[range.clone()]);
                text1.extend_from_slice(&self.semantic_text1[range]);
            };
        for (index, region) in regions.iter().enumerate() {
            let stage_id = u32::try_from(index).map_err(|_| {
                CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, "stage count")
            })?;
            let boundary = *self
                .boundaries
                .get(region.boundary)
                .ok_or_else(|| mismatch("stage region boundary"))?;
            let field_range = boundary.field_offset as usize
                ..(boundary.field_offset + boundary.field_count) as usize;
            let field_offset = fields.len() as u64;
            fields.extend_from_slice(&self.fields[field_range.clone()]);
            field_names.extend_from_slice(&self.field_names[field_range]);
            let semantic_offset = semantics.len() as u64;
            copy_semantics(
                boundary.semantic_offset,
                boundary.semantic_count,
                &mut semantics,
            );
            boundaries.push(CugeoGeometryCudfProgramBoundary {
                boundary_id: stage_id,
                field_offset,
                semantic_offset,
                ..boundary
            });
            if region.inputs.iter().any(|input| *input >= stage_id) {
                return Err(mismatch("stage region input is not an earlier stage"));
            }
            let input_offset = stage_inputs.len() as u64;
            stage_inputs.extend_from_slice(&region.inputs);
            if region
                .ordered_averages
                .iter()
                .any(|(lowered, _)| !region.operations.contains(lowered))
            {
                return Err(mismatch(
                    "an ordered average names an operation outside its region",
                ));
            }
            let operation_offset = operations.len() as u64;
            let mut read_fact_used = region.point_xy_decodes.is_empty();
            for (position, lowered) in region.operations.iter().copied().enumerate() {
                if used.get(lowered).copied() != Some(false) {
                    return Err(mismatch(
                        "lowered operation is owned by no or several regions",
                    ));
                }
                used[lowered] = true;
                program_index[lowered] = operations.len();
                let mut operation = self.operations[lowered];
                let reference_range = operation.reference_offset as usize
                    ..(operation.reference_offset + operation.reference_count) as usize;
                operation.stage_id = stage_id;
                operation.operation_index = u32::try_from(position).map_err(|_| {
                    CAbiError::new(
                        CugeoGeometryCudfStatusCode::LimitExceeded,
                        "operation index",
                    )
                })?;
                operation.reference_offset = references.len() as u64;
                let copied = references.len();
                references.extend_from_slice(&self.references[reference_range]);
                if names_internal_outputs(
                    operation.operation_kind,
                    region.operations[position + 1..]
                        .iter()
                        .map(|later| self.operations[*later].operation_kind),
                ) {
                    self.name_internal_outputs(lowered, &mut references[copied..])?;
                }
                let semantic_offset = semantics.len() as u64;
                copy_semantics(
                    operation.semantic_offset,
                    operation.semantic_count,
                    &mut semantics,
                );
                if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ {
                    let boundary = self.boundaries[lowered];
                    let mut remaining = region.point_xy_decodes.clone();
                    for record in &mut semantics[semantic_offset as usize..] {
                        if record.kind != CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD {
                            continue;
                        }
                        let ordinal = boundary.field_offset as usize + record.arguments[0] as usize;
                        let name = std::str::from_utf8(&self.field_names[ordinal])
                            .map_err(|_| mismatch("Read field name"))?;
                        record.geometry_family_mask =
                            region.decode_families.get(name).copied().unwrap_or(0);
                        if remaining.remove(name) {
                            record.arguments[7] = CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY;
                        }
                    }
                    if !remaining.is_empty() {
                        return Err(mismatch("checked decode names no Read field"));
                    }
                    read_fact_used = true;
                }
                for (_, ordinal) in region
                    .ordered_averages
                    .iter()
                    .filter(|(r, _)| *r == lowered)
                {
                    let record = semantics[semantic_offset as usize..]
                        .iter_mut()
                        .find(|record| {
                            record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE
                                && record.arguments[0] == *ordinal
                                && record.arguments[3]
                                    == CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8
                        })
                        .ok_or_else(|| {
                            mismatch("an ordered average names no Float8 tolerance AVERAGE record")
                        })?;
                    record.arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8;
                }
                operation.semantic_offset = semantic_offset;
                semantic_names.push(self.semantic_names[lowered].clone());
                semantic_details.push(self.semantic_details[lowered].clone());
                operations.push(operation);
            }
            if !read_fact_used {
                return Err(mismatch("checked source decode names no Read"));
            }
            stages.push(CugeoGeometryCudfProgramStage {
                stage_id,
                output_boundary_id: stage_id,
                input_offset,
                input_count: region.inputs.len() as u64,
                operation_offset,
                operation_count: region.operations.len() as u64,
                implementation: region.implementation,
                output_kind: region.output_kind,
                flags: region.flags,
                ..CugeoGeometryCudfProgramStage::new()
            });
        }
        if used.iter().any(|owned| !owned) {
            return Err(mismatch("lowered operation is owned by no region"));
        }
        let mut demands = Vec::new();
        for (stage, region) in stages.iter_mut().zip(regions) {
            stage.demand_offset = demands.len() as u64;
            stage.demand_count = region.demands.len() as u64;
            for term in &region.demands {
                let index = |lowered: usize| {
                    program_index
                        .get(lowered)
                        .copied()
                        .filter(|index| *index != usize::MAX)
                        .map(|index| index as u64)
                        .ok_or_else(|| mismatch("a demand term names no lowered operation"))
                };
                demands.push(CugeoGeometryCudfStageDemand {
                    kind: term.kind,
                    producer: index(term.producer)?,
                    consumer: index(term.consumer)?,
                    ..CugeoGeometryCudfStageDemand::new()
                });
            }
        }
        let mut desc = self.desc;
        desc.stage_count = stages.len() as u64;
        desc.stage_input_count = stage_inputs.len() as u64;
        desc.boundary_count = boundaries.len() as u64;
        desc.field_count = fields.len() as u64;
        desc.operation_count = operations.len() as u64;
        desc.reference_count = references.len() as u64;
        desc.semantic_count = semantics.len() as u64;
        desc.demand_count = demands.len() as u64;
        let mut owned = CugeoGeometryCudfOwnedProgramDesc {
            desc,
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
            semantic_text0: text0,
            semantic_text1: text1,
            demands,
        };
        owned.refresh_pointers();
        owned.validate_records()?;
        Ok(owned)
    }

    /// A stage-internal Aggregate or Project (`names_internal_outputs`) has
    /// no boundary listing its outputs, so its references name them, taken
    /// from the lowered operation's own boundary: an Aggregate's key reference
    /// k's auxiliary becomes key k's output field id, and each aggregate
    /// reference id must already be its aggregate's output field id; a
    /// Project's item reference i's auxiliary becomes output i's field id.
    fn name_internal_outputs(
        &self,
        lowered: usize,
        references: &mut [CugeoGeometryCudfProgramReference],
    ) -> Result<(), CAbiError> {
        let mismatch = || {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "stage-internal operation outputs",
            )
        };
        let boundary = self.boundaries.get(lowered).ok_or_else(mismatch)?;
        let outputs = &self.fields[boundary.field_offset as usize
            ..(boundary.field_offset + boundary.field_count) as usize];
        if self.operations[lowered].operation_kind == CUGEO_GEOMETRY_CUDF_OP_PROJECT {
            if outputs.len() != references.len() {
                return Err(mismatch());
            }
            for (reference, field) in references.iter_mut().zip(outputs) {
                reference.auxiliary = u64::from(field.field_id);
            }
            return Ok(());
        }
        let keys = self.operations[lowered].input1 as usize;
        let aggregates = references[keys.min(references.len())..]
            .iter()
            .filter(|reference| reference.kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE)
            .map(|reference| reference.id);
        if keys > references.len()
            || outputs.len() < keys
            || !outputs[keys..]
                .iter()
                .map(|field| u64::from(field.field_id))
                .eq(aggregates)
        {
            return Err(mismatch());
        }
        for (reference, field) in references[..keys].iter_mut().zip(outputs) {
            reference.auxiliary = u64::from(field.field_id);
        }
        Ok(())
    }
}

impl CugeoGeometryCudfOwnedProgramDesc {
    fn validate_records(&self) -> Result<(), CAbiError> {
        fn bytes(values: &[Vec<u8>]) -> Vec<&[u8]> {
            values.iter().map(Vec::as_slice).collect()
        }
        validate_program_metadata(
            &self.desc,
            CugeoGeometryCudfProgramMetadata {
                stages: &self.stages,
                stage_inputs: &self.stage_inputs,
                boundaries: &self.boundaries,
                fields: &self.fields,
                field_names: &bytes(&self.field_names),
                operations: &self.operations,
                references: &self.references,
                semantic_names: &bytes(&self.semantic_names),
                semantic_details: &bytes(&self.semantic_details),
                semantics: &self.semantics,
                semantic_text0: &bytes(&self.semantic_text0),
                semantic_text1: &bytes(&self.semantic_text1),
                demands: &self.demands,
            },
        )
    }

    fn refresh_pointers(&mut self) {
        self.desc.stages = self.stages.as_ptr();
        self.desc.stage_inputs = if self.stage_inputs.is_empty() {
            ptr::null()
        } else {
            self.stage_inputs.as_ptr()
        };
        self.desc.boundaries = self.boundaries.as_ptr();
        self.desc.fields = if self.fields.is_empty() {
            ptr::null()
        } else {
            self.fields.as_ptr()
        };
        self.desc.operations = self.operations.as_ptr();
        self.desc.references = if self.references.is_empty() {
            ptr::null()
        } else {
            self.references.as_ptr()
        };
        self.desc.semantics = if self.semantics.is_empty() {
            ptr::null()
        } else {
            self.semantics.as_ptr()
        };
        self.desc.demands = if self.demands.is_empty() {
            ptr::null()
        } else {
            self.demands.as_ptr()
        };
        for (field, name) in self.fields.iter_mut().zip(&self.field_names) {
            field.name.data = if name.is_empty() {
                ptr::null()
            } else {
                name.as_ptr()
            };
        }
        for ((operation, name), detail) in self
            .operations
            .iter_mut()
            .zip(&self.semantic_names)
            .zip(&self.semantic_details)
        {
            operation.semantic_name.data = if name.is_empty() {
                ptr::null()
            } else {
                name.as_ptr()
            };
            operation.semantic_detail.data = if detail.is_empty() {
                ptr::null()
            } else {
                detail.as_ptr()
            };
        }
        for ((record, text0), text1) in self
            .semantics
            .iter_mut()
            .zip(&self.semantic_text0)
            .zip(&self.semantic_text1)
        {
            record.text0.data = if text0.is_empty() {
                ptr::null()
            } else {
                text0.as_ptr()
            };
            record.text1.data = if text1.is_empty() {
                ptr::null()
            } else {
                text1.as_ptr()
            };
        }
    }

    pub fn descriptor(&self) -> CugeoGeometryCudfProgramDesc {
        let mut desc = self.desc;
        desc.stages = self.stages.as_ptr();
        desc.stage_inputs = if self.stage_inputs.is_empty() {
            ptr::null()
        } else {
            self.stage_inputs.as_ptr()
        };
        desc.boundaries = self.boundaries.as_ptr();
        desc.fields = if self.fields.is_empty() {
            ptr::null()
        } else {
            self.fields.as_ptr()
        };
        desc.operations = self.operations.as_ptr();
        desc.references = if self.references.is_empty() {
            ptr::null()
        } else {
            self.references.as_ptr()
        };
        desc.semantics = if self.semantics.is_empty() {
            ptr::null()
        } else {
            self.semantics.as_ptr()
        };
        desc.demands = if self.demands.is_empty() {
            ptr::null()
        } else {
            self.demands.as_ptr()
        };
        desc
    }

    pub fn operations(&self) -> &[CugeoGeometryCudfProgramOperation] {
        &self.operations
    }
    pub fn stages(&self) -> &[CugeoGeometryCudfProgramStage] {
        &self.stages
    }
    pub fn stage_inputs(&self) -> &[u32] {
        &self.stage_inputs
    }
    pub fn boundaries(&self) -> &[CugeoGeometryCudfProgramBoundary] {
        &self.boundaries
    }
    pub fn fields(&self) -> &[CugeoGeometryCudfProgramField] {
        &self.fields
    }
    pub fn references(&self) -> &[CugeoGeometryCudfProgramReference] {
        &self.references
    }
    pub fn semantics(&self) -> &[CugeoGeometryCudfSemanticRecord] {
        &self.semantics
    }
    pub fn demands(&self) -> &[CugeoGeometryCudfStageDemand] {
        &self.demands
    }
    pub fn field_name_bytes(&self) -> Vec<&[u8]> {
        self.field_names.iter().map(Vec::as_slice).collect()
    }
    pub fn operation_name_bytes(&self) -> Vec<&[u8]> {
        self.semantic_names.iter().map(Vec::as_slice).collect()
    }
    pub fn operation_detail_bytes(&self) -> Vec<&[u8]> {
        self.semantic_details.iter().map(Vec::as_slice).collect()
    }
    pub fn semantic_text0_bytes(&self) -> Vec<&[u8]> {
        self.semantic_text0.iter().map(Vec::as_slice).collect()
    }
    pub fn semantic_text1_bytes(&self) -> Vec<&[u8]> {
        self.semantic_text1.iter().map(Vec::as_slice).collect()
    }

    /// SHA-256 over the domain prefix `spatial-cudf/normalized-program-records\0`, the contract
    /// digest and [`Self::normalized_records`]. This is the digest a native compiler reports after
    /// validating and copying the records.
    pub fn normalized_record_digest(&self) -> CugeoGeometryCudfDigest256 {
        self.normalized_record_digest_for_records(&self.fields, &self.operations)
            .expect("owned program record cardinalities")
    }

    /// The pointer-free, little-endian executable record stream the normalized digest covers after
    /// the contract digest: the record counts, then every stage, stage input, boundary with its
    /// fields, operation, reference, semantic record and demand term, and the required backend
    /// digest. Strings
    /// are encoded as `u64 byte_length || bytes`. It does not depend on the public header.
    pub fn normalized_records(&self) -> Vec<u8> {
        self.normalized_records_for_stage_records(&self.stages, &self.fields, &self.operations)
            .expect("owned program record cardinalities")
    }

    /// Compute the normalized digest for copied field/operation records.
    ///
    /// # Errors
    /// Returns `LengthMismatch` when record/text counts disagree with the descriptor
    /// or boundary field counts do not partition the fields.
    pub fn normalized_record_digest_for_records(
        &self,
        fields: &[CugeoGeometryCudfProgramField],
        operations: &[CugeoGeometryCudfProgramOperation],
    ) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
        self.normalized_record_digest_for_stage_records(&self.stages, fields, operations)
    }

    /// As [`Self::normalized_record_digest_for_records`], also over copied
    /// stage records.
    ///
    /// # Errors
    /// Returns `LengthMismatch` when record/text counts disagree with the descriptor
    /// or boundary field counts do not partition the fields.
    pub fn normalized_record_digest_for_stage_records(
        &self,
        stages: &[CugeoGeometryCudfProgramStage],
        fields: &[CugeoGeometryCudfProgramField],
        operations: &[CugeoGeometryCudfProgramOperation],
    ) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
        let (field_names, semantic_names, semantic_details, semantic_text0, semantic_text1) = (
            self.field_name_bytes(),
            self.operation_name_bytes(),
            self.operation_detail_bytes(),
            self.semantic_text0_bytes(),
            self.semantic_text1_bytes(),
        );
        normalized_program_record_digest(
            &self.desc,
            &CugeoGeometryCudfProgramMetadata {
                stages,
                stage_inputs: &self.stage_inputs,
                boundaries: &self.boundaries,
                fields,
                field_names: &field_names,
                operations,
                references: &self.references,
                semantic_names: &semantic_names,
                semantic_details: &semantic_details,
                semantics: &self.semantics,
                semantic_text0: &semantic_text0,
                semantic_text1: &semantic_text1,
                demands: &self.demands,
            },
        )
    }

    fn normalized_records_for_stage_records(
        &self,
        stages: &[CugeoGeometryCudfProgramStage],
        fields: &[CugeoGeometryCudfProgramField],
        operations: &[CugeoGeometryCudfProgramOperation],
    ) -> Result<Vec<u8>, CAbiError> {
        let (field_names, semantic_names, semantic_details, semantic_text0, semantic_text1) = (
            self.field_name_bytes(),
            self.operation_name_bytes(),
            self.operation_detail_bytes(),
            self.semantic_text0_bytes(),
            self.semantic_text1_bytes(),
        );
        normalized_program_records(
            &self.desc,
            &CugeoGeometryCudfProgramMetadata {
                stages,
                stage_inputs: &self.stage_inputs,
                boundaries: &self.boundaries,
                fields,
                field_names: &field_names,
                operations,
                references: &self.references,
                semantic_names: &semantic_names,
                semantic_details: &semantic_details,
                semantics: &self.semantics,
                semantic_text0: &semantic_text0,
                semantic_text1: &semantic_text1,
                demands: &self.demands,
            },
        )
    }

    /// # Errors
    /// Returns metadata validation errors or `ProgramMismatch` when the physical
    /// plan, counts, seals, result/backend identity or normalized records differ.
    pub fn verify_native_program_info(
        &self,
        info: &CugeoGeometryCudfProgramInfo,
        program: &PhysicalProgram,
        plan: &CanonicalPlan,
    ) -> Result<(), CAbiError> {
        program.verify(plan).map_err(|_| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "physical program verification",
            )
        })?;
        validate_program_info_metadata(info)?;
        if info.operation_count != self.desc.operation_count
            || info.reference_count != self.desc.reference_count
            || info.physical_program_seal != self.desc.physical_program_seal
            || info.result_contract_digest != self.desc.result_contract_digest
            || info.bound_backend_digest != self.desc.required_backend_digest
            || info.normalized_record_digest != self.normalized_record_digest()
        {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "native normalized program",
            ));
        }
        Ok(())
    }
}

/// SHA-256 over the domain prefix `spatial-cudf/normalized-program-records\0`,
/// `desc`'s contract digest and [`normalized_program_records`] of `desc` and
/// `metadata`: the digest a native compiler reports for these records.
///
/// # Errors
/// Returns `LengthMismatch` when record/text counts disagree with the descriptor
/// or boundary field counts do not partition the fields.
pub fn normalized_program_record_digest(
    desc: &CugeoGeometryCudfProgramDesc,
    metadata: &CugeoGeometryCudfProgramMetadata,
) -> Result<CugeoGeometryCudfDigest256, CAbiError> {
    let records = normalized_program_records(desc, metadata)?;
    let mut hash = Sha256::new();
    hash.update(b"spatial-cudf/normalized-program-records\0");
    hash.update(desc.contract_digest);
    hash.update(records);
    Ok(CugeoGeometryCudfDigest256 {
        bytes: hash.finalize().into(),
    })
}

/// The normalized record stream ([`CugeoGeometryCudfOwnedProgramDesc::normalized_records`])
/// of the records in `metadata` under `desc`'s record counts and required
/// backend digest. Strings come from `metadata`'s byte slices; `desc`'s array
/// pointers are not read. Not covered, as `cugeo_geometry_cudf_program_info` states: record
/// sizes, pointers and spans, reserved slots and the zero `flags` words of
/// operations, references and semantic records, reconstructible offsets, and
/// the plan, declaration, seal, result, semantic and domain digests; a
/// field's geometry type outside the GeoArrow layouts, and its SRID and SRID
/// source outside the layouts that publish no per-row SRID.
///
/// # Errors
/// Returns `LengthMismatch` when record/text counts disagree with the descriptor
/// or boundary field counts do not partition the fields.
pub fn normalized_program_records(
    desc: &CugeoGeometryCudfProgramDesc,
    metadata: &CugeoGeometryCudfProgramMetadata,
) -> Result<Vec<u8>, CAbiError> {
    let cardinality = || {
        CAbiError::new(
            CugeoGeometryCudfStatusCode::LengthMismatch,
            "normalized program record cardinality",
        )
    };
    let counted = |length: usize, count: u64| u64::try_from(length).is_ok_and(|n| n == count);
    if !(counted(metadata.stages.len(), desc.stage_count)
        && counted(metadata.stage_inputs.len(), desc.stage_input_count)
        && counted(metadata.boundaries.len(), desc.boundary_count)
        && counted(metadata.fields.len(), desc.field_count)
        && counted(metadata.operations.len(), desc.operation_count)
        && counted(metadata.references.len(), desc.reference_count)
        && counted(metadata.semantics.len(), desc.semantic_count)
        && counted(metadata.demands.len(), desc.demand_count)
        && metadata.field_names.len() == metadata.fields.len()
        && metadata.semantic_names.len() == metadata.operations.len()
        && metadata.semantic_details.len() == metadata.operations.len()
        && metadata.semantic_text0.len() == metadata.semantics.len()
        && metadata.semantic_text1.len() == metadata.semantics.len())
    {
        return Err(cardinality());
    }
    let mut records = Vec::new();
    for value in [
        desc.stage_count,
        desc.stage_input_count,
        desc.boundary_count,
        desc.field_count,
        desc.operation_count,
        desc.reference_count,
        desc.semantic_count,
        desc.demand_count,
    ] {
        records.extend_from_slice(&value.to_le_bytes());
    }
    for stage in metadata.stages {
        for value in [
            u64::from(stage.stage_id),
            u64::from(stage.output_boundary_id),
            stage.input_count,
            stage.operation_count,
            stage.demand_count,
        ] {
            records.extend_from_slice(&value.to_le_bytes());
        }
        records.extend_from_slice(&stage.implementation.to_le_bytes());
        records.extend_from_slice(&stage.output_kind.to_le_bytes());
        records.extend_from_slice(&stage.flags.to_le_bytes());
    }
    for input in metadata.stage_inputs {
        records.extend_from_slice(&input.to_le_bytes());
    }
    let mut field_cursor = 0usize;
    for boundary in metadata.boundaries {
        for value in [
            u64::from(boundary.boundary_id),
            u64::from(boundary.domain_kind),
            u64::from(boundary.residency),
            u64::from(boundary.ordering),
            boundary.domain0,
            boundary.domain1,
            boundary.domain2,
            boundary.field_count,
            boundary.semantic_count,
        ] {
            records.extend_from_slice(&value.to_le_bytes());
        }
        let field_end = usize::try_from(boundary.field_count)
            .ok()
            .and_then(|count| field_cursor.checked_add(count))
            .filter(|end| *end <= metadata.fields.len())
            .ok_or_else(cardinality)?;
        for (relative_index, field) in metadata.fields[field_cursor..field_end].iter().enumerate() {
            let field_index = field_cursor + relative_index;
            for value in [
                u64::from(field.field_id),
                u64::from(field.logical_type),
                (i64::from(field.decimal_precision)) as u64,
                (i64::from(field.decimal_scale)) as u64,
                u64::from(field.time_unit),
                u64::from(field.timestamp_adjusted_to_utc),
                u64::from(field.nullable),
                u64::from(field.layout),
            ] {
                records.extend_from_slice(&value.to_le_bytes());
            }
            if matches!(
                field.layout,
                CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
                    | CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
            ) {
                records.extend_from_slice(&u64::from(field.geometry_type).to_le_bytes());
            }
            if srid_free_layout(field.layout)
                || (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR && field.srid != 0)
            {
                records.extend_from_slice(&(i64::from(field.srid) as u64).to_le_bytes());
                records.extend_from_slice(&u64::from(field.srid_source).to_le_bytes());
            }
            records.extend_from_slice(&field.type_digest.bytes);
            push_length_prefixed(&mut records, metadata.field_names[field_index]);
        }
        field_cursor = field_end;
    }
    if field_cursor != metadata.fields.len() {
        return Err(cardinality());
    }
    for ((operation, name), detail) in metadata
        .operations
        .iter()
        .zip(metadata.semantic_names)
        .zip(metadata.semantic_details)
    {
        for value in [
            u64::from(operation.stage_id),
            u64::from(operation.operation_index),
            u64::from(operation.operation_kind),
            u64::from(operation.semantic_kind),
            u64::from(operation.logical_type),
            (i64::from(operation.decimal_precision)) as u64,
            (i64::from(operation.decimal_scale)) as u64,
            u64::from(operation.time_unit),
            u64::from(operation.timestamp_adjusted_to_utc),
            u64::from(operation.nullable),
            u64::from(operation.value_valid),
            operation.value_bits,
            operation.subject_id,
            operation.input0,
            operation.input1,
            operation.input2,
            operation.reference_count,
            operation.semantic_count,
        ] {
            records.extend_from_slice(&value.to_le_bytes());
        }
        records.extend_from_slice(&operation.type_digest.bytes);
        push_length_prefixed(&mut records, name);
        push_length_prefixed(&mut records, detail);
    }
    for reference in metadata.references {
        for value in [u64::from(reference.kind), reference.id, reference.auxiliary] {
            records.extend_from_slice(&value.to_le_bytes());
        }
    }
    for ((record, text0), text1) in metadata
        .semantics
        .iter()
        .zip(metadata.semantic_text0)
        .zip(metadata.semantic_text1)
    {
        records.extend_from_slice(&record.kind.to_le_bytes());
        records.extend_from_slice(&record.tag.to_le_bytes());
        for argument in record.arguments {
            records.extend_from_slice(&argument.to_le_bytes());
        }
        records.extend_from_slice(&record.geometry_family_mask.to_le_bytes());
        records.extend_from_slice(&record.geometry_srid.to_le_bytes());
        records.extend_from_slice(&record.geometry_flags.to_le_bytes());
        push_length_prefixed(&mut records, text0);
        push_length_prefixed(&mut records, text1);
    }
    for term in metadata.demands {
        for value in [u64::from(term.kind), term.producer, term.consumer] {
            records.extend_from_slice(&value.to_le_bytes());
        }
    }
    records.extend_from_slice(&desc.required_backend_digest.bytes);
    Ok(records)
}

/// Appends `bytes` to a normalized record stream as `u64 byte_length || bytes`.
fn push_length_prefixed(records: &mut Vec<u8>, bytes: &[u8]) {
    records.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    records.extend_from_slice(bytes);
}
