// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Physical stages, the physical graph and its structural validation,
//! including disposition coverage.

#[cfg(test)]
use super::OrderingContract;
use super::{
    validate_text, AssignmentDisposition, CanonicalSubject, Disposition, IrValidationCode,
    IrValidationError, PhysicalBoundary, PhysicalBoundaryId, PhysicalLimits, PhysicalOperation,
    PhysicalStageId, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
};
use cugeo_geometry_plan::{OccurrenceId, RelationId, RequirementId, ResultContract, Source};
use serde::{Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PhysicalStage {
    id: PhysicalStageId,
    implementation: super::capability::ImplementationIdentity,
    pub(super) inputs: Vec<PhysicalBoundaryId>,
    output: PhysicalBoundary,
    operations: Vec<PhysicalOperation>,
    owned_relations: BTreeSet<RelationId>,
    owned_occurrences: BTreeSet<OccurrenceId>,
    requirements: BTreeSet<RequirementId>,
    #[serde(serialize_with = "serialize_sources")]
    sources: BTreeMap<CanonicalSubject, Source>,
}

/// The bytes of `source` as it is serialized: the adapter and the rendered
/// location.
fn source_text_bytes(source: &Source) -> usize {
    source.adapter.len() + source.location.to_string().len()
}

fn serialize_sources<S>(
    sources: &BTreeMap<CanonicalSubject, Source>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    sources.iter().collect::<Vec<_>>().serialize(serializer)
}

impl PhysicalStage {
    #[allow(clippy::too_many_arguments)]
    /// # Errors
    /// Returns IR validation errors for stage-local identities, implementation,
    /// boundaries, operations, dependencies, ownership or count/text bounds.
    pub fn try_new(
        id: PhysicalStageId,
        implementation: super::capability::ImplementationIdentity,
        inputs: Vec<PhysicalBoundaryId>,
        output: PhysicalBoundary,
        operations: Vec<PhysicalOperation>,
        owned_relations: BTreeSet<RelationId>,
        owned_occurrences: BTreeSet<OccurrenceId>,
        requirements: BTreeSet<RequirementId>,
        sources: BTreeMap<CanonicalSubject, Source>,
        limits: PhysicalLimits,
    ) -> Result<Self, IrValidationError> {
        if id.get() >= limits.stages {
            return Err(IrValidationError::limit(
                id.to_string(),
                "stage id exceeds limit",
            ));
        }
        if output.id.get() >= limits.boundaries {
            return Err(IrValidationError::limit(
                id.to_string(),
                "output boundary id exceeds limit",
            ));
        }
        PhysicalBoundary::try_new(
            output.id,
            output.domain.clone(),
            output.residency,
            output.fields.clone(),
            output.ordering,
        )?;
        if output.fields.len() > limits.assignments {
            return Err(IrValidationError::limit(
                id.to_string(),
                "too many output boundary fields",
            ));
        }
        implementation
            .validate_for_physical_limits(limits.assignments, limits.string_bytes)
            .map_err(|error| {
                IrValidationError::new(
                    IrValidationCode::InvalidImplementation,
                    id.to_string(),
                    error.to_string(),
                )
            })?;
        if operations.is_empty() {
            return Err(IrValidationError::new(
                IrValidationCode::EmptyStage,
                id.to_string(),
                "a physical stage must contain an operator",
            ));
        }
        if operations.len() > limits.operators {
            return Err(IrValidationError::limit(
                id.to_string(),
                "too many operators in stage",
            ));
        }
        let mut operation_relations = BTreeSet::new();
        let mut operation_occurrences = BTreeSet::new();
        let mut operation_requirements = BTreeSet::new();
        let mut operation_references = 0usize;
        for operation in &operations {
            operation.validate()?;
            operation_references = operation_references
                .checked_add(operation.reference_count()?)
                .ok_or_else(|| {
                    IrValidationError::limit(id.to_string(), "operation reference count overflow")
                })?;
            if operation
                .owned_relations()
                .into_iter()
                .any(|id| !operation_relations.insert(id))
                || operation
                    .owned_occurrence()
                    .is_some_and(|id| !operation_occurrences.insert(id))
                || operation
                    .owned_requirements()
                    .iter()
                    .any(|id| !operation_requirements.insert(*id))
            {
                return Err(IrValidationError::duplicate_assignment("stage operation"));
            }
        }
        if operation_references > limits.edges {
            return Err(IrValidationError::limit(
                id.to_string(),
                "too many operation references",
            ));
        }
        if inputs.len() > limits.edges {
            return Err(IrValidationError::limit(
                id.to_string(),
                "too many stage inputs",
            ));
        }
        let mut unique_inputs = BTreeSet::new();
        if inputs
            .iter()
            .any(|input| input.get() >= limits.boundaries || !unique_inputs.insert(*input))
        {
            return Err(IrValidationError::new(
                IrValidationCode::DuplicateBoundary,
                id.to_string(),
                "a stage input boundary is repeated",
            ));
        }
        let owned = owned_relations
            .len()
            .checked_add(owned_occurrences.len())
            .and_then(|n| n.checked_add(requirements.len()))
            .ok_or_else(|| {
                IrValidationError::limit(id.to_string(), "stage assignment count overflow")
            })?;
        if owned > limits.assignments {
            return Err(IrValidationError::limit(
                id.to_string(),
                "too many stage assignments",
            ));
        }
        if sources.len() > limits.assignments {
            return Err(IrValidationError::limit(
                id.to_string(),
                "too many source locations",
            ));
        }
        let mut source_bytes = 0usize;
        for field in &output.fields {
            validate_text(
                "boundary field name",
                &field.field.name,
                limits.string_bytes,
            )?;
            source_bytes = source_bytes
                .checked_add(field.field.name.len())
                .ok_or_else(|| {
                    IrValidationError::limit(id.to_string(), "boundary text size overflow")
                })?;
        }
        for source in sources.values() {
            if source.adapter.chars().any(char::is_control)
                || source.location.to_string().chars().any(char::is_control)
            {
                return Err(IrValidationError::new(
                    IrValidationCode::InvalidText,
                    id.to_string(),
                    "source locations cannot contain control characters",
                ));
            }
            source_bytes = source_bytes
                .checked_add(source_text_bytes(source))
                .ok_or_else(|| {
                    IrValidationError::limit(id.to_string(), "source text size overflow")
                })?;
        }
        if source_bytes > limits.string_bytes {
            return Err(IrValidationError::limit(
                id.to_string(),
                "source text exceeds limit",
            ));
        }
        let parameter_ownership = matches!(operations.as_slice(), [PhysicalOperation::Parameter { occurrence }]
            if owned_occurrences.contains(occurrence));
        if operation_relations != owned_relations
            || (!parameter_ownership && operation_occurrences != owned_occurrences)
            || operation_requirements != requirements
        {
            return Err(IrValidationError::new(
                IrValidationCode::AssignmentMismatch,
                id.to_string(),
                "operator-owned canonical subjects must exactly equal the stage ownership sets",
            ));
        }
        for subject in sources.keys() {
            let valid = match subject {
                CanonicalSubject::Relation(relation) => owned_relations.contains(relation),
                CanonicalSubject::Occurrence(occurrence) => owned_occurrences.contains(occurrence),
                CanonicalSubject::Requirement(requirement) => requirements.contains(requirement),
                CanonicalSubject::Field(_) => true,
            };
            if !valid {
                return Err(IrValidationError::new(
                    IrValidationCode::AssignmentMismatch,
                    format!("{subject:?}"),
                    "source location subject is not owned by this stage",
                ));
            }
        }
        Ok(Self {
            id,
            implementation,
            inputs,
            output,
            operations,
            owned_relations,
            owned_occurrences,
            requirements,
            sources,
        })
    }

    pub const fn id(&self) -> PhysicalStageId {
        self.id
    }
    pub fn implementation(&self) -> &super::capability::ImplementationIdentity {
        &self.implementation
    }
    pub fn inputs(&self) -> &[PhysicalBoundaryId] {
        &self.inputs
    }
    pub fn output(&self) -> &PhysicalBoundary {
        &self.output
    }
    pub fn operations(&self) -> &[PhysicalOperation] {
        &self.operations
    }
    pub fn owned_relations(&self) -> &BTreeSet<RelationId> {
        &self.owned_relations
    }
    pub fn owned_occurrences(&self) -> &BTreeSet<OccurrenceId> {
        &self.owned_occurrences
    }
    pub fn requirements(&self) -> &BTreeSet<RequirementId> {
        &self.requirements
    }
    pub fn sources(&self) -> &BTreeMap<CanonicalSubject, Source> {
        &self.sources
    }
}

/// A validated descriptive graph.  Its constructor checks internal consistency,
/// but only the lowerer can compare its dispositions with an authoritative
/// `CanonicalPlan` and only later runtime admission can make it executable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PhysicalGraph {
    contract_digest: &'static str,
    stages: Vec<PhysicalStage>,
    dispositions: AssignmentDisposition,
    result: ResultContract,
}

impl PhysicalGraph {
    /// # Errors
    /// Returns typed IR validation errors for invalid stage/boundary identities,
    /// dependencies, operation contracts, assignments, result contracts or graph/text limits.
    pub fn try_new(
        contract_digest: &[u8; 64],
        stages: Vec<PhysicalStage>,
        dispositions: AssignmentDisposition,
        result: ResultContract,
        limits: PhysicalLimits,
    ) -> Result<Self, IrValidationError> {
        if contract_digest != CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST {
            return Err(IrValidationError::new(
                IrValidationCode::ContractMismatch,
                "physical graph",
                "physical graph contract digest differs",
            ));
        }
        if stages.len() > limits.stages as usize {
            return Err(IrValidationError::limit(
                "physical graph",
                "too many stages",
            ));
        }
        if stages.is_empty() {
            return Err(IrValidationError::new(
                IrValidationCode::EmptyStage,
                "physical graph",
                "a supported physical graph must contain at least one stage",
            ));
        }
        AssignmentDisposition::try_new(
            dispositions.relations.clone(),
            dispositions.occurrences.clone(),
            dispositions.requirements.clone(),
            limits,
        )?;
        for stage in &stages {
            PhysicalStage::try_new(
                stage.id,
                stage.implementation.clone(),
                stage.inputs.clone(),
                stage.output.clone(),
                stage.operations.clone(),
                stage.owned_relations.clone(),
                stage.owned_occurrences.clone(),
                stage.requirements.clone(),
                stage.sources.clone(),
                limits,
            )?;
        }
        let total_operators = stages.iter().try_fold(0usize, |n, stage| {
            n.checked_add(stage.operations.len()).ok_or_else(|| {
                IrValidationError::limit("physical graph", "operator count overflow")
            })
        })?;
        if total_operators > limits.operators {
            return Err(IrValidationError::limit(
                "physical graph",
                "too many operators",
            ));
        }
        let result_operators: Vec<_> = stages
            .iter()
            .enumerate()
            .flat_map(|(position, stage)| {
                stage
                    .operations
                    .iter()
                    .filter(|operation| matches!(operation, PhysicalOperation::Result { .. }))
                    .map(move |_| position)
            })
            .collect();
        if result_operators.len() != 1 || result_operators[0] != stages.len() - 1 {
            return Err(IrValidationError::new(
                IrValidationCode::InvalidOperation,
                "physical result",
                "exactly one Result operation is required in the final stage",
            ));
        }
        let total_edges = stages.iter().try_fold(0usize, |n, stage| {
            n.checked_add(stage.inputs.len())
                .ok_or_else(|| IrValidationError::limit("physical graph", "edge count overflow"))
        })?;
        if total_edges > limits.edges {
            return Err(IrValidationError::limit("physical graph", "too many edges"));
        }
        let total_references = stages.iter().try_fold(0usize, |stage_total, stage| {
            stage
                .operations
                .iter()
                .try_fold(stage_total, |total, operation| {
                    total
                        .checked_add(operation.reference_count()?)
                        .ok_or_else(|| {
                            IrValidationError::limit(
                                "physical graph",
                                "operation reference count overflow",
                            )
                        })
                })
        })?;
        if total_references > limits.edges {
            return Err(IrValidationError::limit(
                "physical graph",
                "too many operation references",
            ));
        }

        let mut produced = BTreeMap::new();
        for (position, stage) in stages.iter().enumerate() {
            if stage.id.get() as usize != position {
                return Err(IrValidationError::new(
                    IrValidationCode::NonCanonicalStageOrder,
                    stage.id.to_string(),
                    "stage ids must be contiguous and ordered from zero",
                ));
            }
            if stage.output.id.get() >= limits.boundaries {
                return Err(IrValidationError::limit(
                    stage.id.to_string(),
                    "output boundary id exceeds limit",
                ));
            }
            if produced.insert(stage.output.id, stage.id).is_some() {
                return Err(IrValidationError::new(
                    IrValidationCode::DuplicateBoundary,
                    stage.output.id.to_string(),
                    "a boundary has more than one producer",
                ));
            }
            for input in &stage.inputs {
                let Some(producer) = produced.get(input) else {
                    return Err(IrValidationError::new(
                        IrValidationCode::MissingOrFutureBoundary,
                        input.to_string(),
                        "stage input must be produced by an earlier stage",
                    ));
                };
                if *producer >= stage.id {
                    return Err(IrValidationError::new(
                        IrValidationCode::MissingOrFutureBoundary,
                        input.to_string(),
                        "stage input producer is not earlier",
                    ));
                }
            }
        }
        if produced.len() > limits.boundaries as usize {
            return Err(IrValidationError::limit(
                "physical graph",
                "too many boundaries",
            ));
        }

        let unsupported = dispositions
            .relations
            .values()
            .chain(dispositions.occurrences.values())
            .chain(dispositions.requirements.values())
            .filter(|disposition| matches!(disposition, Disposition::Unsupported { .. }))
            .count();
        if unsupported > limits.diagnostics {
            return Err(IrValidationError::limit(
                "physical graph",
                "unsupported diagnostic count exceeds limit",
            ));
        }
        let field_entries = stages
            .iter()
            .try_fold(result.fields.len(), |total, stage| {
                total.checked_add(stage.output.fields.len()).ok_or_else(|| {
                    IrValidationError::limit("physical graph", "boundary field count overflow")
                })
            })?;
        if field_entries > limits.assignments {
            return Err(IrValidationError::limit(
                "physical graph",
                "nested result and boundary fields exceed the graph limit",
            ));
        }
        validate_text(
            "result multiplicity",
            &result.multiplicity,
            limits.string_bytes,
        )?;
        validate_text("result order", &result.order, limits.string_bytes)?;
        if let Some(restoration) = &result.restoration {
            validate_text("result restoration", restoration, limits.string_bytes)?;
        }
        for field in &result.fields {
            validate_text("result field name", &field.name, limits.string_bytes)?;
        }
        let result_bytes = result
            .fields
            .iter()
            .try_fold(0usize, |total, field| {
                total.checked_add(field.name.len()).ok_or_else(|| {
                    IrValidationError::limit("physical graph", "result field text size overflow")
                })
            })?
            .checked_add(result.multiplicity.len())
            .and_then(|n| n.checked_add(result.order.len()))
            .and_then(|n| n.checked_add(result.restoration.as_ref().map_or(0, String::len)))
            .ok_or_else(|| {
                IrValidationError::limit("physical graph", "result text size overflow")
            })?;
        let boundary_bytes = stages.iter().try_fold(0usize, |total, stage| {
            stage
                .output
                .fields
                .iter()
                .try_fold(total, |subtotal, field| {
                    subtotal.checked_add(field.field.name.len()).ok_or_else(|| {
                        IrValidationError::limit("physical graph", "boundary text size overflow")
                    })
                })
        })?;
        let source_entries = stages.iter().try_fold(0usize, |total, stage| {
            total.checked_add(stage.sources.len()).ok_or_else(|| {
                IrValidationError::limit("physical graph", "source location count overflow")
            })
        })?;
        let identity_sources = stages.iter().try_fold(0usize, |total, stage| {
            total
                .checked_add(stage.implementation.source_count())
                .ok_or_else(|| {
                    IrValidationError::limit("physical graph", "identity source count overflow")
                })
        })?;
        if source_entries
            .checked_add(identity_sources)
            .is_none_or(|count| count > limits.assignments)
        {
            return Err(IrValidationError::limit(
                "physical graph",
                "nested source inventories exceed the graph limit",
            ));
        }
        let source_bytes = stages.iter().try_fold(
            result_bytes
                .checked_add(boundary_bytes)
                .ok_or_else(|| IrValidationError::limit("physical graph", "text size overflow"))?,
            |total, stage| {
                stage.sources.values().try_fold(total, |subtotal, source| {
                    subtotal
                        .checked_add(source_text_bytes(source))
                        .ok_or_else(|| {
                            IrValidationError::limit("physical graph", "source text size overflow")
                        })
                })
            },
        )?;
        let source_bytes = stages.iter().try_fold(source_bytes, |total, stage| {
            let identity_bytes = stage.implementation.text_bytes().map_err(|error| {
                IrValidationError::new(
                    IrValidationCode::InvalidImplementation,
                    stage.id.to_string(),
                    error.to_string(),
                )
            })?;
            total.checked_add(identity_bytes).ok_or_else(|| {
                IrValidationError::limit("physical graph", "identity text size overflow")
            })
        })?;
        let text_bytes = dispositions
            .relations
            .values()
            .chain(dispositions.occurrences.values())
            .chain(dispositions.requirements.values())
            .try_fold(source_bytes, |total, disposition| match disposition {
                Disposition::Assigned { .. } => Ok(total),
                Disposition::Unsupported { reason } => {
                    total.checked_add(reason.detail.len()).ok_or_else(|| {
                        IrValidationError::limit("physical graph", "diagnostic text size overflow")
                    })
                }
            })?;
        if text_bytes > limits.string_bytes {
            return Err(IrValidationError::limit(
                "physical graph",
                "descriptive text exceeds limit",
            ));
        }

        validate_dispositions(&stages, &dispositions)?;
        Ok(Self {
            contract_digest: std::str::from_utf8(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST)
                .expect("generated digest is ASCII"),
            stages,
            dispositions,
            result,
        })
    }

    #[cfg(test)]
    pub(in crate::planning::physical) fn test_set_stage_output_ordering(
        &mut self,
        stage: PhysicalStageId,
        ordering: OrderingContract,
    ) {
        self.stages[stage.get() as usize].output.ordering = ordering;
    }

    pub const fn contract_digest(&self) -> &'static str {
        self.contract_digest
    }
    pub fn stages(&self) -> &[PhysicalStage] {
        &self.stages
    }
    pub fn dispositions(&self) -> &AssignmentDisposition {
        &self.dispositions
    }

    pub(crate) fn producer_occurrence(&self, occurrence: OccurrenceId) -> Option<OccurrenceId> {
        let Disposition::Assigned { stage } = self.dispositions.occurrences().get(&occurrence)?
        else {
            return None;
        };
        let owner = self.stages.get(stage.get() as usize)?;
        if owner.id() != *stage {
            return None;
        }
        owner.operations().first()?.owned_occurrence()
    }
    pub fn result(&self) -> &ResultContract {
        &self.result
    }
}

fn validate_dispositions(
    stages: &[PhysicalStage],
    dispositions: &AssignmentDisposition,
) -> Result<(), IrValidationError> {
    let stage_ids: BTreeSet<_> = stages.iter().map(|stage| stage.id).collect();
    let mut relation_owners = BTreeMap::new();
    let mut occurrence_owners = BTreeMap::new();
    let mut requirement_owners = BTreeMap::new();
    for stage in stages {
        for id in &stage.owned_relations {
            if relation_owners.insert(*id, stage.id).is_some() {
                return Err(IrValidationError::duplicate_assignment("relation"));
            }
        }
        for id in &stage.owned_occurrences {
            if occurrence_owners.insert(*id, stage.id).is_some() {
                return Err(IrValidationError::duplicate_assignment("occurrence"));
            }
        }
        for id in &stage.requirements {
            if requirement_owners.insert(*id, stage.id).is_some() {
                return Err(IrValidationError::duplicate_assignment("requirement"));
            }
        }
    }

    let check = |subject: CanonicalSubject,
                 disposition: &Disposition,
                 owner: Option<PhysicalStageId>|
     -> Result<(), IrValidationError> {
        match disposition {
            Disposition::Assigned { stage } if !stage_ids.contains(stage) => {
                Err(IrValidationError::new(
                    IrValidationCode::UnknownAssignedStage,
                    format!("{subject:?}"),
                    "assignment references an unknown stage",
                ))
            }
            Disposition::Assigned { .. } if owner.is_none() => Err(IrValidationError::new(
                IrValidationCode::AssignmentMismatch,
                format!("{subject:?}"),
                "assigned subject is absent from its stage ownership set",
            )),
            Disposition::Assigned { stage } if owner != Some(*stage) => {
                Err(IrValidationError::new(
                    IrValidationCode::AssignmentMismatch,
                    format!("{subject:?}"),
                    "disposition and stage owner disagree",
                ))
            }
            Disposition::Unsupported { .. } if owner.is_some() => Err(IrValidationError::new(
                IrValidationCode::AssignmentMismatch,
                format!("{subject:?}"),
                "unsupported subject is owned by a stage",
            )),
            _ => Ok(()),
        }
    };

    for (id, disposition) in &dispositions.relations {
        check(
            CanonicalSubject::Relation(*id),
            disposition,
            relation_owners.get(id).copied(),
        )?;
    }
    for (id, disposition) in &dispositions.occurrences {
        check(
            CanonicalSubject::Occurrence(*id),
            disposition,
            occurrence_owners.get(id).copied(),
        )?;
    }
    for (id, disposition) in &dispositions.requirements {
        check(
            CanonicalSubject::Requirement(*id),
            disposition,
            requirement_owners.get(id).copied(),
        )?;
    }

    if relation_owners
        .keys()
        .any(|id| !dispositions.relations.contains_key(id))
    {
        return Err(IrValidationError::missing_disposition("relation"));
    }
    if occurrence_owners
        .keys()
        .any(|id| !dispositions.occurrences.contains_key(id))
    {
        return Err(IrValidationError::missing_disposition("occurrence"));
    }
    if requirement_owners
        .keys()
        .any(|id| !dispositions.requirements.contains_key(id))
    {
        return Err(IrValidationError::missing_disposition("requirement"));
    }
    Ok(())
}
