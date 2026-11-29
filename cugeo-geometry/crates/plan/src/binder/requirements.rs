// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Derivation of operation requirements (spatial, ordinate and length) for bound
//! operation calls.
//!
//! Does not own: expression binding (`expressions`) or the catalog of operations.

use super::*;
use crate::properties::{Interpretation, Property};

impl Binder<'_> {
    pub(super) fn require(
        &mut self,
        kind: RequirementKind,
        id: Option<OccurrenceId>,
        domain: &EvaluationDomain,
        guard: Guard,
        dependencies: Vec<Dependency>,
        phase: ErrorPhase,
    ) -> Result<()> {
        self.charge(
            1 + dependencies.len()
                + match &guard {
                    Guard::Always => 0,
                    Guard::OperandsNonNull { operands } => operands.len(),
                },
        )?;
        let subject = if let Some(occurrence) = id {
            Subject::Expression { occurrence }
        } else {
            match domain {
                EvaluationDomain::Pair {
                    left: Some(relation),
                    ..
                } => Subject::Relation {
                    relation: *relation,
                },
                EvaluationDomain::JoinPairs { join, .. } => Subject::Relation { relation: *join },
                _ => {
                    return Err(err(
                        Code::InvalidScope,
                        "requirement",
                        "cardinality domain requires input",
                    ))
                }
            }
        };
        self.requirements.push(Requirement {
            id: RequirementId(self.requirements.len() as u32),
            kind,
            subject,
            occurrence: id,
            domain: domain.clone(),
            guard,
            dependencies,
            profile: self.env.profile.clone(),
            profile_digest: self.env.profile_digest,
            error_phase: phase,
        });
        Ok(())
    }

    pub(super) fn spatial_requirements(
        &mut self,
        operation: Operation,
        id: OccurrenceId,
        arguments: &[OccurrenceId],
        scope: &Scope,
        dependencies: &[Dependency],
    ) -> Result<()> {
        self.spatial_requirements_for(operation, Some(id), id, arguments, scope, dependencies)
    }

    pub(super) fn spatial_requirements_for(
        &mut self,
        operation: Operation,
        requirement_occurrence: Option<OccurrenceId>,
        diagnostic_occurrence: OccurrenceId,
        arguments: &[OccurrenceId],
        scope: &Scope,
        dependencies: &[Dependency],
    ) -> Result<()> {
        if operation == Operation::ToGeography {
            return self.ordinate_requirements(
                diagnostic_occurrence,
                arguments,
                scope,
                dependencies,
            );
        }
        if matches!(operation, Operation::Distance | Operation::DWithin)
            && matches!(
                self.expressions[arguments[0].0 as usize].value_type.data,
                DataType::Geography(_)
            )
        {
            self.ordinate_requirements(diagnostic_occurrence, arguments, scope, dependencies)?;
            return self.require(
                RequirementKind::CompatibleCrs,
                requirement_occurrence,
                &scope.domain,
                Guard::OperandsNonNull {
                    operands: arguments.to_vec(),
                },
                dependencies.to_vec(),
                ErrorPhase::OperationBody,
            );
        }
        // Emptiness reads no coordinate: no interpretation property
        // (CRS, axes, storage, units, precision, edges) affects it.
        // Neither does a point count or a family name, nor the stored SRID
        // and stored ordinates WKB and EWKB copy without interpreting them.
        // Extraction copies stored components without interpreting coordinates.
        if matches!(
            operation,
            Operation::CollectionExtract
                | Operation::IsEmpty
                | Operation::NPoints
                | Operation::GeometryType
                | Operation::StGeometryType
                | Operation::Srid
                | Operation::AsBinary
                | Operation::AsEwkb
        ) {
            return Ok(());
        }
        if matches!(
            operation,
            Operation::Transform
                | Operation::AsText
                | Operation::AsEwkt
                | Operation::X
                | Operation::Y
                | Operation::XMin
                | Operation::YMin
                | Operation::XMax
                | Operation::YMax
        ) {
            return self.ordinate_requirements(
                diagnostic_occurrence,
                arguments,
                scope,
                dependencies,
            );
        }
        if matches!(
            operation,
            Operation::Length
                | Operation::Perimeter
                | Operation::Area
                | Operation::ConvexHull
                | Operation::Centroid
                | Operation::Envelope
                | Operation::Boundary
                | Operation::Buffer
                | Operation::MakeValid
                | Operation::UnaryUnion
        ) {
            return self.length_requirements(diagnostic_occurrence, arguments, scope, dependencies);
        }
        let mut crs = vec![];
        let mut unknown = BTreeSet::new();
        for arg in &arguments[..2] {
            let DataType::Geometry(g) = &self.expressions[arg.0 as usize].value_type.data else {
                unreachable!()
            };
            let properties: BTreeMap<_, _> =
                g.properties.iter().map(|p| (p.id.as_str(), p)).collect();
            for p in &g.properties {
                if Property::lookup(&p.id).is_none() && p.affects_meaning {
                    return Err(err(
                        Code::UnsupportedSemanticProperty,
                        diagnostic_occurrence,
                        &p.id,
                    ));
                }
            }
            for definition in [
                Property::Crs,
                Property::Axis,
                Property::Storage,
                Property::Units,
                Property::Precision,
                Property::Edges,
            ] {
                let property = definition.id();
                let p = properties.get(property).ok_or_else(|| {
                    err(
                        Code::MissingDeclaration,
                        diagnostic_occurrence,
                        format!("explicit interpretation declaration for {property}"),
                    )
                })?;
                if p.definition_digest != definition.digest() {
                    return Err(err(
                        Code::UnsupportedSemanticProperty,
                        diagnostic_occurrence,
                        format!("{property} definition {}", p.definition_digest),
                    ));
                }
                match definition.interpret(&p.value) {
                    Interpretation::Crs => crs.push(p.value.clone()),
                    Interpretation::Admitted => {}
                    Interpretation::Unresolved => {
                        unknown.insert(property.to_string());
                    }
                    Interpretation::Unsupported => {
                        return Err(err(
                            Code::UnsupportedSemanticProperty,
                            diagnostic_occurrence,
                            format!("{property}: interpretation not admitted by profile"),
                        ))
                    }
                }
            }
        }
        let guard = Guard::OperandsNonNull {
            operands: arguments.to_vec(),
        };
        for property in unknown {
            self.require(
                RequirementKind::Interpretation { property },
                requirement_occurrence,
                &scope.domain,
                guard.clone(),
                dependencies.to_vec(),
                ErrorPhase::OperationBody,
            )?;
        }
        let known_compatible = match (&crs[0], &crs[1]) {
            (PropertyState::Absent, PropertyState::Absent) => true,
            (
                PropertyState::Uniform(Some(PropertyValue::Crs(a))),
                PropertyState::Uniform(Some(PropertyValue::Crs(b))),
            ) => {
                a == b
                    || self
                        .env
                        .crs_equivalences
                        .iter()
                        .any(|(x, y)| (a == x && b == y) || (a == y && b == x))
            }
            _ => false,
        };
        // ST_Covers returns false for an empty operand before checking
        // SRIDs. Its conditional CRS check belongs to ProfileEvaluation below;
        // a separate non-NULL-only check would introduce an error on empty rows.
        if !known_compatible && operation != Operation::Covers {
            self.require(
                RequirementKind::CompatibleCrs,
                requirement_occurrence,
                &scope.domain,
                guard.clone(),
                dependencies.to_vec(),
                ErrorPhase::OperationBody,
            )?;
        }
        self.require(
            RequirementKind::ProfileEvaluation,
            requirement_occurrence,
            &scope.domain,
            guard,
            dependencies.to_vec(),
            ErrorPhase::OperationBody,
        )
    }

    fn ordinate_requirements(
        &mut self,
        id: OccurrenceId,
        arguments: &[OccurrenceId],
        scope: &Scope,
        dependencies: &[Dependency],
    ) -> Result<()> {
        let guard = Guard::OperandsNonNull {
            operands: arguments.to_vec(),
        };
        // CRS, units, and edge interpretation do not affect reading stored
        // ordinates. Axis/storage and precision do; preserve unresolved values
        // as guarded operation-body requirements.
        let unresolved = {
            let mut unresolved = vec![];
            for argument in arguments {
                let geometry = match &self.expressions[argument.0 as usize].value_type.data {
                    DataType::Geometry(geometry) | DataType::Geography(geometry) => geometry,
                    _ => continue,
                };
                let properties: BTreeMap<_, _> = geometry
                    .properties
                    .iter()
                    .map(|property| (property.id.as_str(), property))
                    .collect();
                for property in &geometry.properties {
                    if Property::lookup(&property.id).is_none() && property.affects_meaning {
                        return Err(err(Code::UnsupportedSemanticProperty, id, &property.id));
                    }
                }
                for definition in [Property::Axis, Property::Storage, Property::Precision] {
                    let property = definition.id();
                    let declaration = properties.get(property).ok_or_else(|| {
                        err(
                            Code::MissingDeclaration,
                            id,
                            format!("explicit interpretation declaration for {property}"),
                        )
                    })?;
                    if declaration.definition_digest != definition.digest() {
                        return Err(err(
                            Code::UnsupportedSemanticProperty,
                            id,
                            format!("{property} definition {}", declaration.definition_digest),
                        ));
                    }
                    match definition.interpret(&declaration.value) {
                        Interpretation::Admitted => {}
                        Interpretation::Unresolved => {
                            if !unresolved.contains(&property.to_string()) {
                                unresolved.push(property.to_string());
                            }
                        }
                        Interpretation::Crs => unreachable!(),
                        Interpretation::Unsupported => {
                            return Err(err(
                                Code::UnsupportedSemanticProperty,
                                id,
                                format!("{property}: interpretation not admitted by profile"),
                            ))
                        }
                    }
                }
            }
            unresolved
        };
        for property in unresolved {
            self.require(
                RequirementKind::Interpretation { property },
                Some(id),
                &scope.domain,
                guard.clone(),
                dependencies.to_vec(),
                ErrorPhase::OperationBody,
            )?;
        }
        self.require(
            RequirementKind::ProfileEvaluation,
            Some(id),
            &scope.domain,
            guard,
            dependencies.to_vec(),
            ErrorPhase::OperationBody,
        )
    }

    fn length_requirements(
        &mut self,
        id: OccurrenceId,
        arguments: &[OccurrenceId],
        scope: &Scope,
        dependencies: &[Dependency],
    ) -> Result<()> {
        let guard = Guard::OperandsNonNull {
            operands: arguments.to_vec(),
        };
        let unresolved = {
            let DataType::Geometry(geometry) =
                &self.expressions[arguments[0].0 as usize].value_type.data
            else {
                unreachable!()
            };
            let properties: BTreeMap<_, _> = geometry
                .properties
                .iter()
                .map(|property| (property.id.as_str(), property))
                .collect();
            for property in &geometry.properties {
                if Property::lookup(&property.id).is_none() && property.affects_meaning {
                    return Err(err(Code::UnsupportedSemanticProperty, id, &property.id));
                }
            }
            let mut unresolved = vec![];
            for definition in [
                Property::Axis,
                Property::Storage,
                Property::Units,
                Property::Precision,
                Property::Edges,
            ] {
                let property = definition.id();
                let declaration = properties.get(property).ok_or_else(|| {
                    err(
                        Code::MissingDeclaration,
                        id,
                        format!("explicit interpretation declaration for {property}"),
                    )
                })?;
                if declaration.definition_digest != definition.digest() {
                    return Err(err(
                        Code::UnsupportedSemanticProperty,
                        id,
                        format!("{property} definition {}", declaration.definition_digest),
                    ));
                }
                match definition.interpret(&declaration.value) {
                    Interpretation::Admitted => {}
                    Interpretation::Unresolved => unresolved.push(property.to_string()),
                    Interpretation::Crs => unreachable!(),
                    Interpretation::Unsupported => {
                        return Err(err(
                            Code::UnsupportedSemanticProperty,
                            id,
                            format!("{property}: interpretation not admitted by profile"),
                        ))
                    }
                }
            }
            unresolved
        };
        for property in unresolved {
            self.require(
                RequirementKind::Interpretation { property },
                Some(id),
                &scope.domain,
                guard.clone(),
                dependencies.to_vec(),
                ErrorPhase::OperationBody,
            )?;
        }
        self.require(
            RequirementKind::ProfileEvaluation,
            Some(id),
            &scope.domain,
            guard,
            dependencies.to_vec(),
            ErrorPhase::OperationBody,
        )
    }
}
