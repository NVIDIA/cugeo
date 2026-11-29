// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scalar fragments: one spatial call projected over every row of one input,
//! optionally guarded by a Boolean field.
use super::{bound, input_schema, Assurance, FieldDeclaration, FieldKind, Profile, Refusal};
use crate::engine::{EngineBuilder, ExprHandle, RelationHandle};
use crate::planning::physical::select::select_scalar_fragment;
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRoot, CallVariant, CanonicalPlan, CompilerLimits,
    Family, FieldId, Literal, SchemaSnapshot, SemanticEnvironment, ValueType,
};

/// The trailing Float64 constant argument of a call such as ST_DWithin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Radius {
    /// A typed NULL: the call yields NULL without evaluating.
    Null,
    /// The exact binary64 value.
    Value(f64),
}

/// `operation(fields[arguments[0]], ..., radius)` over every row of one input,
/// projected as one column. With `guard`, the column is
/// `CASE WHEN fields[guard] THEN call ELSE NULL END`: the call is evaluated
/// only on rows whose guard is TRUE.
#[derive(Clone, Copy, Debug)]
pub struct ScalarFragmentRequest<'a> {
    pub fields: &'a [FieldDeclaration],
    pub operation: Operation,
    pub arguments: &'a [usize],
    pub radius: Option<Radius>,
    pub guard: Option<usize>,
    pub profile: Profile,
}

/// What the embedding executes for a compiled scalar call.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarRecipe {
    pub operation: Operation,
    pub arguments: Vec<usize>,
    /// The declared family of each geometry argument, in argument order.
    pub families: [Option<Family>; 2],
    /// The declared evidence of each geometry argument, in argument order.
    pub assurance: [Assurance; 2],
    pub result_kind: FieldKind,
    pub result_family: Option<Family>,
    pub guard: Option<usize>,
    pub radius: Option<Radius>,
    pub profile: Profile,
    /// The bound call's variant, which the binder chose from the profile;
    /// the embedding executes it, never the profile.
    pub variant: CallVariant,
}

/// A compiled scalar call: the verified canonical plan and its recipe.
#[derive(Clone, Debug)]
pub struct CompiledScalar {
    plan: CanonicalPlan,
    recipe: ScalarRecipe,
}

impl CompiledScalar {
    pub fn recipe(&self) -> &ScalarRecipe {
        &self.recipe
    }
    pub fn plan(&self) -> &CanonicalPlan {
        &self.plan
    }
}

/// The call, built over `read`, and the request's field handle for `channel`.
fn call(
    builder: &mut EngineBuilder,
    read: &RelationHandle,
    request: &ScalarFragmentRequest,
) -> Result<ExprHandle, Refusal> {
    let mut arguments = Vec::with_capacity(request.arguments.len() + 1);
    for channel in request.arguments {
        let field = builder.source_field(read, FieldId(request.fields[*channel].id))?;
        arguments.push(builder.field(&field)?);
    }
    if let Some(radius) = request.radius {
        let (value, nullable) = match radius {
            Radius::Null => (Literal::Null, true),
            Radius::Value(value) => (Literal::Float64(value.to_bits()), false),
        };
        arguments.push(builder.literal(&value, &ValueType::float64(nullable))?);
    }
    Ok(builder.call(request.operation, &arguments.iter().collect::<Vec<_>>())?)
}

/// Bind the projection of `request`'s call, guarded by `guard` with a NULL
/// of type `null` when present, and return the plan with its call occurrence
/// and that call's variant.
fn bind(
    schema: &SchemaSnapshot,
    request: &ScalarFragmentRequest,
    guard: Option<(usize, &ValueType)>,
) -> Result<
    (
        CanonicalPlan,
        (cugeo_geometry_plan::OccurrenceId, CallVariant),
        cugeo_geometry_plan::RelationId,
    ),
    Refusal,
> {
    let environment = SemanticEnvironment::under(request.profile);
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(schema, &environment, &limits);
    let read = builder.read("input")?;
    let mut output = call(&mut builder, &read, request)?;
    if let Some((channel, null)) = guard {
        let field = builder.source_field(&read, FieldId(request.fields[channel].id))?;
        let condition = builder.field(&field)?;
        let otherwise = builder.literal(
            &Literal::Null,
            &ValueType {
                nullable: true,
                ..null.clone()
            },
        )?;
        output = builder.call(Operation::CaseWhen, &[&condition, &output, &otherwise])?;
    }
    let project = builder.project(&read, &[("value", &output)])?;
    let plan = bound(builder.bind(&project)?)?;
    let BoundRoot::Relation { relation } = plan.graph().root else {
        return Err(Refusal::request(
            "PROJECT",
            "the bound plan has no relation root",
        ));
    };
    let occurrence = plan
        .graph()
        .expressions
        .iter()
        .find_map(|e| match e.kind {
            BoundExprKind::Call {
                operation, variant, ..
            } if operation == request.operation => Some((e.id, variant)),
            _ => None,
        })
        .ok_or_else(|| Refusal::request(request.operation.id(), "the bound plan has no call"))?;
    Ok((plan, occurrence, relation))
}

/// Compile a scalar fragment, or refuse it with its class and layer.
///
/// # Errors
/// Returns a `Refusal` with class, layer and subject for invalid declarations,
/// binder rejection, unsupported execution shape or compiler/resource limits.
pub fn compile_scalar(request: &ScalarFragmentRequest) -> Result<CompiledScalar, Refusal> {
    let schema = SchemaSnapshot {
        version: "fragment".into(),
        inputs: vec![input_schema("input", "rows", request.fields, None)?],
        ..Default::default()
    };
    let mut assurance = Vec::with_capacity(request.arguments.len());
    for (index, channel) in request.arguments.iter().enumerate() {
        let field = request.fields.get(*channel).ok_or_else(|| {
            Refusal::request(
                format!("argument {index}"),
                "the channel is outside the declarations",
            )
        })?;
        if field.kind == FieldKind::Geometry {
            assurance.push(field.assurance);
        }
    }
    if let Some(guard) = request.guard {
        if guard >= request.fields.len() {
            return Err(Refusal::request(
                "guard",
                "the channel is outside the declarations",
            ));
        }
    }
    let (plan, (occurrence, variant), relation) = match request.guard {
        None => bind(&schema, request, None)?,
        Some(channel) => {
            let (plain, (call, _), _) = bind(&schema, request, None)?;
            let null = plain
                .graph()
                .expressions
                .iter()
                .find(|e| e.id == call)
                .map(|e| e.value_type.clone())
                .ok_or_else(|| {
                    Refusal::request(request.operation.id(), "the bound plan has no call")
                })?;
            bind(&schema, request, Some((channel, &null)))?
        }
    };
    let decision = select_scalar_fragment(&plan, occurrence, relation)?;
    Ok(CompiledScalar {
        plan,
        recipe: ScalarRecipe {
            operation: decision.operation,
            arguments: request.arguments.to_vec(),
            families: decision.families,
            assurance: [0, 1].map(|slot| assurance.get(slot).copied().unwrap_or_default()),
            result_kind: decision.result_kind,
            result_family: decision.result_family,
            guard: request.guard,
            radius: request.radius,
            profile: request.profile,
            variant,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::super::{RefusalClass, RefusalLayer};
    use super::*;

    fn fields() -> Vec<FieldDeclaration> {
        let geometry = |id, family| FieldDeclaration {
            id,
            kind: FieldKind::Geometry,
            nullable: true,
            families: [family].into(),
            assurance: Assurance::Valid,
        };
        vec![
            geometry(91, Family::Polygon),
            FieldDeclaration {
                id: 7,
                kind: FieldKind::Boolean,
                nullable: true,
                families: Default::default(),
                assurance: Assurance::Missing,
            },
            geometry(501, Family::Point),
            FieldDeclaration {
                id: 8,
                kind: FieldKind::Int32,
                nullable: true,
                families: Default::default(),
                assurance: Assurance::Missing,
            },
        ]
    }

    fn compile(
        fields: &[FieldDeclaration],
        operation: Operation,
        arguments: &[usize],
        edit: impl FnOnce(&mut ScalarFragmentRequest),
    ) -> Result<CompiledScalar, Refusal> {
        let mut request = ScalarFragmentRequest {
            fields,
            operation,
            arguments,
            radius: (operation == Operation::DWithin).then_some(Radius::Value(5.0)),
            guard: None,
            profile: Profile::Postgis,
        };
        edit(&mut request);
        compile_scalar(&request)
    }

    #[test]
    fn recipe_types_come_from_the_canonical_result() {
        let fields = fields();
        let expected = [
            (Operation::Area, &[0][..], FieldKind::Float64, None),
            (
                Operation::Centroid,
                &[0],
                FieldKind::Geometry,
                Some(Family::Point),
            ),
            (Operation::Distance, &[0, 2], FieldKind::Float64, None),
            (Operation::XMin, &[0], FieldKind::Float64, None),
            (Operation::NPoints, &[0], FieldKind::Int32, None),
            (Operation::DWithin, &[0, 2], FieldKind::Boolean, None),
        ];
        for (operation, arguments, kind, family) in expected {
            let compiled = compile(&fields, operation, arguments, |_| {}).unwrap();
            let recipe = compiled.recipe();
            assert_eq!(
                (recipe.result_kind, recipe.result_family),
                (kind, family),
                "{operation:?}"
            );
            assert_eq!(recipe.families[0], Some(Family::Polygon));
        }
        let guarded = compile(&fields, Operation::DWithin, &[0, 2], |r| {
            r.guard = Some(1);
            r.radius = Some(Radius::Null);
        })
        .unwrap();
        assert_eq!(guarded.recipe().guard, Some(1));
        assert_eq!(
            guarded.recipe().families,
            [Some(Family::Polygon), Some(Family::Point)]
        );
        let guarded = compile(&fields, Operation::Centroid, &[0], |r| r.guard = Some(1)).unwrap();
        assert_eq!(
            (
                guarded.recipe().guard,
                guarded.recipe().result_kind,
                guarded.recipe().result_family
            ),
            (Some(1), FieldKind::Geometry, Some(Family::Point))
        );
    }

    /// The refusal is the binder's `OperationOutsideProfile`, class
    /// `UnsupportedMeaning`, decided before Select.
    fn outside_profile(outcome: Result<CompiledScalar, Refusal>, case: &str) {
        let refusal = outcome.unwrap_err();
        assert_eq!(
            (refusal.class, refusal.layer),
            (RefusalClass::UnsupportedMeaning, RefusalLayer::Binder),
            "{case}: {refusal}"
        );
        let Some(crate::failure::Cause::Binder(diagnostic)) = refusal.cause.as_deref() else {
            panic!("{case}: no deciding diagnostic")
        };
        assert_eq!(
            diagnostic.code,
            cugeo_geometry_plan::DiagnosticCode::OperationOutsideProfile,
            "{case}"
        );
    }

    /// The operations the Presto profile admits.
    const PRESTO: [Operation; 3] = [Operation::Area, Operation::NPoints, Operation::Centroid];

    #[test]
    fn the_presto_profile_admits_area_npoints_and_centroid_over_a_point_or_polygon_operand() {
        let fields = fields();
        let omitted = CallVariant {
            ring_closure: cugeo_geometry_plan::RingClosure::Omitted,
            ..Default::default()
        };
        let null = CallVariant {
            empty_result: cugeo_geometry_plan::EmptyResult::Null,
            ..Default::default()
        };
        for (operation, variant) in [
            (Operation::Area, CallVariant::default()),
            (Operation::NPoints, omitted),
            (Operation::Centroid, null),
        ] {
            for channel in [0, 2] {
                let compiled = compile(&fields, operation, &[channel], |r| {
                    r.profile = Profile::Presto
                })
                .unwrap();
                let recipe = compiled.recipe();
                assert_eq!(
                    (recipe.profile, recipe.operation, recipe.variant),
                    (Profile::Presto, operation, variant)
                );
                assert_eq!(
                    compiled.plan().semantic_profile_digest(),
                    Profile::Presto.digest()
                );
            }
            let postgis = compile(&fields, operation, &[0], |_| {}).unwrap();
            assert_eq!(postgis.recipe().variant, CallVariant::default());
        }
    }

    #[test]
    fn the_presto_profile_refuses_every_other_scalar_operation_before_select() {
        let fields = fields();
        for (operation, arguments) in [
            (Operation::XMin, &[0][..]),
            (Operation::DWithin, &[0, 2]),
            (Operation::YMax, &[0]),
            (Operation::GeomFromWkb, &[0]),
        ] {
            outside_profile(
                compile(&fields, operation, arguments, |r| {
                    r.profile = Profile::Presto
                }),
                &format!("{operation:?}"),
            );
        }
    }

    #[test]
    fn a_scalar_intersects_is_refused_at_select_under_presto_as_under_postgis() {
        let fields = fields();
        for profile in [Profile::Postgis, Profile::Presto] {
            for arguments in [[2, 0], [0, 2]] {
                let refusal = compile(&fields, Operation::Intersects, &arguments, |r| {
                    r.profile = profile
                })
                .unwrap_err();
                assert_eq!(
                    (refusal.class, refusal.layer),
                    (RefusalClass::MissingCapability, RefusalLayer::Select),
                    "{profile:?} {arguments:?}: {refusal}"
                );
            }
        }
    }

    #[test]
    fn a_guarded_presto_call_compiles_with_the_unguarded_variant_and_one_outside_the_profile_is_refused(
    ) {
        let fields = fields();
        for operation in PRESTO {
            let call = |guard| {
                compile(&fields, operation, &[0], |r| {
                    r.profile = Profile::Presto;
                    r.guard = guard;
                })
            };
            let (guarded, unguarded) = (call(Some(1)).unwrap(), call(None).unwrap());
            let (guarded, unguarded) = (guarded.recipe(), unguarded.recipe());
            assert_eq!(guarded.guard, Some(1), "{operation:?}");
            assert_eq!(
                (
                    guarded.operation,
                    guarded.variant,
                    guarded.result_kind,
                    guarded.result_family
                ),
                (
                    unguarded.operation,
                    unguarded.variant,
                    unguarded.result_kind,
                    unguarded.result_family
                ),
                "{operation:?}"
            );
        }
        outside_profile(
            compile(&fields, Operation::XMin, &[0], |r| {
                r.profile = Profile::Presto;
                r.guard = Some(1);
            }),
            "guarded XMin",
        );
    }

    /// `family` as the operand of each admitted operation under Presto.
    fn presto_refuses_operand(family: Family) {
        let mut fields = fields();
        fields[0].families = [family].into();
        for operation in PRESTO {
            outside_profile(
                compile(&fields, operation, &[0], |r| r.profile = Profile::Presto),
                &format!("{operation:?} over {family:?}"),
            );
        }
    }

    #[test]
    fn the_presto_profile_admits_distance_over_point_and_polygon_operands_with_no_variant() {
        let fields = fields();
        for arguments in [[2, 2], [2, 0], [0, 2], [0, 0]] {
            let compiled = compile(&fields, Operation::Distance, &arguments, |r| {
                r.profile = Profile::Presto
            })
            .unwrap();
            let recipe = compiled.recipe();
            assert_eq!(
                (recipe.profile, recipe.operation, recipe.variant),
                (Profile::Presto, Operation::Distance, CallVariant::default()),
                "{arguments:?}"
            );
            assert_eq!(
                (recipe.result_kind, recipe.result_family),
                (FieldKind::Float64, None)
            );
            assert_eq!(
                compiled.plan().semantic_profile_digest(),
                Profile::Presto.digest()
            );
        }
    }

    #[test]
    fn the_presto_profile_refuses_a_distance_operand_outside_point_and_polygon() {
        for family in [
            Family::LineString,
            Family::MultiPoint,
            Family::MultiPolygon,
            Family::GeometryCollection,
        ] {
            let mut fields = fields();
            fields[0].families = [family].into();
            for arguments in [[0, 2], [2, 0], [0, 0]] {
                outside_profile(
                    compile(&fields, Operation::Distance, &arguments, |r| {
                        r.profile = Profile::Presto
                    }),
                    &format!("Distance {arguments:?} over {family:?}"),
                );
            }
        }
    }

    #[test]
    fn a_presto_centroid_result_is_nullable_over_a_non_null_operand() {
        let mut fields = fields();
        for field in &mut fields {
            field.nullable = false;
        }
        for channel in [0, 2] {
            for (profile, nullable) in [(Profile::Postgis, false), (Profile::Presto, true)] {
                let compiled = compile(&fields, Operation::Centroid, &[channel], |r| {
                    r.profile = profile
                })
                .unwrap();
                let call = compiled
                    .plan()
                    .graph()
                    .expressions
                    .iter()
                    .find(|e| {
                        matches!(
                            e.kind,
                            BoundExprKind::Call {
                                operation: Operation::Centroid,
                                ..
                            }
                        )
                    })
                    .unwrap();
                assert_eq!(call.value_type.nullable, nullable, "{profile:?} {channel}");
                assert_eq!(
                    (
                        compiled.recipe().result_kind,
                        compiled.recipe().result_family
                    ),
                    (FieldKind::Geometry, Some(Family::Point))
                );
            }
        }
    }

    #[test]
    fn the_presto_profile_refuses_a_line_operand() {
        presto_refuses_operand(Family::LineString);
    }

    #[test]
    fn the_presto_profile_refuses_a_multipolygon_operand() {
        presto_refuses_operand(Family::MultiPolygon);
    }

    #[test]
    fn the_presto_profile_refuses_a_collection_operand() {
        presto_refuses_operand(Family::GeometryCollection);
    }

    #[test]
    fn unchecked_geometry_compiles_and_the_recipe_carries_its_assurance() {
        let mut fields = fields();
        fields[0].assurance = Assurance::Missing;
        let compiled = compile(&fields, Operation::Distance, &[0, 2], |_| {}).unwrap();
        assert_eq!(
            compiled.recipe().assurance,
            [Assurance::Missing, Assurance::Valid]
        );
    }

    #[test]
    fn each_refusal_names_its_class_and_layer() {
        use RefusalClass::*;
        use RefusalLayer::*;
        let fields = fields();
        let mut line = fields.clone();
        line[0].families = [Family::LineString].into();
        let wide = vec![fields[1].clone(); 4097];
        let cases = [
            (
                compile(&fields, Operation::Area, &[9], |_| {}),
                UnsupportedMeaning,
                Request,
            ),
            (
                compile(&fields, Operation::Area, &[0], |r| r.guard = Some(9)),
                UnsupportedMeaning,
                Request,
            ),
            (
                compile(&fields, Operation::Area, &[3], |_| {}),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::Area, &[0, 2], |_| {}),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::Area, &[0], |r| {
                    r.radius = Some(Radius::Value(1.0))
                }),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::Area, &[0], |r| r.guard = Some(3)),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::Centroid, &[0], |r| r.guard = Some(3)),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::Centroid, &[0], |r| r.guard = Some(0)),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::NPoints, &[0], |r| r.guard = Some(3)),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::NPoints, &[0], |r| r.guard = Some(2)),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&fields, Operation::YMax, &[0], |_| {}),
                MissingCapability,
                Select,
            ),
            (
                compile(&line, Operation::Area, &[0], |_| {}),
                MissingCapability,
                Select,
            ),
            (
                compile(&wide, Operation::Area, &[0], |_| {}),
                ResourceLimit,
                Select,
            ),
        ];
        for (index, (outcome, class, layer)) in cases.into_iter().enumerate() {
            let refusal = outcome.unwrap_err();
            assert_eq!(
                (refusal.class, refusal.layer),
                (class, layer),
                "case {index}: {refusal}"
            );
        }
    }
}

#[cfg(test)]
mod builder_transport_tests {
    use super::*;
    #[test]
    fn fragment_binding_retains_missing_input_cause() {
        let request = ScalarFragmentRequest {
            fields: &[],
            operation: Operation::Area,
            arguments: &[],
            radius: None,
            guard: None,
            profile: Profile::Postgis,
        };
        let refusal = bind(&SchemaSnapshot::default(), &request, None).unwrap_err();
        assert_eq!(refusal.layer, super::super::RefusalLayer::Binder);
        assert_eq!(
            refusal.cause.as_deref(),
            Some(&crate::failure::Cause::Builder(
                crate::engine::EngineError::MissingInput("input".into())
            ))
        );
    }
}
