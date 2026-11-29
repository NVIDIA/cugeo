// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Join fragments: a typed two-input spatial join with its output projection.
use super::{bound, input_schema, Assurance, FieldDeclaration, Profile, Refusal};
use crate::engine::{EngineBuilder, EngineJoin};
use crate::planning::physical::select::{fragment_extent, select_join_fragment};
use cugeo_geometry_plan::{
    catalog::Operation, BoundRelationKind, CanonicalPlan, CompilerLimits, FieldId, SchemaSnapshot,
    SemanticEnvironment,
};

/// One join input: its declared fields and the channel of its join geometry.
#[derive(Clone, Copy, Debug)]
pub struct JoinInput<'a> {
    pub fields: &'a [FieldDeclaration],
    pub geometry: usize,
}

/// One emitted column: `channel` of join input `input` (0 left, 1 right).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub input: usize,
    pub channel: usize,
}

/// `predicate(left geometry, right geometry)` joins the two inputs with
/// `join` semantics; each output row holds `projections` in order, and a
/// projection may repeat.
#[derive(Clone, Copy, Debug)]
pub struct JoinFragmentRequest<'a> {
    pub inputs: [JoinInput<'a>; 2],
    pub predicate: Operation,
    pub join: EngineJoin,
    pub profile: Profile,
    pub projections: &'a [Projection],
}

/// What the embedding executes for a compiled join.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinRecipe {
    pub predicate: Operation,
    pub join: EngineJoin,
    /// The input (0 left, 1 right) whose geometry is the Point operand.
    pub point_input: usize,
    /// The predicate argument position of the Point operand (orientation).
    pub point_operand: usize,
    pub geometry_channels: [usize; 2],
    /// The declared evidence of each input's join geometry.
    pub assurance: [Assurance; 2],
    pub profile: Profile,
    pub projections: Vec<Projection>,
}

/// A compiled join: the verified canonical plan and its recipe. Owns both;
/// borrows nothing from the request.
#[derive(Clone, Debug)]
pub struct CompiledJoin {
    plan: CanonicalPlan,
    recipe: JoinRecipe,
}

impl CompiledJoin {
    pub fn recipe(&self) -> &JoinRecipe {
        &self.recipe
    }
    pub fn plan(&self) -> &CanonicalPlan {
        &self.plan
    }
}

/// Compile a join fragment, or refuse it with its class and layer.
///
/// # Errors
/// Returns a `Refusal` with class, layer and subject for invalid declarations,
/// binder rejection, unsupported execution shape or compiler/resource limits.
pub fn compile_join(request: &JoinFragmentRequest) -> Result<CompiledJoin, Refusal> {
    let mut inputs = Vec::with_capacity(2);
    let mut geometry = [FieldId(0); 2];
    let mut assurance = [Assurance::Missing; 2];
    for (side, input) in request.inputs.iter().enumerate() {
        let name = format!("input{side}");
        let field = input.fields.get(input.geometry).ok_or_else(|| {
            Refusal::request(&name, "the geometry channel is outside the declared fields")
        })?;
        inputs.push(input_schema(
            &name,
            &format!("domain{side}"),
            input.fields,
            Some(input.geometry),
        )?);
        geometry[side] = FieldId(field.id);
        assurance[side] = field.assurance;
    }
    fragment_extent("projections", request.projections.len())?;
    for (index, projection) in request.projections.iter().enumerate() {
        if inputs
            .get(projection.input)
            .and_then(|input| input.fields.get(projection.channel))
            .is_none()
        {
            return Err(Refusal::request(
                format!("projection {index}"),
                "the input or channel is outside the declarations",
            ));
        }
    }
    let schema = SchemaSnapshot {
        version: "fragment".into(),
        inputs,
        ..Default::default()
    };
    let environment = SemanticEnvironment::under(request.profile);
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let left = builder.read("input0")?;
    let right = builder.read("input1")?;
    let point = builder.field(&builder.source_field(&left, geometry[0])?)?;
    let region = builder.field(&builder.source_field(&right, geometry[1])?)?;
    let condition = builder.call(request.predicate, &[&point, &region])?;
    let join = builder.join(&left, &right, request.join, &condition)?;
    let mut values = Vec::with_capacity(request.projections.len());
    for projection in request.projections {
        let field = &schema.inputs[projection.input].fields[projection.channel];
        let source = if projection.input == 0 { &left } else { &right };
        values.push(builder.field(&builder.source_field(source, field.id)?)?);
    }
    let names: Vec<_> = (0..values.len()).map(|i| format!("out{i}")).collect();
    let project: Vec<_> = names.iter().map(String::as_str).zip(&values).collect();
    let root = builder.project(&join, &project)?;
    let plan = bound(builder.bind(&root)?)?;
    let relation = plan
        .graph()
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Join { .. }))
        .map(|relation| relation.id)
        .ok_or_else(|| Refusal::request("JOIN", "the bound plan has no join"))?;
    let decision = select_join_fragment(&plan, relation, request.projections.len())?;
    Ok(CompiledJoin {
        plan,
        recipe: JoinRecipe {
            predicate: decision.operation,
            join: request.join,
            point_input: decision.point_input,
            point_operand: decision.point_operand,
            geometry_channels: request.inputs.map(|input| input.geometry),
            assurance,
            profile: request.profile,
            projections: request.projections.to_vec(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::super::{FieldKind, RefusalClass, RefusalLayer};
    use super::*;
    use cugeo_geometry_plan::Family;

    fn fields(family: Family) -> Vec<FieldDeclaration> {
        let ordinary = |id, kind| FieldDeclaration {
            id,
            kind,
            nullable: true,
            families: Default::default(),
            assurance: Assurance::Missing,
        };
        vec![
            ordinary(902, FieldKind::Text),
            FieldDeclaration {
                id: 73,
                kind: FieldKind::Geometry,
                nullable: true,
                families: [family].into(),
                assurance: Assurance::Valid,
            },
            ordinary(19, FieldKind::Int64),
        ]
    }

    fn compile(
        left: &[FieldDeclaration],
        right: &[FieldDeclaration],
        projections: &[Projection],
        edit: impl FnOnce(&mut JoinFragmentRequest),
    ) -> Result<CompiledJoin, Refusal> {
        let mut request = JoinFragmentRequest {
            inputs: [left, right].map(|fields| JoinInput {
                fields,
                geometry: 1,
            }),
            predicate: Operation::Within,
            join: EngineJoin::Inner,
            profile: Profile::Postgis,
            projections,
        };
        edit(&mut request);
        compile_join(&request)
    }

    #[test]
    fn recipe_carries_orientation_assurance_profile_and_projections() {
        let (left, right) = (fields(Family::Point), fields(Family::Polygon));
        let projections = [
            Projection {
                input: 1,
                channel: 2,
            },
            Projection {
                input: 0,
                channel: 0,
            },
        ];
        let compiled = compile(&left, &right, &projections, |_| {}).unwrap();
        assert_eq!(
            compiled.recipe(),
            &JoinRecipe {
                predicate: Operation::Within,
                join: EngineJoin::Inner,
                point_input: 0,
                point_operand: 0,
                geometry_channels: [1, 1],
                assurance: [Assurance::Valid; 2],
                profile: Profile::Postgis,
                projections: projections.to_vec(),
            }
        );
    }

    #[test]
    fn point_first_intersects_compiles_with_intersects_in_the_recipe() {
        let (left, right) = (fields(Family::Point), fields(Family::Polygon));
        let compiled = compile(&left, &right, &[Projection::default()], |r| {
            r.predicate = Operation::Intersects
        })
        .unwrap();
        let recipe = compiled.recipe();
        assert_eq!(
            (recipe.predicate, recipe.point_input, recipe.point_operand),
            (Operation::Intersects, 0, 0)
        );
    }

    #[test]
    fn unchecked_geometry_compiles_and_the_recipe_carries_its_assurance() {
        let (mut left, right) = (fields(Family::Point), fields(Family::Polygon));
        left[1].assurance = Assurance::Missing;
        let compiled = compile(&left, &right, &[Projection::default()], |_| {}).unwrap();
        assert_eq!(
            compiled.recipe().assurance,
            [Assurance::Missing, Assurance::Valid]
        );
    }

    /// The refusal is the binder's `OperationOutsideProfile`, class
    /// `UnsupportedMeaning`, decided before Select.
    fn outside_profile(outcome: Result<CompiledJoin, Refusal>, case: &str) {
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

    #[test]
    fn the_presto_profile_compiles_within_contains_and_intersects_of_a_point_and_a_polygon() {
        let (left, right) = (fields(Family::Point), fields(Family::Polygon));
        // ST_Within(point, polygon), and ST_Contains(polygon, point) as the
        // embedding states it with the Point input first: both bind as
        // spatial:contains(polygon, point). ST_Intersects(point, polygon)
        // binds as itself.
        for (predicate, bound_as) in [
            (Operation::Within, Operation::Contains),
            (Operation::Intersects, Operation::Intersects),
        ] {
            let compiled = compile(&left, &right, &[Projection::default()], |r| {
                r.predicate = predicate;
                r.profile = Profile::Presto
            })
            .unwrap();
            let recipe = compiled.recipe();
            assert_eq!(
                (
                    recipe.profile,
                    recipe.predicate,
                    recipe.point_input,
                    recipe.point_operand
                ),
                (Profile::Presto, predicate, 0, 0)
            );
            assert_eq!(
                compiled.plan().semantic_profile_digest(),
                Profile::Presto.digest()
            );
            assert!(
                compiled.plan().graph().expressions.iter().any(|e| matches!(
                    e.kind,
                    cugeo_geometry_plan::BoundExprKind::Call { operation, .. } if operation == bound_as
                )),
                "{predicate:?}"
            );
        }
        // ST_Contains(polygon, point) and ST_Intersects(polygon, point) over a
        // Polygon input first are within the profile; Select refuses their
        // input order under every profile.
        for predicate in [Operation::Contains, Operation::Intersects] {
            let refusal = compile(&right, &left, &[Projection::default()], |r| {
                r.predicate = predicate;
                r.profile = Profile::Presto;
            })
            .unwrap_err();
            assert_eq!(
                (refusal.class, refusal.layer),
                (RefusalClass::MissingCapability, RefusalLayer::Select),
                "{predicate:?}: {refusal}"
            );
        }
    }

    #[test]
    fn the_presto_profile_refuses_every_other_predicate_and_orientation() {
        let (left, right) = (fields(Family::Point), fields(Family::Polygon));
        for predicate in [Operation::Covers, Operation::CoveredBy] {
            outside_profile(
                compile(&left, &right, &[Projection::default()], |r| {
                    r.predicate = predicate;
                    r.profile = Profile::Presto;
                }),
                &format!("{predicate:?}"),
            );
        }
        for (predicate, inputs) in [
            (Operation::Contains, [&left, &right]),
            (Operation::Within, [&right, &left]),
        ] {
            outside_profile(
                compile(inputs[0], inputs[1], &[Projection::default()], |r| {
                    r.predicate = predicate;
                    r.profile = Profile::Presto;
                }),
                &format!("{predicate:?} Polygon within Point"),
            );
        }
        for predicate in [Operation::Within, Operation::Intersects] {
            for family in [Family::MultiPolygon, Family::Point] {
                let mut region = fields(Family::Polygon);
                region[1].families.insert(family);
                outside_profile(
                    compile(&left, &region, &[Projection::default()], |r| {
                        r.predicate = predicate;
                        r.profile = Profile::Presto
                    }),
                    &format!("{predicate:?} over a Polygon or {family:?}"),
                );
            }
        }
        for (first, second) in [(&right, &right), (&left, &left)] {
            outside_profile(
                compile(first, second, &[Projection::default()], |r| {
                    r.predicate = Operation::Intersects;
                    r.profile = Profile::Presto
                }),
                "Intersects of two Polygons or two Points",
            );
        }
    }

    #[test]
    fn each_refusal_names_its_class_and_layer() {
        use RefusalClass::*;
        use RefusalLayer::*;
        let (left, right) = (fields(Family::Point), fields(Family::Polygon));
        let projection = [Projection::default()];
        let mut duplicate = left.clone();
        duplicate[2].id = duplicate[0].id;
        let mut facts = left.clone();
        facts[0].assurance = Assurance::Valid;
        let wide = vec![left[0].clone(); 4097];
        let projections = vec![Projection::default(); 4097];
        let reversed = |r: &mut JoinFragmentRequest| r.inputs.swap(0, 1);
        let cases: Vec<(Result<CompiledJoin, Refusal>, RefusalClass, RefusalLayer)> = vec![
            (
                compile(&duplicate, &right, &projection, |_| {}),
                UnsupportedMeaning,
                Request,
            ),
            (
                compile(&facts, &right, &projection, |_| {}),
                UnsupportedMeaning,
                Request,
            ),
            (
                compile(&left, &right, &projection, |r| r.inputs[0].geometry = 3),
                UnsupportedMeaning,
                Request,
            ),
            (
                compile(
                    &left,
                    &right,
                    &[Projection {
                        input: 2,
                        channel: 0,
                    }],
                    |_| {},
                ),
                UnsupportedMeaning,
                Request,
            ),
            (
                compile(&left, &right, &projection, |r| r.inputs[0].geometry = 0),
                UnsupportedMeaning,
                Binder,
            ),
            (
                compile(&left, &right, &projection, |r| r.join = EngineJoin::Left),
                MissingCapability,
                Select,
            ),
            (
                compile(&left, &right, &projection, |r| {
                    reversed(r);
                    r.predicate = Operation::Intersects
                }),
                MissingCapability,
                Select,
            ),
            (
                compile(&left, &right, &projection, reversed),
                MissingCapability,
                Select,
            ),
            (
                compile(&left, &right, &projection, |r| {
                    r.predicate = Operation::Contains
                }),
                MissingCapability,
                Select,
            ),
            (
                compile(&left, &right, &[], |_| {}),
                MissingCapability,
                Select,
            ),
            (
                compile(&wide, &right, &projection, |_| {}),
                ResourceLimit,
                Select,
            ),
            (
                compile(&left, &right, &projections, |_| {}),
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
            assert!(!refusal.subject.is_empty() && !refusal.reason.is_empty());
        }
    }
}
