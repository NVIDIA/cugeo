// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The join half of `cugeo/geometry/fragment.h`: request decoding, the compiled
//! handle and its recipe.
use crate::abi::{self, Diagnostic, Failure, Field, Misuse, INVALID_ARGUMENT, SUCCESS};
use cugeo_geometry_execution::engine::EngineJoin;
use cugeo_geometry_execution::fragment::{
    compile_join, CompiledJoin, FieldDeclaration, JoinFragmentRequest, JoinInput,
    Projection as FragmentProjection,
};
use cugeo_geometry_plan::catalog::Operation;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Input {
    pub fields: *const Field,
    pub count: u32,
    pub geometry_channel: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub input: u32,
    pub channel: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub struct_size: u32,
    pub inputs: [Input; 2],
    pub operation: u32,
    pub join_kind: u32,
    pub profile: u32,
    pub projections: *const Projection,
    pub projection_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recipe {
    pub operation: u32,
    pub join_kind: u32,
    pub operand_order: u32,
    pub point_input: u32,
    pub profile: u32,
    pub geometry_channels: [u32; 2],
    pub assurance: [u32; 2],
    pub projection_count: u32,
}

/// A compiled join and its recipe in ABI form.
pub struct Compiled {
    compiled: CompiledJoin,
    recipe: Recipe,
    projections: Vec<Projection>,
}

const PREDICATES: [Operation; 5] = [
    Operation::Intersects,
    Operation::Contains,
    Operation::Within,
    Operation::Covers,
    Operation::CoveredBy,
];

fn predicate_code(operation: Operation) -> u32 {
    PREDICATES.iter().position(|p| *p == operation).unwrap() as u32 + 1
}

pub(crate) fn fields(
    input: *const Field,
    count: u32,
    name: &str,
) -> Result<Vec<FieldDeclaration>, Failure> {
    Ok(
        unsafe { abi::bounded_span(input, count, &format!("{name} fields")) }?
            .iter()
            .map(abi::field)
            .collect::<Result<_, _>>()?,
    )
}

fn compile(request: &Request) -> Result<Compiled, Failure> {
    if request.struct_size as usize != std::mem::size_of::<Request>() {
        return Err(Misuse("struct_size differs from sizeof(CuGeoGeometryFragmentRequest)").into());
    }
    let predicate = *PREDICATES
        .get((request.operation as usize).wrapping_sub(1))
        .ok_or(Misuse("undefined predicate"))?;
    let join = match request.join_kind {
        0 => EngineJoin::Inner,
        1 => EngineJoin::Left,
        _ => return Err(Misuse("undefined join kind").into()),
    };
    let profile = abi::profile(request.profile)?;
    let declared = [
        fields(request.inputs[0].fields, request.inputs[0].count, "input0")?,
        fields(request.inputs[1].fields, request.inputs[1].count, "input1")?,
    ];
    let projections =
        unsafe { abi::bounded_span(request.projections, request.projection_count, "projections") }?
            .to_vec();
    let decoded: Vec<_> = projections
        .iter()
        .map(|p| FragmentProjection {
            input: p.input as usize,
            channel: p.channel as usize,
        })
        .collect();
    let compiled = compile_join(&JoinFragmentRequest {
        inputs: [0, 1].map(|side| JoinInput {
            fields: &declared[side],
            geometry: request.inputs[side].geometry_channel as usize,
        }),
        predicate,
        join,
        profile,
        projections: &decoded,
    })?;
    let recipe = compiled.recipe();
    let recipe = Recipe {
        operation: predicate_code(recipe.predicate),
        join_kind: match recipe.join {
            EngineJoin::Inner => 0,
            EngineJoin::Left => 1,
        },
        operand_order: recipe.point_operand as u32,
        point_input: recipe.point_input as u32,
        profile: abi::profile_code(recipe.profile),
        geometry_channels: recipe.geometry_channels.map(|channel| channel as u32),
        assurance: recipe.assurance.map(abi::assurance_code),
        projection_count: recipe.projections.len() as u32,
    };
    Ok(Compiled {
        compiled,
        recipe,
        projections,
    })
}

impl Compiled {
    pub fn plan(&self) -> &cugeo_geometry_plan::CanonicalPlan {
        self.compiled.plan()
    }
}

/// # Safety
/// `request` and its arrays follow `cugeo/geometry/fragment.h`: NULL or aligned
/// and immutable for the call. `output` and `diagnostic` are NULL or
/// non-overlapping writable storage.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_fragment_compile(
    request: *const Request,
    output: *mut *mut Compiled,
    diagnostic: *mut Diagnostic,
) -> i32 {
    unsafe { abi::compile(request, output, diagnostic, compile) }
}

/// # Safety
/// `fragment` is NULL or a live handle; `recipe` is NULL or writable storage.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_fragment_recipe(
    fragment: *const Compiled,
    recipe: *mut Recipe,
) -> i32 {
    if recipe.is_null() {
        return INVALID_ARGUMENT;
    }
    unsafe { recipe.write(Recipe::default()) };
    let Some(fragment) = (unsafe { fragment.as_ref() }) else {
        return INVALID_ARGUMENT;
    };
    unsafe { recipe.write(fragment.recipe) };
    SUCCESS
}

/// # Safety
/// `fragment` is NULL or a live handle; `projection` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_fragment_projection(
    fragment: *const Compiled,
    index: u32,
    projection: *mut Projection,
) -> i32 {
    if projection.is_null() {
        return INVALID_ARGUMENT;
    }
    unsafe { projection.write(Projection::default()) };
    let Some(value) = (unsafe { fragment.as_ref() })
        .and_then(|fragment| fragment.projections.get(index as usize))
    else {
        return INVALID_ARGUMENT;
    };
    unsafe { projection.write(*value) };
    SUCCESS
}

/// # Safety
/// Release NULL or a unique live handle exactly once, after all recipe readers.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_fragment_release(fragment: *mut Compiled) {
    if !fragment.is_null() {
        drop(unsafe { Box::from_raw(fragment) });
    }
}
