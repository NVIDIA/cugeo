// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `cugeo/geometry/function.h`: scalar request decoding, the compiled handle
//! and its recipe.
use crate::abi::{self, Diagnostic, Failure, Field, Misuse, INVALID_ARGUMENT, SUCCESS};
use crate::fragment::fields;
use cugeo_geometry_execution::fragment::{
    compile_scalar, CompiledScalar, Radius, ScalarFragmentRequest,
};
use cugeo_geometry_plan::{catalog::Operation, CallVariant, EmptyResult, RingClosure};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub struct_size: u32,
    pub fields: *const Field,
    pub field_count: u32,
    pub operation: u32,
    pub argument_count: u32,
    pub arguments: [u32; 2],
    pub guard_channel: u32,
    pub radius_state: u32,
    pub radius: f64,
    pub profile: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Recipe {
    pub operation: u32,
    pub argument_count: u32,
    pub arguments: [u32; 2],
    pub families: [u32; 2],
    pub assurance: [u32; 2],
    pub result_kind: u32,
    pub result_family: u32,
    pub guard_channel: u32,
    pub radius_state: u32,
    pub radius: f64,
    pub profile: u32,
    pub variant: u32,
}

/// A compiled scalar call and its recipe in ABI form.
pub struct Compiled {
    compiled: CompiledScalar,
    recipe: Recipe,
}

impl Compiled {
    pub fn plan(&self) -> &cugeo_geometry_plan::CanonicalPlan {
        self.compiled.plan()
    }
}

const OPERATIONS: [Operation; 6] = [
    Operation::Area,
    Operation::Centroid,
    Operation::Distance,
    Operation::XMin,
    Operation::NPoints,
    Operation::DWithin,
];

const NO_GUARD: u32 = u32::MAX;

/// `CuGeoGeometryFunctionVariant` of a compiled call's variant, which differs
/// from the catalog's in at most one family (`Profile::variant`).
fn variant_code(variant: CallVariant) -> u32 {
    match variant {
        CallVariant {
            ring_closure: RingClosure::Omitted,
            ..
        } => 1,
        CallVariant {
            empty_result: EmptyResult::Null,
            ..
        } => 2,
        _ => 0,
    }
}

fn compile(request: &Request) -> Result<Compiled, Failure> {
    if request.struct_size as usize != std::mem::size_of::<Request>() {
        return Err(Misuse("struct_size differs from sizeof(CuGeoGeometryFunctionRequest)").into());
    }
    let operation = *OPERATIONS
        .get((request.operation as usize).wrapping_sub(1))
        .ok_or(Misuse("undefined scalar operation"))?;
    let count = request.argument_count as usize;
    if count > 2 || request.arguments[count..].iter().any(|slot| *slot != 0) {
        return Err(
            Misuse("argument_count exceeds 2 or an unused argument slot is not zero").into(),
        );
    }
    let radius = match request.radius_state {
        0 | 1 if request.radius.to_bits() != 0 => {
            return Err(Misuse("an absent or NULL radius is not zero").into())
        }
        0 => None,
        1 => Some(Radius::Null),
        2 => Some(Radius::Value(request.radius)),
        _ => return Err(Misuse("undefined radius state").into()),
    };
    let profile = abi::profile(request.profile)?;
    let declared = fields(request.fields, request.field_count, "input")?;
    let arguments: Vec<usize> = request.arguments[..count]
        .iter()
        .map(|channel| *channel as usize)
        .collect();
    let compiled = compile_scalar(&ScalarFragmentRequest {
        fields: &declared,
        operation,
        arguments: &arguments,
        radius,
        guard: (request.guard_channel != NO_GUARD).then_some(request.guard_channel as usize),
        profile,
    })?;
    let recipe = compiled.recipe();
    let recipe = Recipe {
        operation: OPERATIONS
            .iter()
            .position(|o| *o == recipe.operation)
            .unwrap() as u32
            + 1,
        argument_count: request.argument_count,
        arguments: request.arguments,
        families: recipe.families.map(abi::family_code),
        assurance: recipe.assurance.map(abi::assurance_code),
        result_kind: abi::kind_code(recipe.result_kind),
        result_family: abi::family_code(recipe.result_family),
        guard_channel: request.guard_channel,
        radius_state: request.radius_state,
        radius: request.radius,
        profile: abi::profile_code(recipe.profile),
        variant: variant_code(recipe.variant),
    };
    Ok(Compiled { compiled, recipe })
}

/// # Safety
/// `request` and its fields follow `cugeo/geometry/function.h`: NULL or aligned
/// and immutable for the call. `output` and `diagnostic` are NULL or
/// non-overlapping writable storage.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_function_compile(
    request: *const Request,
    output: *mut *mut Compiled,
    diagnostic: *mut Diagnostic,
) -> i32 {
    unsafe { abi::compile(request, output, diagnostic, compile) }
}

/// # Safety
/// `function` is NULL or a live handle; `recipe` is NULL or writable storage.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_function_recipe(
    function: *const Compiled,
    recipe: *mut Recipe,
) -> i32 {
    if recipe.is_null() {
        return INVALID_ARGUMENT;
    }
    unsafe { recipe.write(Recipe::default()) };
    let Some(function) = (unsafe { function.as_ref() }) else {
        return INVALID_ARGUMENT;
    };
    unsafe { recipe.write(function.recipe) };
    SUCCESS
}

/// # Safety
/// Release NULL or a unique live handle exactly once, after all recipe readers.
#[no_mangle]
pub unsafe extern "C" fn cugeo_geometry_function_release(function: *mut Compiled) {
    if !function.is_null() {
        drop(unsafe { Box::from_raw(function) });
    }
}
