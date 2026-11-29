// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared ABI pieces of `cugeo/geometry/fragment.h`: statuses, the diagnostic,
//! field declarations and the guarded compile entry. Decoding maps ABI codes to
//! `cugeo_geometry_execution::fragment` types and rejects only ABI misuse.
use cugeo_geometry_execution::fragment::{
    fragment_extent, Assurance, FieldDeclaration, FieldKind, Profile, Refusal, RefusalClass,
    RefusalLayer,
};
use cugeo_geometry_plan::Family;

pub const SUCCESS: i32 = 0;
pub const INVALID_ARGUMENT: i32 = 1;
pub const UNSUPPORTED_MEANING: i32 = 2;
pub const MISSING_CAPABILITY: i32 = 3;
pub const RESOURCE_LIMIT: i32 = 4;
pub const INTERNAL: i32 = 5;

pub const LAYER_NONE: u32 = 0;
pub const LAYER_REQUEST: u32 = 1;
pub const LAYER_BINDER: u32 = 2;
pub const LAYER_SELECT: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Diagnostic {
    pub struct_size: u32,
    pub status: i32,
    pub layer: u32,
    pub subject: [u8; 128],
    pub reason: [u8; 884],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Field {
    pub id: u32,
    pub kind: u32,
    pub nullable: u32,
    pub family_mask: u32,
    pub assurance: u32,
}

/// ABI misuse; the compile entry reports it as `INVALID_ARGUMENT`.
#[derive(Debug)]
pub struct Misuse(pub &'static str);

/// A compile failure: ABI misuse, a classified refusal or a caught panic.
#[derive(Debug)]
pub enum Failure {
    Misuse(Misuse),
    Refusal(Refusal),
    Panic,
}

impl From<Misuse> for Failure {
    fn from(misuse: Misuse) -> Self {
        Self::Misuse(misuse)
    }
}

impl From<Refusal> for Failure {
    fn from(refusal: Refusal) -> Self {
        Self::Refusal(refusal)
    }
}

/// # Errors
/// Returns `Misuse` unless the value is 0 or 1.
pub fn flag(value: u32, name: &'static str) -> Result<bool, Misuse> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Misuse(name)),
    }
}

/// # Errors
/// Returns `Misuse` for an undefined profile code.
pub fn profile(code: u32) -> Result<Profile, Misuse> {
    match code {
        1 => Ok(Profile::Postgis),
        2 => Ok(Profile::Presto),
        _ => Err(Misuse("undefined profile")),
    }
}

pub const fn profile_code(profile: Profile) -> u32 {
    match profile {
        Profile::Postgis => 1,
        Profile::Presto => 2,
    }
}

pub fn kind_code(kind: FieldKind) -> u32 {
    match kind {
        FieldKind::Boolean => 1,
        FieldKind::Int32 => 2,
        FieldKind::Int64 => 3,
        FieldKind::Float64 => 4,
        FieldKind::Text => 5,
        FieldKind::Binary => 6,
        FieldKind::Geometry => 7,
    }
}

const FAMILIES: [Family; 7] = [
    Family::Point,
    Family::LineString,
    Family::Polygon,
    Family::MultiPoint,
    Family::MultiLineString,
    Family::MultiPolygon,
    Family::GeometryCollection,
];

pub fn family_code(family: Option<Family>) -> u32 {
    family.map_or(0, |family| {
        FAMILIES.iter().position(|f| *f == family).unwrap() as u32 + 1
    })
}

pub fn assurance_code(assurance: Assurance) -> u32 {
    match assurance {
        Assurance::Missing => 0,
        Assurance::Valid => 1,
        Assurance::Invalid => 2,
    }
}

/// # Errors
/// Returns `Misuse` for an undefined kind/assurance, invalid family bits or nullability.
pub fn field(field: &Field) -> Result<FieldDeclaration, Misuse> {
    let kind = match field.kind {
        1 => FieldKind::Boolean,
        2 => FieldKind::Int32,
        3 => FieldKind::Int64,
        4 => FieldKind::Float64,
        5 => FieldKind::Text,
        6 => FieldKind::Binary,
        7 => FieldKind::Geometry,
        _ => return Err(Misuse("undefined field kind")),
    };
    if field.family_mask & !((1 << FAMILIES.len()) - 1) != 0 {
        return Err(Misuse("undefined geometry family mask bits"));
    }
    let families = FAMILIES
        .iter()
        .enumerate()
        .filter(|(bit, _)| field.family_mask & (1 << bit) != 0)
        .map(|(_, family)| *family)
        .collect();
    Ok(FieldDeclaration {
        id: field.id,
        kind,
        nullable: flag(field.nullable, "nullable is not 0 or 1")?,
        families,
        assurance: match field.assurance {
            0 => Assurance::Missing,
            1 => Assurance::Valid,
            2 => Assurance::Invalid,
            _ => return Err(Misuse("assurance is not 0, 1 or 2")),
        },
    })
}

/// The `count` elements at `data`; zero count permits NULL.
///
/// # Safety
/// A non-NULL `data` points at `count` initialized, aligned elements that
/// stay immutable for the returned lifetime.
///
/// # Errors
/// Returns `Misuse` when `data` is NULL and `count` is nonzero.
pub unsafe fn span<'a, T>(data: *const T, count: u32) -> Result<&'a [T], Misuse> {
    match (data.is_null(), count) {
        (_, 0) => Ok(&[]),
        (true, _) => Err(Misuse("NULL array with a nonzero count")),
        (false, count) => Ok(unsafe { std::slice::from_raw_parts(data, count as usize) }),
    }
}

/// [`span`] after Select's extent bound on `count`, so an oversized list is
/// refused before anything is copied.
///
/// # Safety
/// As for [`span`].
///
/// # Errors
/// Returns a resource-limit refusal above the fragment extent bound, or
/// `Misuse` for a NULL pointer with nonzero count.
pub unsafe fn bounded_span<'a, T>(
    data: *const T,
    count: u32,
    subject: &str,
) -> Result<&'a [T], Failure> {
    fragment_extent(subject, count as usize).map_err(Refusal::from)?;
    Ok(unsafe { span(data, count) }?)
}

fn copy(destination: &mut [u8], text: &str) {
    let mut end = text.len().min(destination.len() - 1);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    destination[..end].copy_from_slice(&text.as_bytes()[..end]);
    destination[end..].fill(0);
}

fn status(class: RefusalClass) -> i32 {
    match class {
        RefusalClass::UnsupportedMeaning => UNSUPPORTED_MEANING,
        RefusalClass::MissingCapability => MISSING_CAPABILITY,
        RefusalClass::ResourceLimit => RESOURCE_LIMIT,
    }
}

fn layer(layer: RefusalLayer) -> u32 {
    match layer {
        RefusalLayer::Request => LAYER_REQUEST,
        RefusalLayer::Binder => LAYER_BINDER,
        RefusalLayer::Select => LAYER_SELECT,
    }
}

/// Run `compile` on `request`, publish its handle through `output` and
/// report through `diagnostic`. A non-NULL `output` is NULL on every status
/// but `SUCCESS`, including a rejected diagnostic. A panic becomes `INTERNAL`.
///
/// # Safety
/// `request` is NULL or a live request; `output` is NULL or writable;
/// `diagnostic` is NULL or writable storage whose first field is its size.
pub unsafe fn compile<R: std::panic::RefUnwindSafe, H>(
    request: *const R,
    output: *mut *mut H,
    diagnostic: *mut Diagnostic,
    compile: impl FnOnce(&R) -> Result<H, Failure> + std::panic::UnwindSafe,
) -> i32 {
    if !output.is_null() {
        unsafe { output.write(std::ptr::null_mut()) };
    }
    let diagnostic = if diagnostic.is_null() {
        None
    } else if unsafe { diagnostic.cast::<u32>().read() } as usize
        != std::mem::size_of::<Diagnostic>()
    {
        return INVALID_ARGUMENT;
    } else {
        Some(unsafe { &mut *diagnostic })
    };
    let outcome = if output.is_null() {
        Err(Failure::Misuse(Misuse("NULL handle output")))
    } else if request.is_null() {
        Err(Failure::Misuse(Misuse("NULL request")))
    } else {
        let request = unsafe { &*request };
        cugeo_geometry_execution::contain_panic(move || compile(request))
            .unwrap_or(Err(Failure::Panic))
    };
    let (code, layer_code, subject, reason) = match outcome {
        Ok(handle) => {
            unsafe { output.write(Box::into_raw(Box::new(handle))) };
            (SUCCESS, LAYER_NONE, String::new(), String::new())
        }
        Err(Failure::Panic) => (
            INTERNAL,
            LAYER_NONE,
            "library".into(),
            "the fragment compiler panicked".into(),
        ),
        Err(Failure::Misuse(Misuse(reason))) => (
            INVALID_ARGUMENT,
            LAYER_NONE,
            "request".into(),
            reason.into(),
        ),
        Err(Failure::Refusal(refusal)) => (
            status(refusal.class),
            layer(refusal.layer),
            refusal.subject,
            refusal.reason,
        ),
    };
    if let Some(diagnostic) = diagnostic {
        diagnostic.status = code;
        diagnostic.layer = layer_code;
        copy(&mut diagnostic.subject, &subject);
        copy(&mut diagnostic.reason, &reason);
    }
    code
}
