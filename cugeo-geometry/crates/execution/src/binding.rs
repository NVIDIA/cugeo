// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geometry declaration checks over decoded Points/Zones batches, and the
//! caller's explicit reference XY profile assurance. Checks may scan buffers.
use crate::{Points, Zones};
use cugeo_geometry_plan::*;
use std::{collections::BTreeSet, fmt};
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingCode {
    IncompatibleInput,
    InvalidBinding,
}
#[derive(Clone, Debug)]
pub struct BindingError {
    pub code: BindingCode,
    pub detail: String,
}
impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "backend admission {:?}: {}", self.code, self.detail)
    }
}
impl std::error::Error for BindingError {}
fn fail(code: BindingCode, detail: impl ToString) -> BindingError {
    BindingError {
        code,
        detail: detail.to_string(),
    }
}
/// Check the caller's explicit reference XY profile assurance for a decoded
/// point/region pair. It does not validate topology: the caller establishes
/// valid geometry under pinned reference XY semantics, and this string is its
/// bounded, nonempty provenance.
pub(crate) fn check_profile_provenance(provenance: &str) -> Result<(), BindingError> {
    if provenance.trim().is_empty() || provenance.len() > 4096 {
        return Err(fail(
            BindingCode::InvalidBinding,
            "bounded, nonempty assurance provenance required",
        ));
    }
    Ok(())
}
#[derive(Clone, Debug)]
struct GeometryFacts {
    families: BTreeSet<Family>,
    axes: BTreeSet<Axes>,
    has_null: bool,
    has_empty: bool,
    srid: i32,
}
fn axis(dim: u8) -> Result<Axes, BindingError> {
    match dim {
        0 => Ok(Axes::XY),
        1 => Ok(Axes::XYZ),
        2 => Ok(Axes::XYM),
        3 => Ok(Axes::XYZM),
        _ => Err(fail(
            BindingCode::IncompatibleInput,
            "invalid dimension descriptor",
        )),
    }
}
fn point_facts(p: &Points) -> Result<GeometryFacts, BindingError> {
    let mut facts = GeometryFacts {
        families: BTreeSet::new(),
        axes: BTreeSet::new(),
        has_null: false,
        has_empty: false,
        srid: p.srid(),
    };
    for (i, &state) in p.states().iter().enumerate() {
        match state {
            0 => facts.has_null = true,
            1 => facts.has_empty = true,
            2 => {}
            _ => return Err(fail(BindingCode::IncompatibleInput, "point state")),
        }
        if state != 0 {
            facts.families.insert(Family::Point);
            facts.axes.insert(axis(p.dimensions()[i])?);
        }
    }
    Ok(facts)
}
fn zone_facts(z: &Zones) -> Result<GeometryFacts, BindingError> {
    let mut facts = GeometryFacts {
        families: BTreeSet::new(),
        axes: BTreeSet::new(),
        has_null: false,
        has_empty: false,
        srid: z.srid(),
    };
    // Rust ingestion establishes offset bounds/monotonicity and owned span sizes.
    // Native admission additionally checks every stored XY and ring closure/size.
    for c in z.coordinates().chunks_exact(4) {
        if !c[0].is_finite() || !c[1].is_finite() {
            return Err(fail(
                BindingCode::IncompatibleInput,
                "zone coordinates fail native finite-XY admission",
            ));
        }
    }
    for ring in z.ring_coordinates().windows(2) {
        let (a, b) = (ring[0] as usize, ring[1] as usize);
        if b - a < 4
            || z.coordinates()[a * 4] != z.coordinates()[(b - 1) * 4]
            || z.coordinates()[a * 4 + 1] != z.coordinates()[(b - 1) * 4 + 1]
        {
            return Err(fail(
                BindingCode::IncompatibleInput,
                "zone ring fails native closure/size admission",
            ));
        }
    }
    for (i, &state) in z.states().iter().enumerate() {
        let (a, b) = (z.row_parts()[i] as usize, z.row_parts()[i + 1] as usize);
        if state != 2 && a != b {
            return Err(fail(
                BindingCode::IncompatibleInput,
                "native empty/null zone encoding is incompatible",
            ));
        }
        match state {
            0 => facts.has_null = true,
            1 => facts.has_empty = true,
            2 => {
                if z.part_rings()[a] == z.part_rings()[b] {
                    facts.has_empty = true;
                }
            }
            _ => return Err(fail(BindingCode::IncompatibleInput, "zone state")),
        }
        if state != 0 {
            let family = match z.families()[i] {
                3 => Family::Polygon,
                6 => Family::MultiPolygon,
                _ => return Err(fail(BindingCode::IncompatibleInput, "zone family")),
            };
            facts.families.insert(family);
            facts.axes.insert(axis(z.dimensions()[i])?);
        }
    }
    Ok(facts)
}
/// Whether observed geometry facts reconcile with a declared geometry type.
/// The rejection reason is the returned message.
fn check_type(ty: &ValueType, facts: &GeometryFacts) -> Result<(), &'static str> {
    let DataType::Geometry(g) = &ty.data else {
        return Err("geometry declaration required");
    };
    if !facts.families.is_subset(&g.families)
        || !facts.axes.is_subset(&g.axes)
        || (!ty.nullable && facts.has_null)
        || (!g.may_be_empty && facts.has_empty)
    {
        return Err("observed families/dimensions/NULL/empty facts contradict declarations");
    }
    let expected = GeometryType::planar(Family::all());
    for p in &g.properties {
        if !p.affects_meaning {
            continue;
        }
        if p.id == "spatial:crs" {
            let matches = match &p.value {
                PropertyState::Unknown => true,
                PropertyState::Absent => facts.srid == 0,
                PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                    producer,
                    identity,
                }))) => producer == "postgis:srid" && identity == &facts.srid.to_string(),
                _ => false,
            };
            if Some(p.definition_digest) != cugeo_geometry_plan::property_digest(&p.id) || !matches
            {
                return Err(
                    "CRS declaration cannot be reconciled with native PostGIS SRID binding",
                );
            }
        } else {
            let Some(contract) = expected
                .properties
                .iter()
                .find(|q| q.id == p.id && q.definition_digest == p.definition_digest)
            else {
                return Err("additional semantic property has no backend interpretation contract");
            };
            if p.value != contract.value {
                return Err("semantic property differs from pinned PostGIS XY profile");
            }
        }
    }
    // Missing interpretation fields cannot be replaced with convenient defaults.
    for p in expected.properties {
        if !g
            .properties
            .iter()
            .any(|q| q.id == p.id && q.affects_meaning)
        {
            return Err("required interpretation property is absent from declaration");
        }
    }
    Ok(())
}

pub(crate) fn point_declaration_matches(points: &Points, value_type: &ValueType) -> bool {
    crate::batch::check_identity(points.identity).is_ok()
        && point_facts(points).is_ok_and(|facts| check_type(value_type, &facts).is_ok())
}

pub(crate) fn zone_declaration_matches(zones: &Zones, value_type: &ValueType) -> bool {
    crate::batch::check_identity(zones.identity).is_ok()
        && zone_facts(zones).is_ok_and(|facts| check_type(value_type, &facts).is_ok())
}
