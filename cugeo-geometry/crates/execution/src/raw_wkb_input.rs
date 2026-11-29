// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict raw-WKB adaptation into generic relational inputs.
//!
//! Ordinary columns remain independently owned by caller-supplied
//! [`crate::data::BoundTable`] values. This module decodes borrowed point and
//! region WKB once, validates the declared geometry profile, and attaches each
//! decoded geometry column as a sidecar in a generic [`crate::data::BoundInput`].
//! It does not add a bytea expression or WKB operation to a GPU program.

use crate::{
    binding::{check_profile_provenance, BindingError},
    data::{
        BoundGeometryColumn, BoundInput, BoundInputError, BoundTable, GeometryBindingError,
        GeometryValues,
    },
    Error, PointBuilder, ZoneBuilder,
};
use cugeo_geometry_plan::Field;
use std::{error::Error as StdError, fmt};

/// Caller declarations for the exact decoded geometry versions: the profile
/// provenance, and for each column an optional VALID declaration with its
/// provenance. An undeclared column is MISSING; each operation decides
/// whether it requires VALID.
///
/// These strings are provenance. Decoding does not infer, validate, or repair
/// planar topology validity.
#[derive(Clone, Copy, Debug)]
pub struct RawWkbValidity<'a> {
    point: Option<&'a str>,
    region: Option<&'a str>,
    profile: &'a str,
}

impl<'a> RawWkbValidity<'a> {
    /// Neither column declared VALID, under profile provenance `profile`.
    pub const fn new(profile: &'a str) -> Self {
        Self {
            point: None,
            region: None,
            profile,
        }
    }

    /// Declares the decoded point column VALID with provenance `reason`.
    pub const fn point_valid(self, reason: &'a str) -> Self {
        Self {
            point: Some(reason),
            ..self
        }
    }

    /// Declares the decoded region column VALID with provenance `reason`.
    pub const fn region_valid(self, reason: &'a str) -> Self {
        Self {
            region: Some(reason),
            ..self
        }
    }
}

/// Stable stage at which raw-WKB input composition failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawWkbInputStage {
    PointDecode,
    RegionDecode,
    PointFinalize,
    RegionFinalize,
    PointValidityDeclaration,
    RegionValidityDeclaration,
    ProfileDeclaration,
    PointGeometryBinding,
    RegionGeometryBinding,
    PointInputComposition,
    RegionInputComposition,
}

/// Bounded error context for source decoding and generic input composition.
#[derive(Debug)]
pub struct RawWkbInputError {
    stage: RawWkbInputStage,
    row: Option<usize>,
    detail: String,
}

impl RawWkbInputError {
    fn at(stage: RawWkbInputStage, row: Option<usize>, error: impl fmt::Display) -> Self {
        Self {
            stage,
            row,
            detail: error.to_string(),
        }
    }

    pub const fn stage(&self) -> RawWkbInputStage {
        self.stage
    }

    pub const fn row(&self) -> Option<usize> {
        self.row
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for RawWkbInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "raw WKB input failed during {:?}", self.stage)?;
        if let Some(row) = self.row {
            write!(formatter, " at row {row}")?;
        }
        write!(formatter, ": {}", self.detail)
    }
}

impl StdError for RawWkbInputError {}

/// A point input and region input retaining decoded geometry and every ordinary
/// attribute buffer owned by the supplied tables.
#[derive(Debug)]
pub struct RawWkbInputPair {
    point: BoundInput,
    region: BoundInput,
}

impl RawWkbInputPair {
    /// Decode raw WKB and attach it to independently owned attribute tables.
    ///
    /// Each table's row domain is authoritative for alignment. Point and region
    /// WKB are borrowed only for this call; successful output owns the decoded
    /// geometry. Region keys, names, and later attributes stay in `region_table`
    /// and are never copied into the geometry representation.
    #[allow(clippy::too_many_arguments)]
    /// # Errors
    /// Returns `RawWkbInputError` with stage and row where available for WKB
    /// decode, finalization, validity/profile declaration or input binding failures.
    pub fn try_from_wkb<'a, P, R>(
        point_table: BoundTable,
        point_geometry: Field,
        point_srid: i32,
        point_wkb: P,
        region_table: BoundTable,
        region_geometry: Field,
        region_srid: i32,
        region_wkb: R,
        validity: RawWkbValidity<'_>,
    ) -> Result<Self, RawWkbInputError>
    where
        P: IntoIterator<Item = Option<&'a [u8]>>,
        R: IntoIterator<Item = Option<&'a [u8]>>,
    {
        let mut point_builder = PointBuilder::new(point_srid);
        for (row, wkb) in point_wkb.into_iter().enumerate() {
            point_builder.push(wkb).map_err(|error: Error| {
                RawWkbInputError::at(RawWkbInputStage::PointDecode, Some(row), error)
            })?;
        }
        let points = point_builder
            .finish()
            .map_err(|error| RawWkbInputError::at(RawWkbInputStage::PointFinalize, None, error))?;
        let points = match validity.point {
            Some(reason) => points.declare_validity(reason, true).map_err(|error| {
                RawWkbInputError::at(RawWkbInputStage::PointValidityDeclaration, None, error)
            })?,
            None => points,
        };

        let mut region_builder = ZoneBuilder::new(region_srid);
        for (row, wkb) in region_wkb.into_iter().enumerate() {
            region_builder.push(wkb, None).map_err(|error: Error| {
                RawWkbInputError::at(RawWkbInputStage::RegionDecode, Some(row), error)
            })?;
        }
        let regions = region_builder
            .finish()
            .map_err(|error| RawWkbInputError::at(RawWkbInputStage::RegionFinalize, None, error))?;
        let regions = match validity.region {
            Some(reason) => regions.declare_validity(reason, true).map_err(|error| {
                RawWkbInputError::at(RawWkbInputStage::RegionValidityDeclaration, None, error)
            })?,
            None => regions,
        };

        // The declaration is the caller's explicit cross-input provenance.
        // Exact per-column geometry facts are validated by the direct sidecar
        // constructors below.
        check_profile_provenance(validity.profile).map_err(|error: BindingError| {
            RawWkbInputError::at(RawWkbInputStage::ProfileDeclaration, None, error)
        })?;
        let point_geometry = BoundGeometryColumn::try_new(
            point_table.input().clone(),
            point_geometry,
            point_table.row_domain().clone(),
            GeometryValues::Points(points),
        )
        .map_err(|error: GeometryBindingError| {
            RawWkbInputError::at(RawWkbInputStage::PointGeometryBinding, None, error)
        })?;
        let region_geometry = BoundGeometryColumn::try_new(
            region_table.input().clone(),
            region_geometry,
            region_table.row_domain().clone(),
            GeometryValues::Zones(regions),
        )
        .map_err(|error: GeometryBindingError| {
            RawWkbInputError::at(RawWkbInputStage::RegionGeometryBinding, None, error)
        })?;
        let point = BoundInput::try_new(point_table, vec![point_geometry]).map_err(
            |error: BoundInputError| {
                RawWkbInputError::at(RawWkbInputStage::PointInputComposition, None, error)
            },
        )?;
        let region = BoundInput::try_new(region_table, vec![region_geometry]).map_err(
            |error: BoundInputError| {
                RawWkbInputError::at(RawWkbInputStage::RegionInputComposition, None, error)
            },
        )?;
        Ok(Self { point, region })
    }

    pub fn point(&self) -> &BoundInput {
        &self.point
    }

    pub fn region(&self) -> &BoundInput {
        &self.region
    }

    pub fn inputs(&self) -> [&BoundInput; 2] {
        [&self.point, &self.region]
    }

    pub fn into_inputs(self) -> Vec<BoundInput> {
        vec![self.point, self.region]
    }
}
