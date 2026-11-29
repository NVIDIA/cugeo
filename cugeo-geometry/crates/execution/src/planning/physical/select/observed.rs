// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Observed geometry-family evidence: what a source's data (not its
//! declaration) shows about a decoded column before execution, such as the
//! WKB families its Parquet row-group statistics bound, and the planning
//! fact Select may take from it.
//!
//! Evidence classes stay distinct. A *declared* family (GeoParquet
//! `geometry_types`, [`super::GeometryHints`]) is a contract: data that
//! violates it is a data-contract failure. A *derived* family comes from the
//! query (an operator role, predicate direction, grouping keys). An
//! *observed* family is a fact about the data seen so far: Select plans by
//! it (so a Point side may stream, partition and fuse), the decode still
//! checks every row, and a row of another family refuses that decode, after
//! which the adapter widens the observation by the refuted family and plans
//! again. An *assumed* family is the per-row Point default of a column no
//! evidence decides. A column observed to hold Points beside other families (a
//! mixed observation, or a Point observation the data refuted) keeps no
//! assumed family: it decodes with the family-discovering decode, whose
//! region layout holds its Points. A column admitting GeometryCollections
//! also needs this decode, which keeps their records in WKB storage.
//!
//! This file owns the observation types and the fact one observation
//! supports. It must not apply facts to the column solver (solver.rs) or
//! decide join sides (joins.rs).

use super::solver::Fam;
use serde::Serialize;
use std::collections::BTreeMap;

/// How much of a column an observation covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservedCoverage {
    /// Every row group's statistics bound the families: the observation is
    /// a bound for every row (unless the statistics are wrong).
    Complete,
    /// Only some row groups are covered: the families of the others are
    /// speculated to match.
    Partial,
}

/// One observed column: the `CUGEO_GEOMETRY_CUDF_FAMILY_*` mask its data shows and how
/// much of the column the observation covers. After a refused decode the
/// mask also holds the family the refused row showed (`refuted`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ObservedFamily {
    pub mask: u32,
    /// Allowed original axes, as bits XY, XYZ, XYM, XYZM; 0 is unknown.
    #[serde(skip_serializing_if = "no_axes")]
    pub axes_mask: u32,
    pub coverage: ObservedCoverage,
    /// A decode refused a row of a family outside the first observation;
    /// the mask includes that family.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub refuted: bool,
}

fn no_axes(mask: &u32) -> bool {
    *mask == 0
}

impl ObservedFamily {
    /// A complete, unrefuted bound on original XY Point records.
    pub fn proves_point_xy(&self) -> bool {
        self.mask == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT
            && self.axes_mask == 1
            && self.coverage == ObservedCoverage::Complete
            && !self.refuted
    }

    /// The planning fact this observation supports: Point when it shows only
    /// Points, region when it shows neither Point nor GeometryCollection,
    /// and none when the layout must be discovered from the records.
    pub(super) fn fact(&self) -> Option<Fam> {
        Fam::bounded_by(self.mask)
    }

    /// Whether the observed families need a layout-discovering decode.
    pub(super) fn needs_discovery(&self) -> bool {
        self.mask != 0 && self.fact().is_none()
    }

    /// This observation widened by `family`, the family a refused decode met.
    pub fn refuted_by(self, family: u32, axes: u32) -> Self {
        Self {
            mask: self.mask | family,
            axes_mask: self.axes_mask | axes,
            refuted: true,
            ..self
        }
    }
}

/// Observed families keyed by (input name, source column name as the input
/// spells it), like [`super::GeometryHints`]. Only observed columns appear.
pub type ObservedFamilies = BTreeMap<(String, String), ObservedFamily>;

/// Why a decoded column has the family Select gave it, as EXPLAIN reports it
/// for columns whose family an observation decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ObservedEvidence {
    /// The decided family (`point` or `region`).
    pub family: &'static str,
    #[serde(flatten)]
    pub observed: ObservedFamily,
}

impl ObservedEvidence {
    pub(super) fn new(fam: Fam, observed: ObservedFamily) -> Self {
        Self {
            family: match fam {
                Fam::Point => "point",
                Fam::Region => "region",
            },
            observed,
        }
    }
}
