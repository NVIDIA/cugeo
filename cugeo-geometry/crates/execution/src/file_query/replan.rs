// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the adapter plans next after the data refused a plan's
//! geometry family for a column ([`FileQueryRuntime::refuses_observed_family`]):
//! the refused column's observation, widened by (or started from) the family
//! the refused row showed, and, once, join sides decided by declared
//! families only with no observation at all; never a plan that executes like
//! one already refused.

use super::{BoundQueryOptions, FileQueryError};
use crate::planning::physical::select::{JoinSides, ObservedCoverage, ObservedFamily, Selection};

/// The family a refused decode met in one source column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefutedFamily {
    /// The input name, as the plan's Read spells it.
    pub input: String,
    /// The source column name.
    pub column: String,
    /// The `CUGEO_GEOMETRY_CUDF_FAMILY_*` bit of the refused row.
    pub family: u32,
    /// Original axes observed by the decoder, or 0 when it reports none.
    pub axes_mask: u32,
}

/// Why the adapter plans again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Purpose {
    /// The refused column's observation holds the family the data
    /// showed.
    RefutedObservation,
    /// Only declared families decide join sides and nothing observed is
    /// used: a join is observed by its stage at run time, resident.
    ObservedJoinSides,
}

impl Purpose {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::RefutedObservation => "refuted_observation",
            Self::ObservedJoinSides => "observed_join_sides",
        }
    }
}

/// The plans a query has executed so far, which bound what it plans next.
///
/// The sequence is finite: a widening step strictly adds a family to one
/// observed column (seven families per column), the declared-sides step
/// runs at most once, and no plan that executes like one already refused
/// runs again.
pub(super) struct Replans {
    /// The execution identity ([`execution_identity`]) of every plan run.
    executed: Vec<String>,
    /// The declared-sides configuration was already planned.
    declared_tried: bool,
}

impl Replans {
    /// The tracker of a query whose first plan is `first`.
    pub(super) fn new(first: &Selection) -> Self {
        Self {
            executed: vec![execution_identity(first)],
            declared_tried: false,
        }
    }

    /// The next configuration and plan to run after `error` refused the
    /// plan of `config`, or `None` when no plan that has not already run is
    /// left. `plan` plans one configuration (`None` when it cannot) and
    /// returns its selection's execution identity with the plan.
    pub(super) fn next<P>(
        &mut self,
        config: &BoundQueryOptions,
        error: &FileQueryError,
        mut plan: impl FnMut(&BoundQueryOptions) -> Option<(P, String)>,
    ) -> Option<(BoundQueryOptions, Purpose, P)> {
        let mut next = widened(config, error).or_else(|| self.declared_sides(config));
        while let Some((candidate, purpose)) = next {
            if let Some((planned, identity)) = plan(&candidate) {
                if !self.executed.contains(&identity) {
                    self.executed.push(identity);
                    return Some((candidate, purpose, planned));
                }
            }
            // This plan already ran, or the widened evidence plans nothing
            // (it decides sides no stage executes): only dropping
            // observations is left.
            next = self.declared_sides(&candidate);
        }
        None
    }

    /// The declared-sides plan, once per query: declared families only
    /// decide join sides, with no observation, unless `config` already is
    /// that plan.
    fn declared_sides(
        &mut self,
        config: &BoundQueryOptions,
    ) -> Option<(BoundQueryOptions, Purpose)> {
        if std::mem::replace(&mut self.declared_tried, true)
            || (config.select.join_sides == JoinSides::Declared
                && config.observed_families.is_empty())
        {
            return None;
        }
        let mut next = config.clone();
        next.select = next.select.observing_join_sides();
        next.observed_families.clear();
        Some((next, Purpose::ObservedJoinSides))
    }
}

/// `config` with the refused column's observation widened by (or started
/// from) the family `error` met, when that adds a family.
fn widened(
    config: &BoundQueryOptions,
    error: &FileQueryError,
) -> Option<(BoundQueryOptions, Purpose)> {
    let refuted = error.refuted.as_ref()?;
    let key = (refuted.input.clone(), refuted.column.clone());
    let observation = match config.observed_families.get(&key) {
        Some(observation)
            if refuted.family & !observation.mask != 0
                || (refuted.axes_mask != 0
                    && observation.axes_mask & refuted.axes_mask != refuted.axes_mask) =>
        {
            observation.refuted_by(refuted.family, refuted.axes_mask)
        }
        Some(_) => return None,
        // The data showed this family in a column nothing observed:
        // speculate the column holds it, as one partial observation.
        None => ObservedFamily {
            axes_mask: refuted.axes_mask,
            mask: refuted.family,
            coverage: ObservedCoverage::Partial,
            refuted: true,
        },
    };
    let mut next = config.clone();
    next.observed_families.insert(key, observation);
    Some((next, Purpose::RefutedObservation))
}

/// What decides how a selection executes: its stages, inputs, decode
/// families, streamed and partitionable Reads, whatever evidence decided
/// them. Two selections with one identity execute identically.
pub(super) fn execution_identity(selection: &Selection) -> String {
    let mut selection = selection.clone();
    if let Selection::Stage(plan) = &mut selection {
        for input in &mut plan.inputs {
            input.observed.clear();
        }
    }
    selection.explain_json()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    };

    #[test]
    fn refutation_widens_every_new_family_and_axes_bit() {
        let key = ("observations".to_owned(), "position".to_owned());
        for (family, axes_mask) in [
            (
                CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
                1,
            ),
            (CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 3),
        ] {
            let mut config = BoundQueryOptions::default();
            config.observed_families.insert(
                key.clone(),
                ObservedFamily {
                    mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                    axes_mask: 1,
                    coverage: ObservedCoverage::Complete,
                    refuted: false,
                },
            );
            let mut error =
                FileQueryError::new(crate::file_query::FileQueryStage::InputLoad, "refuted");
            error.refuted = Some(RefutedFamily {
                input: key.0.clone(),
                column: key.1.clone(),
                family,
                axes_mask,
            });
            let (next, purpose) = widened(&config, &error).unwrap();
            assert_eq!(purpose, Purpose::RefutedObservation);
            let observed = next.observed_families[&key];
            assert_eq!(observed.mask, family);
            assert_eq!(observed.axes_mask, axes_mask);
            assert!(observed.refuted);
            assert!(!observed.proves_point_xy());
            assert!(widened(&next, &error).is_none());
        }
    }
}
