// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stage selection of the case corpus, family by family.

mod stage_select;
mod stage_select_aggregate_modifiers;
mod stage_select_collect_envelope;
mod stage_select_column_families;
mod stage_select_constant_columns;
mod stage_select_demand;
mod stage_select_emptiness;
mod stage_select_equi_keys;
mod stage_select_extended;
mod stage_select_geometry_functions;
mod stage_select_knn_group_bound;
mod stage_select_knn_partitions;
mod stage_select_limit_row_errors;
mod stage_select_limit_zero_outputs;
mod stage_select_literals;
mod stage_select_make_valid;
mod stage_select_materialized;
mod stage_select_observed_families;
mod stage_select_pairs;
mod stage_select_pairs_inputs;
mod stage_select_point_pairs;
mod stage_select_point_region_partitions;
mod stage_select_positional;
mod stage_select_region_joins;
mod stage_select_region_streaming;
mod stage_select_relational_scalars;
mod stage_select_semi_anti;
mod stage_select_streaming;
mod stage_select_unread_outputs;
mod stage_select_windows;

use cugeo_geometry_execution::{data::InputId, grouped_request::GroupedSourceCatalog};

/// A source catalog that resolves every input, with no known row counts.
pub(crate) struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// A source with the known row counts of the named inputs.
pub(crate) struct SizedSources<'a>(&'a [(&'a str, u64)]);

impl GroupedSourceCatalog for SizedSources<'_> {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }

    fn row_count(&self, relation: &InputId) -> Option<u64> {
        self.0
            .iter()
            .find(|(name, _)| *name == relation.as_str())
            .map(|(_, rows)| *rows)
    }
}

/// A source whose reader pushes no scan filter.
pub(crate) struct NoPushdown<'a>(SizedSources<'a>);

impl GroupedSourceCatalog for NoPushdown<'_> {
    type Source = ();
    fn resolve(&self, relation: &InputId) -> Option<()> {
        self.0.resolve(relation)
    }
    fn row_count(&self, relation: &InputId) -> Option<u64> {
        self.0.row_count(relation)
    }
    fn pushes_row_filter(_: &()) -> bool {
        false
    }
}
mod wkb_decode;
