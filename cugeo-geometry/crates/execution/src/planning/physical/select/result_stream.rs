// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Result streaming also requires a schema fixed before the first batch;
//! GeoArrow fields with row-dependent types cannot be streamed.

use super::types::{StageImplementation, StagePlan};

/// How a plan's result streams in batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultStreamShape {
    /// RESULT folds the pages of a pair join through row-local stages: each
    /// page is published as the join emits it, in no defined order.
    Paged,
    /// RESULT reads, through PROJECT and FILTER, a SORT of pair-join pages.
    /// Rows are published in order once the input completes.
    Sorted,
}

impl StagePlan {
    /// The shape in which this plan's stages can stream its result, or
    /// `None` when its RESULT reads neither a pair join's pages nor a SORT of
    /// them. Structural only: a shape here still
    /// executes as one result when a RESULT field's type is left to the rows;
    /// callers decide with `PlannedFileQuery::result_stream`. Pure: decided
    /// from the stage plan alone.
    pub fn result_stream(&self) -> Option<ResultStreamShape> {
        let paged = self.paged_stages();
        let result = self.stages.len().checked_sub(1)?;
        if self.stages[result].implementation != StageImplementation::Result {
            return None;
        }
        let mut input = *self.stages[result].inputs.first()?;
        if paged[input] {
            return Some(ResultStreamShape::Paged);
        }
        while matches!(
            self.stages[input].implementation,
            StageImplementation::Project | StageImplementation::Filter
        ) {
            input = *self.stages[input].inputs.first()?;
        }
        let stage = &self.stages[input];
        let sorts_pages = stage.implementation == StageImplementation::Sort
            && stage.inputs.first().is_some_and(|&sorted| paged[sorted]);
        sorts_pages.then_some(ResultStreamShape::Sorted)
    }

    /// Per stage: whether its output is the pages of a pair join (native's
    /// `kPaged` role): a pair join's own, or a row-local stage's over them.
    /// A materialized stage collects its pages and is resident.
    pub(super) fn paged_stages(&self) -> Vec<bool> {
        let mut paged = vec![false; self.stages.len()];
        for (index, stage) in self.stages.iter().enumerate() {
            let input_paged = |position: usize| {
                stage
                    .inputs
                    .get(position)
                    .is_some_and(|&input| paged[input])
            };
            let pages = match stage.implementation {
                StageImplementation::SpatialJoin
                | StageImplementation::EquiJoin
                | StageImplementation::KnnJoin => true,
                StageImplementation::Filter | StageImplementation::Project => input_paged(0),
                // Native refuses a paged constant side, so a paged input of
                // an admitted constant join is its row side.
                StageImplementation::ConstantJoin => (0..stage.inputs.len()).any(input_paged),
                _ => false,
            };
            paged[index] = pages && !stage.materialized;
        }
        paged
    }
}
