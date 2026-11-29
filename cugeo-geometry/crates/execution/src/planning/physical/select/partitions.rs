// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which tables of a stage plan the stage runtime can read as
//! row-range partitions instead of resident
//! (`StagePlan::partitionable_table`): the region side of an INNER
//! Point×region SPATIAL_JOIN or of a LEFT one that preserves it, a keyless
//! Point×Point ST_DWithin join's grid side, or the target side of a KNN_JOIN.

use super::{FamilyRequirement, InputTable, SelectedStage, StageImplementation, StagePlan};

impl StagePlan {
    /// Whether input `name` loads one table ([`StagePlan::tables`]) and it may
    /// be partitioned ([`Self::partitionable_table`]).
    pub fn partitionable(&self, name: &str) -> bool {
        let mut tables = self
            .tables()
            .into_iter()
            .filter(|table| table.input == name);
        match (tables.next(), tables.next()) {
            (Some(table), None) => self.partitionable_table(&table),
            _ => false,
        }
    }

    /// Whether `table` may be partitioned: its Reads decode only region
    /// columns, and their rows reach, through FILTER and PROJECT stages and
    /// the row side of a CONSTANT_JOIN whose constant side is resident (it
    /// derives neither from these rows nor from the streamed input), only the
    /// region side of one Point×region SPATIAL_JOIN, INNER or a LEFT join
    /// preserving it, whose Point side does not derive from them: the stage
    /// runtime probes
    /// each partition with every frame of the Point side (streamed, resident
    /// or, under an INNER join, another join's pages), and a LEFT join keeps
    /// each partition's match state until its last run.
    /// Two Reads of one table that reach two such joins leave it resident;
    /// each Read alone in its own table may be partitioned.
    ///
    /// Or: every Read of it is the grid side of one keyless Point×Point
    /// ST_DWithin join (`InputRequirement::grid`, so it decodes only
    /// Points), and its rows reach, through the same FILTER, PROJECT and CONSTANT_JOIN stages, only
    /// that join's SPATIAL_JOIN, whose other side does not derive from them:
    /// the stage runtime probes each partition with every frame of the other
    /// side. Grid sides of two joins stay resident: the runtime holds one
    /// scan of a partitioned input at a time, and native admission refuses
    /// an input partitioned under more than one join.
    ///
    /// Or: its Reads decode geometry, and their rows reach, through the same
    /// FILTER, PROJECT and CONSTANT_JOIN stages, only the target side of one
    /// KNN_JOIN, whose query side neither derives from them nor is another
    /// join's pages: the stage runtime searches each query frame against
    /// every partition and selects the k nearest pairs across them before it
    /// emits any.
    pub fn partitionable_table(&self, table: &InputTable<'_>) -> bool {
        let name = table.input;
        let grids: Vec<_> = table.reads.iter().map(|read| read.grid).collect();
        let grid_side =
            !grids.is_empty() && grids[0].is_some() && grids.iter().all(|grid| *grid == grids[0]);
        let all_regions = table.reads.iter().all(|read| {
            !read.families.is_empty()
                && read
                    .families
                    .values()
                    .all(|family| *family == FamilyRequirement::Region)
        });
        let mut starts = Vec::new();
        for read in &table.reads {
            if !grid_side && read.families.is_empty() {
                return false;
            }
            let Some(start) = self.stages.iter().position(|stage| {
                stage.implementation == StageImplementation::Read
                    && stage.relations.contains(&read.read)
            }) else {
                return false;
            };
            starts.push(start);
        }
        let derived = |stage: usize| starts.iter().any(|start| self.reaches_from(*start, stage));
        let paged = self.paged_stages();
        let mut knn_joins = Vec::new();
        let mut region_joins = Vec::new();
        let mut reached = vec![false; self.stages.len()];
        for start in &starts {
            reached[*start] = true;
        }
        let mut pending = starts.clone();
        let mut reaches_grid = false;
        while let Some(producer) = pending.pop() {
            for (index, stage) in self.stages.iter().enumerate() {
                if !stage.inputs.contains(&producer) || reached[index] {
                    continue;
                }
                reached[index] = true;
                let others = || stage.inputs.iter().filter(|input| **input != producer);
                match stage.implementation {
                    StageImplementation::Filter | StageImplementation::Project => {
                        pending.push(index)
                    }
                    StageImplementation::SpatialJoin
                        if grid_side
                            && grids
                                .iter()
                                .flatten()
                                .any(|join| stage.relations.contains(join))
                            && others().all(|input| !derived(*input)) =>
                    {
                        reaches_grid = true
                    }
                    StageImplementation::SpatialJoin
                        if !grid_side
                            && all_regions
                            && (parameter(stage, "join") == Some("inner")
                                || (parameter(stage, "join") == Some("left")
                                    && parameter(stage, "point_input") == Some("right")
                                    && others().all(|input| !paged[*input])))
                            && parameter(stage, "region") == Some(name)
                            && point_input(stage).is_some_and(|point| point != name)
                            && others().all(|input| !derived(*input)) =>
                    {
                        region_joins.push(index)
                    }
                    StageImplementation::ConstantJoin
                        if others()
                            .all(|input| !derived(*input) && !self.reads_streamed(*input)) =>
                    {
                        pending.push(index)
                    }
                    StageImplementation::KnnJoin
                        if !grid_side
                            && !stage.parameters.contains_key("all_minimum")
                            && stage.parameters.get("target").map(String::as_str) == Some(name)
                            && others().all(|input| !derived(*input) && !paged[*input]) =>
                    {
                        knn_joins.push(index)
                    }
                    _ => return false,
                }
            }
        }
        match (knn_joins.as_slice(), region_joins.as_slice()) {
            ([], []) => reaches_grid,
            ([_], []) | ([], [_]) => !reaches_grid,
            _ => false,
        }
    }

    /// Whether stage `to`'s output derives from stage `from`'s.
    fn reaches_from(&self, from: usize, to: usize) -> bool {
        let mut pending = vec![to];
        let mut seen = vec![false; self.stages.len()];
        while let Some(stage) = pending.pop() {
            if stage == from {
                return true;
            }
            if !std::mem::replace(&mut seen[stage], true) {
                pending.extend(self.stages[stage].inputs.iter().copied());
            }
        }
        false
    }

    /// Whether stage `stage`'s output derives from the streamed Read.
    fn reads_streamed(&self, stage: usize) -> bool {
        self.inputs
            .iter()
            .filter(|read| read.streamed)
            .filter_map(|read| {
                self.stages.iter().position(|candidate| {
                    candidate.implementation == StageImplementation::Read
                        && candidate.relations.contains(&read.read)
                })
            })
            .any(|read| self.reaches_from(read, stage))
    }
}

/// The input a Point×region SPATIAL_JOIN reads its Points from.
fn point_input(stage: &SelectedStage) -> Option<&str> {
    parameter(stage, "point")
}

fn parameter<'a>(stage: &'a SelectedStage, key: &str) -> Option<&'a str> {
    stage.parameters.get(key).map(String::as_str)
}
