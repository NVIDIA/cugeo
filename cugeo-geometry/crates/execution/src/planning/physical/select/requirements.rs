// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-Read input requirements: which columns of each Read decode
//! geometry, with which family, which Read streams, and the spatial
//! operators consuming each decoded column. It must not change the stage
//! partition. Among eligible row-side Reads, stream the one with the largest
//! known physical source row count and keep the others resident. Known counts
//! (including zero) rank above unknown counts; ties use the first Read in
//! canonical plan order.
//! A usable candidate may stream beside other row sides that must be resident.
//! It streams beside another Read of its own input only when that Read is the
//! input's one other Read, unread or not, and is narrowed at the scan by a
//! pushed filter or a row-group prune its source applies, so that its own
//! table (`StagePlan::tables`) is smaller than the input; otherwise both would
//! load the whole input. When no Read streams, a Read eligible only because
//! the input's one other Read is its pair-join partner (the two lie under
//! opposite inputs of a join that emits pairs, not SEMI or ANTI, whose
//! condition includes a spatial predicate) is the fallback stream: an
//! execution loads the shared table first and streams that Read only after
//! the shared attempt ran out of device memory (`StagePlan::fallback_tables`).
//! Declinable pushed filters never make a Read that
//! streams without them resident. Effective pushed filters, unread Reads and
//! incompatible loaded geometry families exclude a Read before ranking; other
//! eligibility guards still apply. A terminal preserved-domain Read stays
//! resident because scanner chunks have independent row domains.

use super::analysis::Analysis;
use super::solver::{Column, Fam};
use super::{FamilyRequirement, InputMetadata, InputRequirement};
use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT as FAMILY_POINT;
use crate::planning::physical::ir::PhysicalOperation;
use cugeo_geometry_plan::{
    catalog::Operation, BoundAggregateFunction, BoundExprKind, BoundRelationKind, BoundRoot,
    DataType, EvaluationDomain, FieldId, FieldLineage, OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

/// The consumer a geometry ORDER BY key names in an input's consumers.
const GEOMETRY_ORDER_KEY: &str = "spatial:order_key";

/// The consumer the result names in an input's consumers for a decoded
/// column it holds as is (a result geometry field, or a geometry CASE arm of
/// one, carries the column's rows).
const PUBLISH: &str = "spatial:publish";

/// Per-column family requirements and the streamed Read.
///
/// Each decoded geometry column of a Read gets its own family. A column
/// only constants read (a SCALARIZE input or the broadcast side of a
/// CONSTANT_JOIN derives from it: [`Analysis::constant_only_column`]) is
/// `Any`, decoded with the family-discovering decode; a Read whose rows
/// reach a constant is resident, while its columns row-side work takes as
/// operands keep their per-row families, also when a constant reads them
/// too (one decode serves both; `Any` when the row side leaves it
/// undecided). Such a Read's columns no call takes as an
/// operand (decoded by a shared Project, unused or only published) are
/// `Any` too, as no per-row evidence decides them. A column decided a region
/// (the region-side column of a spatial join, a per-row region operand) is
/// `Region`. A region self-join's operand column
/// is `Region` when declared region-only, else `Any`: resident, laid out as
/// the Points or the region rows the data holds. An undecided column of an
/// operand Read of a join whose sides the stage observes is `Any` too, so it
/// is resident as well. Every other decoded column is a per-row Point
/// operand (`Point`).
///
/// Streaming eligibility: every column a Read decodes is a per-row Point
/// operand, or every one is `Point` or `Region` (none family-discovering or
/// a constant's: [`InputRequirement::per_row_decoded`]), no join holds
/// its regions whole ([`Analysis::resident_region_read`]: it is no
/// point×region join's region side and no operand Read of a join whose
/// sides the stage observes undecided) and the result keeps none of its
/// region columns as is with every row of the Read (a `spatial:publish`
/// consumer, unless [`Analysis::rows_reduced_per_chunk`]: a filter, LIMIT,
/// aggregate, SCALARIZE or SEMI/ANTI join drops rows of each chunk before
/// the result or a holding step; a result that holds every decoded row
/// gains no lower peak from a stream, whose pages it would also join); a
/// region measure, a predicate or distance against a
/// constant, an overlay or a region×region join's probe side takes its
/// regions per row. The Read
/// is no KNN target (a KNN target is resident or partitioned, never
/// streamed), has at most one other Read
/// of its input, unread or not, and that one narrowed at the scan (an
/// effective pushed row filter or a row-group prune its source applies,
/// judged on that Read alone; beside two or more other Reads a Read is not
/// eligible, even where their shared table would carry the equal row filter
/// each of them pushes, and a shared table takes no row-group prune), and
/// every consumer of it can take its
/// rows as a stream ([`Analysis::streams_to_every_consumer`]: no join meets
/// them on one input and reads it, or another join's PAIRS, on the other),
/// excluding the grid or indexed side of a keyless Point×Point join ([`Analysis::point_point_joins`]:
/// resident, as a region side; of two sides that are row sides, also beside
/// per-row region columns, and can both stream, the right one). Of the operand
/// Reads of a topology join of two region sides
/// ([`Analysis::region_region_joins`]), the join indexes one, resident (a
/// computed operand's side, else the right one of two that can both stream),
/// and probes it with the other's
/// streamed rows. So a
/// table that is the Point side of one join and the region
/// side of another, or whose Points are consumed per row while another of
/// its columns is a constant, does not stream; it is resident and does not
/// keep another table's Point side from streaming. Reaching a
/// zero-or-one relation (a keyless Aggregate, a LIMIT <= 1) does not make a
/// Read constant. A plan whose only Read decodes no geometry streams that
/// Read when it is no constant side, every consumer takes a stream, and the
/// result does not preserve that Read's row domain. A terminal preserved-domain
/// Read stays resident: one result identity cannot name independent scan chunks.
/// Unread Reads, Reads with an effective source-pushed row filter and
/// incompatible loaded geometry families exclude candidates before ranking. A
/// declinable pushed filter ([`InputMetadata::declinable_filters`]) never
/// makes a Read that streams without it resident. Select plans once with
/// every declinable filter absent. When that plan streams no Read, every
/// filter stays. When it streams a Read, that Read's filter, if declinable,
/// is declined and Select plans again with every other filter in effect; if
/// that plan streams the same Read it is the result, and otherwise the plan
/// with every declinable filter absent is. A declined Read evaluates its
/// Filter per chunk when it streams. A terminal preserved-domain Read never
/// streams, so it keeps its filter. A logical
/// filter the source cannot push does not exclude its Read. Among eligible
/// candidates, the largest known physical source row count wins; known counts,
/// including zero, rank above unknown counts and ties use canonical Read order.
/// Other row sides remain resident and do not veto an eligible candidate;
/// another Read of the candidate's input is one of them. When no Read
/// streams, the Reads eligible by the same rules with the one other Read of
/// their input narrowed or their pair-join partner
/// ([`Analysis::pair_join_partners`]), and not eligible without that
/// partner, are ranked the same way (grid sides recomputed under that
/// eligibility); the winner is `fallback_streamed`, streamed only after the
/// shared tables ran out of device memory. A Read consumed twice
/// (a CTE joined to itself) is one Read whose consumers decide it
/// ([`Analysis::streams_to_every_consumer`]).
pub(super) fn input_requirements(
    analysis: &Analysis<'_>,
    operations: &[&PhysicalOperation],
    metadata: &InputMetadata,
) -> Vec<InputRequirement> {
    let declinable: BTreeSet<RelationId> = metadata
        .declinable_filters
        .intersection(&metadata.pushed_filters)
        .copied()
        .collect();
    let kept: BTreeSet<RelationId> = metadata
        .pushed_filters
        .difference(&declinable)
        .copied()
        .collect();
    let push_free = requirements(analysis, operations, metadata, &kept);
    if declinable.is_empty() {
        return push_free;
    }
    let Some(stream) = push_free
        .iter()
        .find(|input| input.streamed)
        .map(|input| input.read)
    else {
        return requirements(analysis, operations, metadata, &metadata.pushed_filters);
    };
    let mut pushed = metadata.pushed_filters.clone();
    pushed.remove(&stream);
    let declined = requirements(analysis, operations, metadata, &pushed);
    if declined
        .iter()
        .any(|input| input.read == stream && input.streamed)
    {
        declined
    } else {
        push_free
    }
}

/// The first decoded column the requirements decode as Points although its
/// declaration admits no Point, as (subject, reason): the declaration is a
/// data contract, so every non-NULL row would refuse that decode, and the
/// plan is refused here rather than at its first decoded row. An observed
/// family is no such bound: the decode checks it and the adapter plans
/// again on a refuted observation. A column the program decodes is no
/// source decode: its in-program decode checks each row against the
/// declaration.
pub(super) fn point_decode_outside_bounds(
    analysis: &Analysis<'_>,
    inputs: &[InputRequirement],
) -> Option<(String, String)> {
    inputs.iter().find_map(|input| {
        let relation = analysis.relations.get(&input.read)?;
        relation.fields.iter().find_map(|field| {
            if input.families.get(&field.field.name) != Some(&FamilyRequirement::Point)
                || input.program_decoded.contains(&field.field.name)
            {
                return None;
            }
            let mask = analysis
                .declared_mask(&(input.read, field.field.id))
                .filter(|mask| *mask != 0 && mask & FAMILY_POINT == 0)?;
            Some((
                "spatial operands".to_owned(),
                format!(
                    "column {} of input {} would decode as Points, but it is declared {}",
                    field.field.name,
                    input.input,
                    super::knn::family_names(mask)
                ),
            ))
        })
    })
}

/// The requirements with `pushed` the effective pushed row filters.
fn requirements(
    analysis: &Analysis<'_>,
    operations: &[&PhysicalOperation],
    metadata: &InputMetadata,
    pushed: &BTreeSet<RelationId>,
) -> Vec<InputRequirement> {
    let graph = analysis.plan.graph();
    // Geometry source fields and Binary fields reached by geom_from_wkb,
    // followed through Project pass-through lineage.
    let mut decoded: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    // Spatial operators by decoded Read and column name, in plan order.
    let mut consumers: BTreeMap<RelationId, BTreeMap<String, Vec<&'static str>>> = BTreeMap::new();
    // Columns some call takes as an operand (a per-row use, unless a
    // constant reads the column).
    let mut operands: BTreeSet<Column> = BTreeSet::new();
    for operation in operations {
        if let PhysicalOperation::Field { occurrence, .. } = operation {
            if let Some((read, field)) = analysis.operand_read(*occurrence) {
                decoded.entry(read).or_default().insert(field);
            }
        }
        if let PhysicalOperation::Aggregate { aggregates, .. } = operation {
            use crate::planning::physical::ir::PhysicalAggregateKind;
            for aggregate in aggregates {
                let consumer = match aggregate.kind() {
                    PhysicalAggregateKind::CountValid => "core:count_valid",
                    PhysicalAggregateKind::CollectGeometry => "spatial:collect",
                    _ => continue,
                };
                for column in aggregate
                    .argument()
                    .into_iter()
                    .flat_map(|argument| analysis.operand_sources(argument))
                {
                    let operations = consumers
                        .entry(column.0)
                        .or_default()
                        .entry(analysis.column_name(&column))
                        .or_default();
                    if !operations.contains(&consumer) {
                        operations.push(consumer);
                    }
                }
            }
        }
        let PhysicalOperation::ScalarCall { occurrence, .. } = operation else {
            continue;
        };
        if let Some((read, field)) = analysis.decoded_read(*occurrence) {
            if analysis.has_field(read, field) {
                decoded.entry(read).or_default().insert(field);
            }
        }
        let Some((operation, arguments)) = analysis.call(*occurrence) else {
            continue;
        };
        operands.extend(
            arguments
                .iter()
                .filter_map(|argument| analysis.operand_read(*argument)),
        );
        // Every operation reading a decoded column: the families its rows
        // may hold depend on all of them. A geometry
        // CASE and COALESCE pass their geometry operands' rows, and a label
        // passes its operand's rows, so their consumers read those operands.
        if operation == Operation::GeomFromWkb || analysis.passed_rows(*occurrence).is_some() {
            continue;
        }
        for column in arguments
            .iter()
            .flat_map(|argument| analysis.operand_sources(*argument))
        {
            let operations = consumers
                .entry(column.0)
                .or_default()
                .entry(analysis.column_name(&column))
                .or_default();
            if !operations.contains(&operation.id()) {
                operations.push(operation.id());
            }
        }
    }
    let published: Vec<Column> = match &graph.root {
        BoundRoot::Relation { relation } => graph
            .relations
            .iter()
            .find(|r| r.id == *relation)
            .into_iter()
            .flat_map(|r| &r.fields)
            .filter(|f| matches!(f.field.value_type.data, DataType::Geometry(_)))
            .flat_map(|f| match f.lineage {
                FieldLineage::Expression { occurrence } => analysis.operand_sources(occurrence),
                _ => analysis.origin_read(f.field.id).into_iter().collect(),
            })
            .collect(),
        BoundRoot::Evaluate { expression, .. } => analysis
            .expression(*expression)
            .filter(|e| matches!(e.value_type.data, DataType::Geometry(_)))
            .into_iter()
            .flat_map(|_| analysis.operand_sources(*expression))
            .collect(),
    };
    for column in published {
        consumers
            .entry(column.0)
            .or_default()
            .entry(analysis.column_name(&column))
            .or_default()
            .push(PUBLISH);
    }
    // A decoded column ordered by directly (a Sort or window ORDER BY key):
    // its order key reads every family (`GEOMETRY_ORDER_KEY`).
    for relation in &graph.relations {
        let keys = match &relation.kind {
            BoundRelationKind::Sort { keys, .. } => keys,
            BoundRelationKind::Window { order, .. } => order,
            _ => continue,
        };
        for column in keys
            .iter()
            .flat_map(|key| analysis.operand_sources(key.expression))
        {
            let operations = consumers
                .entry(column.0)
                .or_default()
                .entry(analysis.column_name(&column))
                .or_default();
            if !operations.contains(&GEOMETRY_ORDER_KEY) {
                operations.push(GEOMETRY_ORDER_KEY);
            }
        }
    }
    let mut emptiness = super::emptiness::emptiness_only_fields(analysis);
    let mut program_decoded = super::emptiness::program_decoded_fields(analysis);
    let mut geom_from_wkb_only = super::wkb_reads::geom_from_wkb_only_fields(analysis);
    for relation in &graph.relations {
        if let BoundRelationKind::Aggregate { aggregates, .. } = &relation.kind {
            for aggregate in aggregates
                .iter()
                .filter(|aggregate| aggregate.function == BoundAggregateFunction::CollectGeometry)
            {
                for (read, field) in aggregate
                    .argument
                    .into_iter()
                    .flat_map(|argument| analysis.operand_sources(argument))
                {
                    if analysis.relations[&read].fields.iter().any(|source| {
                        source.field.id == field && source.field.value_type.data == DataType::Binary
                    }) && !(analysis
                        .observed_columns
                        .get(&(read, field))
                        .is_some_and(|evidence| evidence.observed.proves_point_xy())
                        && geom_from_wkb_only
                            .get(&read)
                            .is_some_and(|fields| fields.contains(&field)))
                    {
                        program_decoded
                            .entry(read)
                            .or_default()
                            .insert(analysis.column_name(&(read, field)));
                    }
                }
            }
        }
    }
    let mut geography_only = super::wkb_reads::geography_only_fields(analysis);
    let mut axes_kept = axes_kept_columns(analysis);
    let mut inputs: Vec<InputRequirement> = graph
        .relations
        .iter()
        .filter_map(|relation| {
            let BoundRelationKind::Read { input, .. } = &relation.kind else {
                return None;
            };
            let read = relation.id;
            let families: BTreeMap<String, FamilyRequirement> = decoded
                .remove(&read)
                .unwrap_or_default()
                .into_iter()
                .map(|field| {
                    let column = (read, field);
                    let family = match analysis.families.get(&column) {
                        _ if analysis.constant_only_column(&column) => FamilyRequirement::Any,
                        // An operand of no call on a Read whose rows reach a
                        // constant: no per-row evidence, the constant
                        // source's family-discovering decode.
                        _ if analysis.constant_side(read) && !operands.contains(&column) => {
                            FamilyRequirement::Any
                        }
                        _ if analysis.discovered.contains(&column) => FamilyRequirement::Any,
                        Some(Fam::Region) => FamilyRequirement::Region,
                        Some(Fam::Point) => FamilyRequirement::Point,
                        // Read by a constant and by row-side work that does
                        // not decide it: the constant's decode.
                        None if analysis.constant_column(&column) => FamilyRequirement::Any,
                        None if analysis.observed_read(read) => FamilyRequirement::Any,
                        None if consumers
                            .get(&read)
                            .and_then(|columns| columns.get(&analysis.column_name(&column)))
                            .is_some_and(|operations| operations.contains(&"spatial:collect")) =>
                        {
                            FamilyRequirement::Any
                        }
                        None => FamilyRequirement::Point,
                    };
                    (analysis.column_name(&column), family)
                })
                .collect();
            let observed = analysis
                .observed_columns
                .iter()
                .filter(|((column_read, _), _)| *column_read == read)
                .map(|(column, evidence)| (analysis.column_name(column), *evidence))
                .filter(|(name, evidence)| {
                    families.get(name).is_some_and(|family| {
                        matches!(
                            (family, evidence.family),
                            (FamilyRequirement::Point, "point")
                                | (FamilyRequirement::Region, "region")
                        )
                    })
                })
                .collect();
            let emptiness_only: BTreeSet<String> = emptiness
                .remove(&read)
                .unwrap_or_default()
                .into_iter()
                .map(|field| analysis.column_name(&(read, field)))
                .filter(|name| families.contains_key(name))
                .collect();
            let geom_from_wkb_only = geom_from_wkb_only
                .remove(&read)
                .unwrap_or_default()
                .into_iter()
                .map(|field| analysis.column_name(&(read, field)))
                .filter(|name| families.contains_key(name))
                .collect();
            let geography_only = geography_only
                .remove(&read)
                .unwrap_or_default()
                .into_iter()
                .map(|field| analysis.column_name(&(read, field)))
                .filter(|name| families.contains_key(name))
                .collect();
            let axes_kept = axes_kept
                .remove(&read)
                .unwrap_or_default()
                .into_iter()
                .map(|field| analysis.column_name(&(read, field)))
                .filter(|name| families.contains_key(name))
                .collect();
            let program_decoded = program_decoded.remove(&read).unwrap_or_default();
            Some(InputRequirement {
                read,
                input: input.clone(),
                observed,
                emptiness_only,
                program_decoded,
                geom_from_wkb_only,
                geography_only,
                axes_kept,
                families,
                streamed: false,
                fallback_streamed: false,
                consumers: consumers.remove(&read).unwrap_or_default(),
                grid: None,
                unread: analysis.unread(read),
            })
        })
        .collect();
    let knn_targets = analysis.knn_target_reads();
    // The Reads whose decoded region columns are per-row operands (a
    // measure, a predicate, an overlay, the probe side of a region×region
    // join), beside any per-row Point columns: no join holds their regions
    // whole, and the result keeps none of them as is unless a filter, LIMIT,
    // aggregate or SEMI/ANTI join drops rows of each chunk first (a result
    // that keeps every decoded row gains no lower peak from a stream, whose
    // pages it would also join), so they may stream as a Point side does.
    let region_region = analysis.region_region_joins();
    let region_rows: Vec<bool> = inputs
        .iter()
        .map(|read| {
            let regions: Vec<&String> = read
                .decoded_families()
                .filter(|(_, family)| **family == FamilyRequirement::Region)
                .map(|(column, _)| column)
                .collect();
            let kept = regions.iter().any(|column| {
                read.consumers
                    .get(*column)
                    .is_some_and(|operations| operations.contains(&PUBLISH))
            });
            read.per_row_decoded()
                && !regions.is_empty()
                && (!kept || analysis.rows_reduced_per_chunk(read.read))
                && !analysis.resident_region_read(read.read)
        })
        .collect();
    let mut row_side: Vec<bool> = inputs
        .iter()
        .zip(&region_rows)
        .map(|(read, regions)| {
            read.per_row_points()
                || read.per_row_collection_members()
                || *regions
                || (analysis.computed_region_probe_read(read.read)
                    && !analysis.resident_region_read(read.read)
                    && !analysis.observed_read(read.read))
        })
        .collect();
    // With no row side by decoded columns, the Point sides by emptiness-only
    // columns are the row sides (no grid side then exists: grid and indexed
    // sides are row sides by their decoded columns).
    if !row_side.contains(&true) {
        row_side = inputs
            .iter()
            .map(InputRequirement::emptiness_point_side)
            .collect();
    }
    let result_domain = match &graph.root {
        BoundRoot::Relation { relation } => Some(*relation),
        BoundRoot::Evaluate { domain, .. } => match domain {
            EvaluationDomain::Scalar => None,
            EvaluationDomain::Rows { relation } => Some(*relation),
            EvaluationDomain::JoinPairs { join, .. } => Some(*join),
            EvaluationDomain::Pair { left, .. } => *left,
        },
    };
    let source_streamable = |read: &InputRequirement| {
        Some(read.read) != result_domain
            && !read.unread
            && !pushed.contains(&read.read)
            && (!metadata.non_wkb.contains(&read.input)
                || read.families.is_empty()
                || matches!(
                    read.uniform(),
                    Some(FamilyRequirement::Point | FamilyRequirement::Region)
                ))
    };
    let narrowed = |read: &InputRequirement| {
        pushed.contains(&read.read) || metadata.pruned.contains(&read.read)
    };
    // Whether the other Reads of `read`'s input let it stream: none, or one
    // that `allows(read, other)`.
    type Allows<'r> = dyn Fn(&InputRequirement, &InputRequirement) -> bool + 'r;
    let beside = |read: &InputRequirement, allows: &Allows<'_>| {
        let mut others = inputs
            .iter()
            .filter(|other| other.input == read.input && other.read != read.read);
        match (others.next(), others.next()) {
            (None, _) => true,
            (Some(other), None) => allows(read, other),
            (Some(_), Some(_)) => false,
        }
    };
    let streamable_beside = |allows: &Allows<'_>| -> Vec<bool> {
        inputs
            .iter()
            .zip(&row_side)
            .map(|(read, row_side)| {
                *row_side
                    && !analysis.computed_region_read(read.read)
                    && source_streamable(read)
                    && !analysis.constant_side(read.read)
                    && beside(read, allows)
                    && !knn_targets.contains(&read.read)
                    && analysis.streams_to_every_consumer(read.read)
            })
            .collect()
    };
    let streamable = streamable_beside(&|_, other| narrowed(other));
    // The grid side of a keyless Point×Point join is resident, as a region
    // side is: the stage grids (ST_DWithin) or indexes (a topology
    // predicate) it and probes it with the other side's Points, which may
    // stream. With both sides row sides (their other decoded columns per-row
    // Points or per-row regions) and able to stream, the right one is the
    // grid (as the stage chooses when neither streams). The indexed side of
    // a region×region join is resident by the same choice.
    let point_point = analysis.point_point_joins();
    let position = |read: RelationId| inputs.iter().position(|r| r.read == read);
    let resident_side = |streamable: &[bool], left: usize, right: usize| {
        if streamable[left] || !streamable[right] {
            right
        } else {
            left
        }
    };
    let candidate = |streamable: &[bool], eligible: &dyn Fn(usize) -> bool| {
        let mut grid = vec![false; inputs.len()];
        for joined in &point_point {
            let [Some(left), Some(right)] = joined.reads.map(position) else {
                continue;
            };
            if row_side[left] && row_side[right] && (streamable[left] || streamable[right]) {
                grid[resident_side(streamable, left, right)] = true;
            }
        }
        for [left, right] in &region_region {
            let [Some(left), Some(right)] = [*left, *right].map(|read| read.and_then(position))
            else {
                continue;
            };
            if region_rows[left] && region_rows[right] {
                grid[resident_side(streamable, left, right)] = true;
            }
        }
        (0..inputs.len())
            .filter(|index| streamable[*index] && !grid[*index] && eligible(*index))
            .max_by_key(|index| {
                (
                    metadata.rows.get(&inputs[*index].input).copied(),
                    std::cmp::Reverse(*index),
                )
            })
    };
    // An ST_DWithin grid side that is no LEFT join's preserved side, and
    // whose other side is no join's PAIRS, may also arrive in row-range
    // partitions, each probed by every row of the other side.
    let mut partitionable = Vec::new();
    for joined in &point_point {
        let [Some(left), Some(right)] = joined.reads.map(position) else {
            continue;
        };
        if !(row_side[left] && row_side[right]) {
            continue;
        }
        let side = resident_side(&streamable, left, right);
        let other = if side == right {
            joined.inputs[0]
        } else {
            joined.inputs[1]
        };
        if joined.partitionable
            && (side == right || !joined.left_join)
            && !analysis.carries_pairs(other)
        {
            partitionable.push((side, joined.join));
        }
    }
    let streamed = candidate(&streamable, &|_| true);
    let only_streamed = match inputs.as_slice() {
        [only] => {
            streamed.is_none()
                && source_streamable(only)
                && only.decoded_families().next().is_none()
                && !analysis.constant_side(only.read)
                && analysis.streams_to_every_consumer(only.read)
        }
        _ => false,
    };
    // With no Read streaming, a Read the partner rule alone makes eligible
    // (the input's one other Read is its pair-join partner) streams, but
    // only in an execution whose shared tables ran out of device memory.
    let fallback = (streamed.is_none() && !only_streamed)
        .then(|| {
            let partnered = streamable_beside(&|read, other| {
                narrowed(other) || analysis.pair_join_partners(read.read, other.read)
            });
            candidate(&partnered, &|index| !streamable[index])
        })
        .flatten();
    for (side, join) in partitionable {
        if !inputs[side].unread && !pushed.contains(&inputs[side].read) {
            inputs[side].grid = Some(join);
        }
    }
    if let Some(streamed) = streamed {
        inputs[streamed].streamed = true;
    }
    if let [only] = inputs.as_mut_slice() {
        only.streamed |= only_streamed;
    }
    if let Some(fallback) = fallback {
        inputs[fallback].fallback_streamed = true;
    }
    inputs
}

/// Decoded input fields whose original Z/M is needed for a Geometry or Geography
/// result field, geometry ordering, text/WKB export, ST_Boundary input admission
/// or an ST_Collect read by ST_Envelope.
/// Flattened inputs cannot enforce ST_Collect's mixed-dimension rejection.
/// ST_Buffer, ST_Centroid and ST_Envelope evaluate in planar XY. For Z/M
/// EMPTY, ST_Centroid and ST_Envelope lose those axes here
/// (`backends/cudf/contracts/expressions.md`, "Exact numeric comparisons").
fn axes_kept_columns(analysis: &Analysis<'_>) -> BTreeMap<RelationId, BTreeSet<FieldId>> {
    let graph = analysis.plan.graph();
    let mut out: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
    let BoundRoot::Relation { relation } = graph.root else {
        return out;
    };
    let Some(root) = graph.relations.iter().find(|r| r.id == relation) else {
        return out;
    };
    let mut pending: Vec<OccurrenceId> = Vec::new();
    for field in &root.fields {
        if !matches!(
            field.field.value_type.data,
            DataType::Geometry(_) | DataType::Geography(_)
        ) {
            continue;
        }
        match &field.lineage {
            FieldLineage::Expression { occurrence } => pending.push(*occurrence),
            FieldLineage::CollectGeometry { argument, .. }
            | FieldLineage::UnionGeometry { argument, .. } => pending.push(*argument),
            _ => {}
        }
    }
    // A geometry ORDER BY key (Sort, window ORDER BY) orders by the reference's
    // serialized geometry, Z and M included.
    for relation in &graph.relations {
        let keys = match &relation.kind {
            BoundRelationKind::Sort { keys, .. } => keys,
            BoundRelationKind::Window { order, .. } => order,
            _ => continue,
        };
        pending.extend(keys.iter().map(|key| key.expression).filter(|key| {
            graph.expressions.iter().any(|e| {
                e.id == *key
                    && matches!(
                        e.value_type.data,
                        DataType::Geometry(_) | DataType::Geography(_)
                    )
            })
        }));
    }
    for relation in &graph.relations {
        let BoundRelationKind::Aggregate { aggregates, .. } = &relation.kind else {
            continue;
        };
        if analysis.hull_region(relation.id).is_some() {
            continue;
        }
        pending.extend(
            aggregates
                .iter()
                .filter(|a| a.function == BoundAggregateFunction::CollectGeometry)
                .filter_map(|a| a.argument),
        );
    }
    // Exports write all ordinates, Geography construction keeps stored Z/M and
    // Boundary rejects Z/M before derivation.
    pending.extend(graph.expressions.iter().filter_map(|e| match &e.kind {
        BoundExprKind::Call {
            operation:
                Operation::AsBinary
                | Operation::AsEwkb
                | Operation::AsText
                | Operation::AsEwkt
                | Operation::ToGeography
                | Operation::Boundary,
            arguments,
            ..
        } => arguments.first().copied(),
        _ => None,
    }));
    let mut seen: BTreeSet<OccurrenceId> = BTreeSet::new();
    while let Some(occurrence) = pending.pop() {
        if !seen.insert(occurrence) {
            continue;
        }
        if let Some((read, field)) = analysis.operand_read(occurrence) {
            out.entry(read).or_default().insert(field);
            continue;
        }
        let Some(expression) = graph.expressions.iter().find(|e| e.id == occurrence) else {
            continue;
        };
        match &expression.kind {
            BoundExprKind::Call {
                operation,
                arguments,
                ..
            } => {
                if matches!(
                    operation,
                    Operation::Buffer | Operation::Centroid | Operation::Envelope
                ) {
                    continue;
                }
                pending.extend(arguments.iter().copied().filter(|argument| {
                    graph.expressions.iter().any(|e| {
                        e.id == *argument
                            && matches!(
                                e.value_type.data,
                                DataType::Geometry(_) | DataType::Geography(_)
                            )
                    })
                }));
            }
            BoundExprKind::Field { field } => {
                for relation in &graph.relations {
                    for f in &relation.fields {
                        if f.field.id != *field {
                            continue;
                        }
                        match &f.lineage {
                            FieldLineage::Expression { occurrence } => pending.push(*occurrence),
                            FieldLineage::CollectGeometry { argument, .. }
                            | FieldLineage::UnionGeometry { argument, .. } => {
                                pending.push(*argument)
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity},
        lower,
        select::{GeometryHints, JoinSides, ObservedFamilies, UniqueKeys},
    };
    use cugeo_geometry_plan::{
        BindingOutcome, CompilerLimits, ExprId, ExprKind, Expression, Field, FieldRef, InputSchema,
        NamedExpr, NormalizedPlan, NullConversion, PairPolicy, ReadField, Relation, RelationKind,
        Root, SchemaSnapshot, SemanticEnvironment, Shape, Side, ValueType,
    };

    fn evaluated_inputs(decoded: bool, projected: bool) -> Vec<InputRequirement> {
        with_evaluated(decoded, projected, &GeometryHints::new(), |_, inputs| {
            inputs
        })
    }

    /// `check` over the analysis and requirements of a one-Read plan that
    /// evaluates its `values.value` column (`ST_X(ST_GeomFromWKB(value))`
    /// when `decoded`), with `hints` declaring its families.
    fn with_evaluated<R>(
        decoded: bool,
        projected: bool,
        hints: &GeometryHints,
        check: impl FnOnce(&Analysis<'_>, Vec<InputRequirement>) -> R,
    ) -> R {
        let schema = SchemaSnapshot {
            version: "evaluated-streaming".into(),
            inputs: vec![InputSchema {
                name: "values".into(),
                fields: vec![Field {
                    id: FieldId(8),
                    name: "value".into(),
                    value_type: if decoded {
                        ValueType::binary(true)
                    } else {
                        ValueType::int64(true)
                    },
                }],
                shape: Shape::Vector,
                row_domain: "source-domain".into(),
                active_geometry: None,
                host: None,
            }],
            ..SchemaSnapshot::default()
        };
        let environment = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        let mut relations = vec![Relation {
            literal_boundary: false,
            id: RelationId(0),
            kind: RelationKind::Read {
                input: "values".into(),
                fields: vec![ReadField {
                    source: FieldId(8),
                    output: FieldId(9),
                }],
            },
            presentation: Default::default(),
        }];
        let mut expressions = vec![Expression {
            id: ExprId(0),
            kind: ExprKind::Field {
                reference: FieldRef::Id { field: FieldId(9) },
            },
            presentation: Default::default(),
        }];
        let mut value = ExprId(0);
        if decoded {
            for operation in [Operation::GeomFromWkb, Operation::X] {
                let id = ExprId(expressions.len() as u32);
                expressions.push(Expression {
                    id,
                    kind: ExprKind::Call {
                        operation: operation.id().into(),
                        arguments: vec![value],
                    },
                    presentation: Default::default(),
                });
                value = id;
            }
        }
        let mut relation = RelationId(0);
        if projected {
            relation = RelationId(1);
            relations.push(Relation {
                literal_boundary: false,
                id: relation,
                kind: RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![NamedExpr {
                        output: FieldId(10),
                        name: "output".into(),
                        expression: value,
                    }],
                },
                presentation: Default::default(),
            });
            value = ExprId(expressions.len() as u32);
            expressions.push(Expression {
                id: value,
                kind: ExprKind::Field {
                    reference: FieldRef::Id { field: FieldId(10) },
                },
                presentation: Default::default(),
            });
        }
        let normalized = NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations,
            expressions,
            root: Root::Evaluate {
                left: Some(relation),
                right: None,
                expression: value,
                policy: PairPolicy::ScalarBroadcast {
                    scalar: Side::Right,
                },
                nulls: NullConversion::Preserve,
            },
        };
        let outcome = cugeo_geometry_plan::bind(&normalized, &schema, &environment, &limits);
        let BindingOutcome::Bound { plan, .. } = outcome else {
            panic!("the evaluated vector must bind: {outcome:?}")
        };
        let implementation = ImplementationIdentity::try_new(
            "streaming-tests",
            "canonical-rows",
            1,
            "11".repeat(32),
            "spatial-cudf-v1",
            [(plan.semantic_profile(), plan.semantic_profile_digest())],
            BTreeMap::new(),
            BTreeMap::from([("requirements.rs".into(), "22".repeat(32))]),
            CapabilityLimits::default(),
        )
        .unwrap();
        let physical = lower(&plan, &implementation).unwrap();
        let operations = physical
            .graph()
            .stages()
            .iter()
            .flat_map(|stage| stage.operations())
            .collect::<Vec<_>>();
        let observed = ObservedFamilies::new();
        let keys = UniqueKeys::new();
        let analysis = Analysis::new(&plan, hints, &observed, &keys, JoinSides::Declared);
        let inputs = input_requirements(&analysis, &operations, &InputMetadata::default());
        check(&analysis, inputs)
    }

    /// A Point decode of a column whose declaration admits no Point is
    /// refused, naming the column, its input and its declaration; a region
    /// decode of it, a Point decode of a column declared to admit Points and
    /// a Point decode of an undeclared column are not.
    #[test]
    fn a_point_decode_outside_the_declared_families_is_refused() {
        use crate::data::c_abi::{
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        };
        let decoding = |inputs: &[InputRequirement], family: FamilyRequirement| {
            let [input] = inputs else {
                panic!("the fixture must bind exactly its one source Read")
            };
            let mut input = input.clone();
            input.families = BTreeMap::from([("value".to_owned(), family)]);
            vec![input]
        };
        let declaring =
            |mask: u32| GeometryHints::from([(("values".to_owned(), "value".to_owned()), mask)]);
        with_evaluated(
            true,
            false,
            &declaring(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
            |analysis, inputs| {
                assert_eq!(
                point_decode_outside_bounds(
                    analysis,
                    &decoding(&inputs, FamilyRequirement::Point)
                ),
                Some((
                    "spatial operands".to_owned(),
                    "column value of input values would decode as Points, but it is declared 0x4 (Polygon)"
                        .to_owned()
                ))
            );
                assert_eq!(
                    point_decode_outside_bounds(
                        analysis,
                        &decoding(&inputs, FamilyRequirement::Region)
                    ),
                    None
                );
            },
        );
        for hints in [
            declaring(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
            GeometryHints::new(),
        ] {
            with_evaluated(true, false, &hints, |analysis, inputs| {
                assert_eq!(
                    point_decode_outside_bounds(
                        analysis,
                        &decoding(&inputs, FamilyRequirement::Point)
                    ),
                    None,
                    "{hints:?}"
                );
            });
        }
    }

    #[test]
    fn evaluated_preserved_read_is_resident_in_both_candidate_branches() {
        for decoded in [false, true] {
            let inputs = evaluated_inputs(decoded, false);
            let [input] = inputs.as_slice() else {
                panic!("the fixture must bind exactly its one source Read")
            };
            assert_eq!(input.per_row_points(), decoded);
            assert!(
                !input.streamed,
                "a preserved source domain cannot span independent scanner domains"
            );
        }
    }

    #[test]
    fn evaluated_project_domain_keeps_its_source_stream_eligible() {
        for decoded in [false, true] {
            let inputs = evaluated_inputs(decoded, true);
            let [input] = inputs.as_slice() else {
                panic!("the fixture must bind exactly its one source Read")
            };
            assert_eq!(input.per_row_points(), decoded);
            assert!(input.streamed, "the computed domain consumes source chunks");
        }
    }
}
