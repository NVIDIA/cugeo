// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Chooses and admits one row-range partitioned input and supplies the scan
//! carriers for [`FileQueryRuntime::execute_partitioned`].

use super::{
    attempt::validate_scan_chunks, FileQueryError, FileQueryRuntime, FileQueryStage, ResolvedInput,
    ScanChunk,
};
use crate::grouped_request::{GroupedInputProjection, GroupedRequestLimits};

/// A streamed input of [`FileQueryRuntime::execute_partitioned`]: its loaded
/// first chunk and the plan its later chunks are loaded from.
pub struct StreamedScan<'a, T, S> {
    pub first_chunk: T,
    pub source: &'a S,
    pub projection: &'a GroupedInputProjection,
    pub chunks: &'a [ScanChunk],
}

/// A partitioned input of [`FileQueryRuntime::execute_partitioned`]: its
/// position among the resident tables (holding its 0-row table) and the
/// planned partitions, contiguous from row 0.
#[derive(Clone, Copy)]
pub struct PartitionedScan<'a, S> {
    pub input: usize,
    pub source: &'a S,
    pub projection: &'a GroupedInputProjection,
    pub partitions: &'a [ScanChunk],
}

/// What [`FileQueryRuntime::plan_partitioned_input`] is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionRequest {
    /// Partitions only if the input is not expected to fit resident.
    IfNeeded,
    /// An execution holding the input ran out of device memory: always
    /// partitions, each at most half the input and within the measured
    /// available memory, then halved `halvings` more times; `None` once
    /// that is below the runtime's smallest partition.
    AfterExhaustion { halvings: u32 },
}

/// A retry's partition request: start at `halvings` and plan more than
/// `more_than` partitions (the count that failed).
#[derive(Clone, Copy, Debug)]
pub(super) struct Retry {
    pub(super) halvings: u32,
    pub(super) more_than: usize,
}

pub(super) enum PartitionPlan {
    Resident,
    /// `halvings`: the [`PartitionRequest::AfterExhaustion`] level planned,
    /// `None` for an up-front plan.
    Partitions {
        partitions: Vec<ScanChunk>,
        halvings: Option<u32>,
    },
    /// A retry found no plan with more partitions than the one that failed.
    NoSmaller,
}

/// The binding index of the request's partitionable input, if the runtime
/// can execute one. At most one input is partitioned.
pub(super) fn candidate<R: FileQueryRuntime>(
    runtime: &R,
    bindings: &[ResolvedInput<R::Source>],
) -> Option<usize> {
    if !runtime.supports_streamed_scan() {
        return None;
    }
    bindings
        .iter()
        .position(|binding| binding.projection.partitionable())
}

/// Plan the partitionable input `binding`: up front (`retry` unset), or
/// after an exhaustion with more partitions than `retry.more_than`, halving
/// from `retry.halvings` until the runtime plans more or has none smaller.
pub(super) fn plan<R: FileQueryRuntime>(
    runtime: &mut R,
    context: &mut R::Context,
    program: &mut R::Program,
    binding: &ResolvedInput<R::Source>,
    streamed: Option<&ResolvedInput<R::Source>>,
    retry: Option<Retry>,
    limits: GroupedRequestLimits,
) -> Result<PartitionPlan, FileQueryError> {
    let mut plan = |request| {
        runtime
            .plan_partitioned_input(
                context,
                program,
                &binding.source,
                &binding.projection,
                streamed.map(|streamed| (&streamed.source, &streamed.projection)),
                request,
            )
            .map_err(|error| FileQueryError::runtime::<R>(FileQueryStage::InputLoad, error))
    };
    let Some(retry) = retry else {
        return match plan(PartitionRequest::IfNeeded)?.filter(|partitions| partitions.len() > 1) {
            None => Ok(PartitionPlan::Resident),
            Some(partitions) => {
                validate_scan_chunks(&partitions, limits)?;
                Ok(PartitionPlan::Partitions {
                    partitions,
                    halvings: None,
                })
            }
        };
    };
    for halvings in retry.halvings..u64::BITS {
        let Some(partitions) = plan(PartitionRequest::AfterExhaustion { halvings })? else {
            break;
        };
        if partitions.len() > retry.more_than {
            validate_scan_chunks(&partitions, limits)?;
            return Ok(PartitionPlan::Partitions {
                partitions,
                halvings: Some(halvings),
            });
        }
    }
    Ok(PartitionPlan::NoSmaller)
}
