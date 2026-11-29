// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The test-only hook that makes the resident attempt of an execution
//! with a partitionable input, or with a table two or more Reads share, run
//! out of device memory, so the retry with that input in partitions, or with
//! a Read streamed beside its pair-join partner, can be exercised on small
//! data.

use super::*;

/// `input-load`: loading a partitionable input resident reads and decodes
/// it, then fails. `execution`: the execution after such a load runs, then
/// fails after its result is released. `chunk`: that execution's streamed
/// chunk reads fail after the first chunk, so the native execution aborts
/// mid-flight. `shared-input-load` and `shared-execution`: as `input-load`
/// and `execution`, for the resident load of a table that two or more Reads
/// bind instead. Each fails with `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`.
const RESIDENT_EXHAUSTION_OVERRIDE: &str = "CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResidentExhaustion {
    InputLoad,
    Execution,
    Chunk,
}

/// The resident load that arms a [`ResidentExhaustion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArmedBy {
    /// A partitionable input.
    Partitionable,
    /// A table that two or more Reads bind.
    Shared,
}

fn resident_exhaustion() -> Result<Option<(ResidentExhaustion, ArmedBy)>, NativeGroupedRequestError>
{
    let Some(value) = std::env::var_os(RESIDENT_EXHAUSTION_OVERRIDE) else {
        return Ok(None);
    };
    match value.to_str() {
        Some("input-load") => Ok(Some((
            ResidentExhaustion::InputLoad,
            ArmedBy::Partitionable,
        ))),
        Some("execution") => Ok(Some((
            ResidentExhaustion::Execution,
            ArmedBy::Partitionable,
        ))),
        Some("chunk") => Ok(Some((ResidentExhaustion::Chunk, ArmedBy::Partitionable))),
        Some("shared-input-load") => Ok(Some((ResidentExhaustion::InputLoad, ArmedBy::Shared))),
        Some("shared-execution") => Ok(Some((ResidentExhaustion::Execution, ArmedBy::Shared))),
        _ => Err(NativeGroupedRequestError::contract(
            "execute resident attempt",
            format!("unknown {RESIDENT_EXHAUSTION_OVERRIDE} value"),
        )),
    }
}

#[cfg(test)]
thread_local! {
    static INJECTED_EXHAUSTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn injected_exhaustions() -> u64 {
    INJECTED_EXHAUSTIONS.with(std::cell::Cell::get)
}

pub(super) fn injected_exhaustion(operation: &'static str) -> NativeGroupedRequestError {
    #[cfg(test)]
    INJECTED_EXHAUSTIONS.with(|count| count.set(count.get() + 1));
    NativeGroupedRequestError {
        operation,
        status: Some(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED),
        detail: "injected resident-attempt device memory exhaustion".to_owned(),
        observed_family_refusal: false,
        refuted: None,
        capability_gap: false,
        conflicting_library: None,
        bare_detail: false,
        exhausted_device: false,
        input_row_rejected: false,
    }
}

impl NativeGroupedRequestRuntime {
    /// After an input loaded resident that arms the hook: fail now
    /// (`input-load`) or arm the failure of the execution that follows.
    pub(super) fn after_resident_load(
        &mut self,
        projection: &GroupedInputProjection,
    ) -> Result<(), NativeGroupedRequestError> {
        let Some((exhaustion, armed_by)) = resident_exhaustion()? else {
            return Ok(());
        };
        let arms = match armed_by {
            ArmedBy::Partitionable => projection.partitionable(),
            ArmedBy::Shared => projection.reads().len() > 1,
        };
        match exhaustion {
            _ if !arms => Ok(()),
            ResidentExhaustion::InputLoad => Err(injected_exhaustion(
                "cugeo_geometry_cudf_context_decode_wkb_device",
            )),
            _ => {
                self.resident_exhaustion_armed = true;
                Ok(())
            }
        }
    }

    /// The armed failure of this execution, if any (disarming it).
    pub(super) fn take_armed_exhaustion(
        &mut self,
    ) -> Result<Option<ResidentExhaustion>, NativeGroupedRequestError> {
        if !std::mem::take(&mut self.resident_exhaustion_armed) {
            return Ok(None);
        }
        Ok(resident_exhaustion()?.map(|(exhaustion, _)| exhaustion))
    }
}
