// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::planning_cuda::{Counters, Limits, Planning};
use super::GeolocationGrid;
use crate::tiff::writer_session::{writer_workspace, AdmissionScope};
use crate::{Error, GeoGrid, MemoryAdmission, Result};
use std::mem::size_of;

pub(crate) struct Request<'g, 'q> {
    pub(crate) geometry: GeolocationGrid<'g>,
    pub(crate) destination_crs: &'q str,
    pub(crate) grid_override: crate::raster_grid::GridOverride,
    pub(crate) context: usize,
    pub(crate) stream: usize,
    pub(crate) producer_events: &'q [usize],
    pub(crate) budget_bytes: usize,
    pub(crate) retained_input_bytes: usize,
    pub(crate) retained_output_bytes: Option<usize>,
}

#[derive(Default)]
pub(crate) struct Receipt {
    pub(crate) budget_bytes: usize,
    pub(crate) known_peak_bytes: usize,
    pub(crate) control_bytes: usize,
    pub(crate) retained_input_bytes: usize,
    pub(crate) retained_output_bytes: Option<usize>,
    pub(crate) attempts: usize,
    pub(crate) resource_retries: usize,
    pub(crate) admission_requests: u64,
    pub(crate) admission_acquired: u64,
    pub(crate) work_counts_complete: bool,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("planning admission extent overflows".into()))
}

pub(crate) fn suggested_output(
    request: Request<'_, '_>,
    receipt: &mut Receipt,
) -> Result<(GeoGrid, Counters)> {
    *receipt = Receipt {
        budget_bytes: request.budget_bytes,
        retained_input_bytes: request.retained_input_bytes,
        retained_output_bytes: request.retained_output_bytes,
        work_counts_complete: true,
        ..Receipt::default()
    };
    receipt.known_peak_bytes = add(
        request.retained_input_bytes,
        request.retained_output_bytes.unwrap_or(0),
    )?;
    let fixed = add(
        add(
            request.retained_input_bytes,
            request.retained_output_bytes.unwrap_or(0),
        )?,
        size_of::<Planning<'static>>()
            + 2 * size_of::<crate::CudaBipAllocation>()
            + size_of::<Request<'static, 'static>>()
            + size_of::<Receipt>()
            + size_of::<Counters>()
            + size_of::<Limits>()
            + size_of::<AdmissionScope>(),
    )?;
    let mut records = 16usize;
    let mut limits = Limits::default();
    loop {
        let control = add(
            MemoryAdmission::required_control_bytes(records)?,
            2 * size_of::<usize>(),
        )?;
        let capacity = request
            .budget_bytes
            .checked_sub(control)
            .filter(|n| *n > fixed)
            .ok_or_else(|| {
                Error::ResourceLimit("planning control and retained storage exceed capacity".into())
            })?;
        let admission = MemoryAdmission::try_new(capacity, records)?;
        receipt.attempts = add(receipt.attempts, 1)?;
        receipt.control_bytes = receipt.control_bytes.max(control);
        limits.selected = false;
        let result = (|| {
            let _scope = AdmissionScope::enter(&admission);
            let _fixed = writer_workspace(fixed)?;
            let mut planning = Planning::new_impl(
                request.geometry,
                request.context,
                Some(capacity - fixed),
                request.stream,
                request.producer_events,
                Some(admission.clone()),
                &mut limits,
            )?;
            planning.prepare_inverse()?;
            planning.release_unused_schedule();
            let grid = planning.suggested_output(request.destination_crs, request.grid_override)?;
            Ok((grid, planning.counters()?))
        })();
        let info = admission.info()?;
        receipt.known_peak_bytes = receipt.known_peak_bytes.max(add(control, info.peak_bytes)?);
        receipt.admission_requests = receipt
            .admission_requests
            .checked_add(info.requests)
            .ok_or_else(|| Error::ResourceLimit("planning admission count overflows".into()))?;
        receipt.admission_acquired = receipt
            .admission_acquired
            .checked_add(info.acquired)
            .ok_or_else(|| Error::ResourceLimit("planning admission count overflows".into()))?;
        if info.current_bytes != 0 {
            return Err(Error::Internal(
                "planning storage remains admitted after completion".into(),
            ));
        }
        match result {
            Ok(value) => return Ok(value),
            Err(Error::ResourceLimit(_)) if info.tracker_failures != 0 => {
                records = records.checked_mul(2).ok_or_else(|| {
                    Error::ResourceLimit("planning tracking extent overflows".into())
                })?;
            }
            Err(Error::ResourceLimit(_)) if limits.reduce() => {}
            Err(error) => {
                receipt.work_counts_complete = false;
                return Err(error);
            }
        }
        receipt.work_counts_complete = false;
        receipt.resource_retries = add(receipt.resource_retries, 1)?;
    }
}
