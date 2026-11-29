// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tiff::writer_session::{writer_workspace, AdmissionScope};
use crate::{Error, MemoryAdmission, MemoryAdmissionLease, Result};

/// Known retained host requests and preparation peak. Delegated CUDA
/// construction includes admitted device overlap in the peak. Opaque foreign
/// library and transport allocations remain unknown; these are requested
/// payload bounds, not process memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMemoryInfo {
    pub budget_bytes: usize,
    pub retained_input_bytes: usize,
    pub overlap_bytes: usize,
    pub retained_bytes: usize,
    pub known_peak_bytes: usize,
    pub control_bytes: usize,
    pub attempts: usize,
    pub resource_retries: usize,
    pub admission_requests: u64,
    pub admission_acquired: u64,
}

impl serde::Serialize for HostMemoryInfo {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        macro_rules! fields {
            ($($field:ident),*) => { $(map.serialize_entry(stringify!($field), &self.$field)?;)* };
        }
        fields!(
            budget_bytes,
            retained_input_bytes,
            overlap_bytes,
            retained_bytes,
            known_peak_bytes,
            control_bytes,
            attempts,
            resource_retries,
            admission_requests,
            admission_acquired
        );
        map.serialize_entry("opaque_resources_bytes", &None::<usize>)?;
        map.serialize_entry("delegated_allocation_count", &None::<usize>)?;
        map.end()
    }
}

pub(crate) struct HostAdmission {
    pub(crate) admission: MemoryAdmission,
    pub(crate) receipt: HostMemoryInfo,
}

pub(crate) struct HostScope {
    _scope: AdmissionScope,
    _input: Option<MemoryAdmissionLease>,
}

impl HostAdmission {
    pub(crate) fn prepare<T>(
        budget_bytes: usize,
        retained_input_bytes: usize,
        overlap_bytes: usize,
        fixed_owner_bytes: usize,
        mut build: impl FnMut(Option<MemoryAdmissionLease>, &MemoryAdmission) -> Result<T>,
    ) -> Result<(T, Self)> {
        if budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "host storage cap must be positive".into(),
            ));
        }
        let mut receipt = HostMemoryInfo {
            budget_bytes,
            retained_input_bytes,
            overlap_bytes,
            ..Default::default()
        };
        let mut records = 16usize;
        loop {
            let control = add(
                MemoryAdmission::required_control_bytes(records)?,
                2 * std::mem::size_of::<usize>(),
            )?;
            let minimum = add(add(retained_input_bytes, overlap_bytes)?, fixed_owner_bytes)?;
            if add(control, minimum)? > budget_bytes {
                return Err(Error::ResourceLimit(
                    "host preparation controls and retained owners exceed capacity".into(),
                ));
            }
            let capacity = budget_bytes
                .checked_sub(control)
                .filter(|n| *n != 0)
                .ok_or_else(|| {
                    Error::ResourceLimit("host preparation controls exceed capacity".into())
                })?;
            let state = Self {
                admission: MemoryAdmission::try_new(capacity, records)?,
                receipt: HostMemoryInfo {
                    control_bytes: control,
                    ..receipt
                },
            };
            let result = (|| {
                let _scope = state.enter()?;
                let _overlap = writer_workspace(overlap_bytes)?;
                build(writer_workspace(fixed_owner_bytes)?, &state.admission)
            })();
            let info = state.admission.info()?;
            receipt.known_peak_bytes = receipt.known_peak_bytes.max(add(control, info.peak_bytes)?);
            receipt.attempts = add(receipt.attempts, 1)?;
            match result {
                Ok(value) => {
                    return Ok((
                        value,
                        Self {
                            receipt: HostMemoryInfo {
                                control_bytes: control,
                                ..receipt
                            },
                            ..state
                        },
                    ))
                }
                Err(Error::ResourceLimit(_)) if info.tracker_failures != 0 => {
                    records = records.checked_mul(2).ok_or_else(|| {
                        Error::ResourceLimit("host tracking extent overflows".into())
                    })?;
                    receipt.resource_retries = add(receipt.resource_retries, 1)?;
                    receipt.admission_requests = receipt
                        .admission_requests
                        .checked_add(info.requests)
                        .ok_or_else(|| {
                            Error::ResourceLimit("host admission count overflows".into())
                        })?;
                    receipt.admission_acquired = receipt
                        .admission_acquired
                        .checked_add(info.acquired)
                        .ok_or_else(|| {
                            Error::ResourceLimit("host admission count overflows".into())
                        })?;
                }
                Err(error) => return Err(error),
            }
        }
    }

    pub(crate) fn enter(&self) -> Result<HostScope> {
        self.enter_with_input(self.receipt.retained_input_bytes)
    }

    pub(crate) fn enter_with_input(&self, retained_input_bytes: usize) -> Result<HostScope> {
        let scope = AdmissionScope::enter(&self.admission);
        let input = writer_workspace(retained_input_bytes)?;
        Ok(HostScope {
            _scope: scope,
            _input: input,
        })
    }

    pub(crate) fn info(&self) -> Result<HostMemoryInfo> {
        let info = self.admission.info()?;
        let mut receipt = self.receipt;
        receipt.retained_bytes = add(receipt.control_bytes, info.current_bytes)?;
        receipt.known_peak_bytes = receipt
            .known_peak_bytes
            .max(add(receipt.control_bytes, info.peak_bytes)?);
        receipt.admission_requests = receipt
            .admission_requests
            .checked_add(info.requests)
            .ok_or_else(|| Error::ResourceLimit("source admission count overflows".into()))?;
        receipt.admission_acquired = receipt
            .admission_acquired
            .checked_add(info.acquired)
            .ok_or_else(|| Error::ResourceLimit("source admission count overflows".into()))?;
        Ok(receipt)
    }
}

pub(crate) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("source metadata extent overflows".into()))
}

pub(crate) fn retain(
    target: &mut Option<MemoryAdmissionLease>,
    lease: Option<MemoryAdmissionLease>,
) -> Result<()> {
    if let Some(lease) = lease {
        if let Some(current) = target {
            current.absorb(lease)?;
        } else {
            *target = Some(lease);
        }
    }
    Ok(())
}
