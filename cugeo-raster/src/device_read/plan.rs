// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

enum DeviceReadPlanBackend {
    #[cfg(feature = "nvtiff")]
    NvTiff(Arc<crate::nvtiff::NvTiffBatchPlan>),
    #[cfg(not(feature = "nvtiff"))]
    #[allow(dead_code)]
    Unavailable,
}

/// Immutable generic device-read plan. Its request array is pointer-free and
/// its backend policy is explicit and inspectable.
pub struct DeviceReadPlan {
    backend_policy: DeviceReadBackendPolicy,
    backend: DeviceReadPlanBackend,
}

impl DeviceReadPlan {
    pub fn from_dataset(
        dataset: Arc<crate::io::Dataset>,
        specifications: Vec<DeviceReadRequestSpec>,
        backend_policy: DeviceReadBackendPolicy,
    ) -> Result<Self> {
        match backend_policy {
            DeviceReadBackendPolicy::NvTiff => {
                #[cfg(feature = "nvtiff")]
                {
                    let plan = Arc::new(crate::nvtiff::NvTiffBatchPlan::from_dataset(
                        dataset,
                        specifications,
                    )?);
                    Ok(Self {
                        backend_policy,
                        backend: DeviceReadPlanBackend::NvTiff(plan),
                    })
                }
                #[cfg(not(feature = "nvtiff"))]
                {
                    let _ = (dataset, specifications);
                    Err(Error::Unsupported(
                        "library was built without the nvtiff feature".into(),
                    ))
                }
            }
            DeviceReadBackendPolicy::NvImageCodec => {
                let _ = (dataset, specifications);
                Err(Error::Unsupported(
                    "nvImageCodec multi-ROI device-read planning is not qualified".into(),
                ))
            }
        }
    }

    pub const fn backend_policy(&self) -> DeviceReadBackendPolicy {
        self.backend_policy
    }

    pub fn specifications(&self) -> &[DeviceReadRequestSpec] {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPlanBackend::NvTiff(plan) => plan.specifications(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPlanBackend::Unavailable => &[],
        }
    }

    pub fn logical_output_bytes(&self) -> usize {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPlanBackend::NvTiff(plan) => plan.logical_output_bytes(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPlanBackend::Unavailable => 0,
        }
    }

    pub fn addressed_output_bytes(&self) -> usize {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPlanBackend::NvTiff(plan) => plan.addressed_output_bytes(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPlanBackend::Unavailable => 0,
        }
    }

    pub fn caller_output_capacity_bytes(&self) -> usize {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPlanBackend::NvTiff(plan) => plan.caller_output_capacity_bytes(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPlanBackend::Unavailable => 0,
        }
    }

    pub fn planning_time_ns(&self) -> u64 {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPlanBackend::NvTiff(plan) => plan.planning_time_ns(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPlanBackend::Unavailable => 0,
        }
    }

    pub fn explain_json(&self) -> String {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPlanBackend::NvTiff(plan) => plan.explain_json(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPlanBackend::Unavailable => {
                unreachable!("unavailable device-read plans cannot be constructed")
            }
        }
    }

    /// Prepare the selected backend on the explicit caller stream
    /// in the current CUDA context.
    ///
    /// # Safety
    /// `stream` must be valid in the current context until prepared close and
    /// completion of every execution. The context must outlive all owners.
    pub unsafe fn prepare(
        self: &Arc<Self>,
        stream: usize,
        options: DeviceReadPrepareOptions,
    ) -> Result<DeviceReadPrepared> {
        #[cfg(feature = "nvtiff")]
        {
            let (device_info, pinned_info) = crate::nvtiff::validate_external_resources(
                &options.device_resource,
                &options.pinned_resource,
            )?;
            let device_capacity =
                usize::try_from(device_info.hard_capacity_bytes).map_err(|_| {
                    Error::ResourceLimit("device-resource hard capacity does not fit usize".into())
                })?;
            let pinned_capacity =
                usize::try_from(pinned_info.hard_capacity_bytes).map_err(|_| {
                    Error::ResourceLimit("pinned-resource hard capacity does not fit usize".into())
                })?;
            let admission_bytes = self
                .caller_output_capacity_bytes()
                .checked_add(device_capacity)
                .and_then(|value| value.checked_add(pinned_capacity))
                .ok_or_else(|| {
                    Error::ResourceLimit("device-read admission size overflow".into())
                })?;
            let device_alignment = usize::try_from(device_info.guaranteed_alignment_bytes)
                .map_err(|_| {
                    Error::ResourceLimit("device-resource alignment does not fit usize".into())
                })?;
            let pinned_alignment = usize::try_from(pinned_info.guaranteed_alignment_bytes)
                .map_err(|_| {
                    Error::ResourceLimit("pinned-resource alignment does not fit usize".into())
                })?;
            let admission_alignment = device_alignment.max(pinned_alignment).max(1);
            let mut backend = match &self.backend {
                DeviceReadPlanBackend::NvTiff(plan) => {
                    DeviceReadPreparedBackend::NvTiff(plan.prepare_with_resources(
                        stream,
                        options.device_resource.clone(),
                        options.pinned_resource.clone(),
                    )?)
                }
            };
            match &mut backend {
                DeviceReadPreparedBackend::NvTiff(prepared) => {
                    prepared.attach_admission(&options.admission)?
                }
            }
            Ok(DeviceReadPrepared {
                plan: Arc::clone(self),
                backend: Some(backend),
                device_resource: options.device_resource,
                pinned_resource: options.pinned_resource,
                admission_bytes,
                admission_alignment,
            })
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (stream, options);
            Err(Error::Unsupported(
                "no qualified device-read backend is enabled".into(),
            ))
        }
    }

    /// Prepare an explicitly sized, retained-capacity-bounded decoder pool.
    ///
    /// # Safety
    /// Every member stream must be valid in the common current CUDA context
    /// and remain alive until the pool and all executions are closed.
    pub unsafe fn prepare_pool(
        self: &Arc<Self>,
        options: DeviceReadPoolPrepareOptions,
    ) -> Result<DeviceReadPreparedPool> {
        DeviceReadPreparedPool::new(Arc::clone(self), options)
    }
}
