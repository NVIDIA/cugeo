// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{ImageDecode, Jpeg2000FileSource};
use crate::jpeg2000_batch_accounting::{Account, Charge};
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::nvjpeg2k::{BatchDecoder, BatchLane};
use crate::{CudaLayoutCopyExecution, CudaLayoutCopyPrepared, Error, Result};
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};

extern "C" {
    fn cugeo_raster_nvjpeg2k_file_records_impl(components: usize) -> usize;
}

pub(super) struct Decoder {
    lane: Option<Arc<BatchLane>>,
    decoder: Option<BatchDecoder>,
    resources: (crate::MemoryResource, crate::MemoryResource),
    account: Arc<Account>,
    _records: Charge,
    opening_peak: usize,
}

impl Decoder {
    pub(super) unsafe fn new(
        source: &Jpeg2000FileSource,
        context: usize,
        device: i32,
        budget: usize,
        outside: usize,
    ) -> Result<Arc<Self>> {
        let account = Account::new(budget);
        let _outside = account
            .charge(outside)
            .ok_or_else(|| Error::ResourceLimit("JPEG2000 file owners exceed capacity".into()))?;
        let native = cugeo_raster_nvjpeg2k_file_records_impl(source.info.components);
        let records = native
            .checked_add(
                std::mem::size_of::<Self>()
                    + std::mem::size_of::<BatchDecoder>()
                    + std::mem::size_of::<BatchLane>()
                    + std::mem::size_of::<Account>()
                    + std::mem::size_of::<(Mutex<u64>, Condvar)>()
                    + 8 * std::mem::size_of::<usize>(),
            )
            .filter(|_| native != 0)
            .ok_or_else(|| Error::ResourceLimit("JPEG2000 codec records overflow".into()))?;
        let reservation = account.charge(records).ok_or_else(|| {
            Error::ResourceLimit("JPEG2000 file decoder records exceed capacity".into())
        })?;
        let resource = |residency| -> Result<crate::MemoryResource> {
            crate::MemoryResource::cuda_async_pool_admitted(
                crate::MemoryResourceOptions::new(
                    crate::MemoryResourceKind::CudaAsyncPool,
                    residency,
                    context,
                    device,
                    256,
                    budget,
                    1,
                )?,
                &account.native_budget(),
            )
        };
        let resources = (
            resource(Residency::CudaDevice)?,
            resource(Residency::PinnedHost)?,
        );
        let mut result = Self {
            lane: None,
            decoder: None,
            resources,
            account: account.clone(),
            _records: reservation,
            opening_peak: 0,
        };
        let available = Arc::new((Mutex::new(0), Condvar::new()));
        result.decoder = Some(BatchDecoder::new(
            &source.info,
            context,
            source.snapshot.clone(),
            0,
            0,
            1,
            &available,
            1024 * 1024,
            None,
            Some(&result.resources),
        )?);
        result.lane = Some(Arc::new(result.decoder.as_mut().unwrap().lane()?));
        result.opening_peak = account.peak_bytes().saturating_sub(outside);
        Ok(Arc::new(result))
    }

    pub(super) fn retained_bytes(&self) -> Result<usize> {
        self.resources.0.info()?;
        self.resources.1.info()?;
        Ok(self.account.current_bytes())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.lane.take();
        self.decoder.take();
    }
}

pub(super) struct Decode {
    copy: Option<CudaLayoutCopyExecution<'static>>,
    owner: Option<Arc<Decoder>>,
    claimed: bool,
    _records: Charge,
    peak: usize,
    copied_bytes: usize,
    uploaded_bytes: usize,
}

impl Decode {
    /// The controller retains both image allocations until this lease drains.
    /// Codec pools retain live storage across waves under the same file cap.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn enqueue(
        owner: Arc<Decoder>,
        source: &Jpeg2000FileSource,
        indexes: &[u32],
        window: crate::PixelWindow,
        raw: *mut c_void,
        raw_bytes: usize,
        output: *mut c_void,
        output_bytes: usize,
        resource: &crate::MemoryResource,
        context: usize,
        stream: usize,
        outside: usize,
    ) -> Result<Self> {
        let identity = indexes.len() == source.info.components
            && indexes
                .iter()
                .enumerate()
                .all(|(i, &band)| band as usize == i + 1);
        let layout_records = if identity {
            0
        } else {
            CudaLayoutCopyPrepared::requested_storage_bytes(indexes.len())?
        };
        let records = std::mem::size_of::<Self>()
            .checked_add(layout_records)
            .ok_or_else(|| {
                Error::ResourceLimit("JPEG2000 file decoder records exceed capacity".into())
            })?;
        let account = owner.account.clone();
        let _outside = account.charge(outside).ok_or_else(|| {
            Error::ResourceLimit("JPEG2000 live file storage exceeds capacity".into())
        })?;
        account.reset_peak();
        let reservation = account.charge(records).ok_or_else(|| {
            Error::ResourceLimit("JPEG2000 file decoder records exceed capacity".into())
        })?;
        let mut result = Self {
            copy: None,
            owner: Some(owner),
            claimed: false,
            _records: reservation,
            peak: 0,
            copied_bytes: 0,
            uploaded_bytes: 0,
        };
        let lane = result.owner.as_ref().unwrap().lane.as_ref().unwrap();
        if !BatchLane::try_acquire(std::slice::from_ref(lane))? {
            return Err(Error::ResourceLimit(
                "JPEG2000 file decoder slot unavailable".into(),
            ));
        }
        result.claimed = true;
        resource.order_allocation(raw, lane.stream()?)?;
        let item = source.info.dtype.size();
        let row = window
            .width
            .checked_mul(source.info.components)
            .and_then(|n| n.checked_mul(item))
            .ok_or_else(|| Error::ResourceLimit("JPEG2000 file row extent overflows".into()))?;
        let mut invoked = 0;
        lane.decode(
            None,
            crate::Window::new(window.x, window.y, window.width, window.height)?,
            raw as usize,
            raw_bytes,
            row,
            &mut invoked,
        )?;
        lane.join(stream)?;
        if !identity {
            let prepared = CudaLayoutCopyPrepared::new(
                context,
                window.width,
                window.height,
                source.info.components,
                source.info.dtype,
                Some(indexes),
            )?;
            let input = RasterView::from_raw(
                raw.cast(),
                raw_bytes,
                window.width,
                window.height,
                source.info.components,
                row,
                source.info.components * item,
                item,
                source.info.dtype,
                Residency::CudaDevice,
            )?;
            let output = RasterViewMut::from_raw(
                output.cast(),
                output_bytes,
                window.width,
                window.height,
                indexes.len(),
                window.width * indexes.len() * item,
                indexes.len() * item,
                item,
                source.info.dtype,
                Residency::CudaDevice,
            )?;
            result.copy = Some(prepared.enqueue(input, output, stream)?);
            result.copied_bytes = output_bytes;
            result.uploaded_bytes = result
                .copy
                .as_ref()
                .unwrap()
                .receipt()
                .host_to_device_transfer_bytes();
        }
        result.peak = account
            .peak_bytes()
            .saturating_sub(outside)
            .max(result.owner.as_ref().unwrap().opening_peak);
        Ok(result)
    }
}

impl ImageDecode for Decode {
    fn query(&mut self) -> Result<bool> {
        // The containing wave observes its event after the decoder's stream join.
        Ok(true)
    }
    fn close(&mut self) -> Result<()> {
        if let Some(copy) = &mut self.copy {
            copy.release()?;
        }
        if let Some(owner) = &self.owner {
            let lane = owner.lane.as_ref().unwrap();
            lane.wait()?;
            if self.claimed {
                lane.release()?;
                self.claimed = false;
            }
        }
        self.copy.take();
        self.owner.take();
        Ok(())
    }
    fn known_peak_bytes(&self) -> usize {
        self.peak
    }
    fn copied_bytes(&self) -> usize {
        self.copied_bytes
    }
    fn uploaded_bytes(&self) -> usize {
        self.uploaded_bytes
    }
}

impl Drop for Decode {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}
