// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Error, FileSource, Result};
use std::sync::Arc;

/// Codec-discriminated input to a file warp. JPEG2000 preparation snapshots the
/// opened source before returning; subsequent reader close cannot invalidate it.
pub enum FileWarpSource<'a> {
    Tiff(Arc<crate::io::Dataset>),
    Jpeg2000(&'a crate::Jpeg2000Source),
}

impl FileSource {
    pub(crate) fn tiff(&self) -> Result<&crate::RasterSource> {
        match self {
            Self::Dataset(source) => Ok(source.as_raster_source()),
            #[cfg(feature = "orthorect")]
            Self::Native(source) => Ok(source),
            Self::Jpeg2000(_) => Err(Error::Unsupported(
                "missing capability: host JPEG2000 file warp".into(),
            )),
        }
    }

    pub(crate) fn memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        match self {
            Self::Jpeg2000(source) => source.memory.info().map(Some),
            _ => self.tiff()?.source_memory_info(),
        }
    }

    pub(super) fn schema(&self, image: usize) -> Result<(usize, usize, usize, crate::DataType)> {
        match self {
            Self::Jpeg2000(source) => {
                if image != 0 {
                    return Err(Error::InvalidArgument(
                        "JPEG2000 image index must be zero".into(),
                    ));
                }
                let info = &source.info;
                Ok((info.width, info.height, info.components, info.dtype))
            }
            _ => {
                let info = self.tiff()?.dataset_info().image(image).ok_or_else(|| {
                    Error::InvalidArgument("file image index is unavailable".into())
                })?;
                let dtype = info.legacy_dtype().ok_or_else(|| {
                    Error::Unsupported("missing capability: native file sample type".into())
                })?;
                Ok((info.width(), info.height(), info.bands(), dtype))
            }
        }
    }
}

pub(crate) struct Jpeg2000FileSource {
    pub(crate) info: crate::Jpeg2000Info,
    #[cfg(feature = "nvjpeg2k")]
    pub(crate) snapshot: Arc<Vec<u8>>,
    memory: crate::io::host_memory::HostAdmission,
    _reservation: Option<crate::MemoryAdmissionLease>,
}

impl Jpeg2000FileSource {
    pub(super) fn prepare(
        source: &crate::Jpeg2000Source,
        budget: usize,
        retained: usize,
    ) -> Result<Self> {
        source.require_process()?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, budget, retained);
            Err(Error::Unsupported(
                "missing capability: JPEG2000 file warp requires nvjpeg2k".into(),
            ))
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            use crate::io::host_memory::{add, HostAdmission};
            // The opened descriptor, rather than its possibly replaced path,
            // supplies the snapshot extent. Parser allocations share this scope.
            let bytes = source.compressed_bytes()?;
            let fixed = add(
                bytes,
                add(
                    source.info().codec.len(),
                    std::mem::size_of::<Self>()
                        + std::mem::size_of::<Vec<u8>>()
                        + 2 * std::mem::size_of::<usize>(),
                )?,
            )?;
            let ((info, snapshot, reservation), memory) =
                HostAdmission::prepare(budget, retained, 0, fixed, |reservation, _| {
                    for band in 0..source.info().components {
                        source.mask_source(band)?;
                    }
                    let snapshot = source.file_warp_snapshot()?;
                    if snapshot.capacity() > bytes {
                        return Err(Error::ResourceLimit(
                            "JPEG2000 retained snapshot exceeds reservation".into(),
                        ));
                    }
                    Ok((source.info().clone(), snapshot, reservation))
                })?;
            Ok(Self {
                info,
                snapshot,
                memory,
                _reservation: reservation,
            })
        }
    }
}
