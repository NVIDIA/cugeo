// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable host selection maps one-based source indexes to zero-based
//! components and checks output byte extents before device submission.

#[cfg(any(test, feature = "cuda", feature = "nvjpeg2k"))]
use crate::memory::validate_raster_view_mut;
#[cfg(any(test, feature = "cuda", feature = "nvjpeg2k"))]
use crate::DataType;
use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BandSelection {
    source_bands: usize,
    output_bands: usize,
    map: Option<Box<[u32]>>,
    map_span_bytes: usize,
    source_payload_bytes: usize,
    output_payload_bytes: usize,
}

pub(crate) fn checked_map_span(count: usize) -> Result<usize> {
    count
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| Error::ResourceLimit("band selection map span overflows size_t".into()))
}

impl BandSelection {
    pub(crate) fn new(
        source_bands: usize,
        indexes: Option<&[u32]>,
        width: usize,
        height: usize,
        dtype: impl Into<crate::tiff::NativeSampleType>,
        map_budget_bytes: usize,
    ) -> Result<Self> {
        if source_bands == 0 || width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "band selection source dimensions must be nonzero".into(),
            ));
        }
        let output_bands = match indexes {
            Some([]) => {
                return Err(Error::InvalidArgument(
                    "band selection map must not be empty".into(),
                ))
            }
            Some(indexes) => indexes.len(),
            None => source_bands,
        };
        let map_span_bytes = checked_map_span(indexes.map_or(0, |indexes| indexes.len()))?;
        let mut identity = output_bands == source_bands;
        if let Some(indexes) = indexes {
            for (position, &index) in indexes.iter().enumerate() {
                if index == 0 || usize::try_from(index).map_or(true, |value| value > source_bands) {
                    return Err(Error::InvalidArgument(
                        "band selection index is outside the source bands".into(),
                    ));
                }
                identity &= usize::try_from(index).ok() == position.checked_add(1);
            }
        }
        let element = dtype.into().size();
        let pixels = width
            .checked_mul(height)
            .and_then(|value| value.checked_mul(element))
            .ok_or_else(|| {
                Error::ResourceLimit("band selection pixel payload overflows size_t".into())
            })?;
        let source_payload_bytes = pixels.checked_mul(source_bands).ok_or_else(|| {
            Error::ResourceLimit("band selection source payload overflows size_t".into())
        })?;
        let output_payload_bytes = pixels.checked_mul(output_bands).ok_or_else(|| {
            Error::ResourceLimit("band selection output payload overflows size_t".into())
        })?;
        let map = if identity {
            None
        } else {
            if map_span_bytes > map_budget_bytes {
                return Err(Error::ResourceLimit(
                    "band selection map exceeds host budget".into(),
                ));
            }
            let indexes = indexes.expect("nonidentity selection has an explicit map");
            let mut owned = Vec::new();
            owned.try_reserve_exact(indexes.len()).map_err(|_| {
                Error::ResourceLimit("band selection map allocation exceeds host capacity".into())
            })?;
            owned.extend(indexes.iter().map(|index| index - 1));
            Some(owned.into_boxed_slice())
        };
        Ok(Self {
            source_bands,
            output_bands,
            map,
            map_span_bytes,
            source_payload_bytes,
            output_payload_bytes,
        })
    }

    #[cfg(any(test, feature = "cuda", feature = "nvjpeg2k"))]
    pub(crate) fn source_bands(&self) -> usize {
        self.source_bands
    }

    pub(crate) fn output_bands(&self) -> usize {
        self.output_bands
    }

    pub(crate) fn is_identity(&self) -> bool {
        self.map.is_none()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn map(&self) -> Option<&[u32]> {
        self.map.as_deref()
    }

    #[allow(dead_code)]
    pub(crate) fn source_index(&self, output_band: usize) -> Option<u32> {
        if output_band >= self.output_bands {
            return None;
        }
        match &self.map {
            Some(map) => map.get(output_band).copied(),
            None => u32::try_from(output_band).ok(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn map_span_bytes(&self) -> usize {
        self.map_span_bytes
    }

    #[allow(dead_code)]
    pub(crate) fn source_payload_bytes(&self) -> usize {
        self.source_payload_bytes
    }

    #[cfg(any(test, feature = "cuda", feature = "nvjpeg2k"))]
    pub(crate) fn output_payload_bytes(&self) -> usize {
        self.output_payload_bytes
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(any(test, feature = "cuda", feature = "nvjpeg2k"))]
    pub(crate) fn validate_output(
        &self,
        address: usize,
        extent: usize,
        width: usize,
        height: usize,
        dtype: DataType,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        request_count: usize,
        batch_stride: usize,
    ) -> Result<usize> {
        if request_count == 0 {
            return Err(Error::InvalidArgument(
                "band selection request count must be nonzero".into(),
            ));
        }
        let one = crate::memory::required_extent_bytes(
            width,
            height,
            self.output_bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        if request_count > 1 && batch_stride % dtype.size() != 0 {
            return Err(Error::Buffer(
                "band selection batch stride is not sample aligned".into(),
            ));
        }
        let forward = (request_count - 1)
            .checked_mul(batch_stride)
            .and_then(|value| value.checked_add(one))
            .ok_or_else(|| {
                Error::Buffer("band selection forward extent overflows size_t".into())
            })?;
        validate_raster_view_mut(
            address,
            extent,
            width,
            height,
            self.output_bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        if extent < forward {
            return Err(Error::Buffer(format!(
                "band selection destination needs {forward} bytes but declares {extent}"
            )));
        }
        address
            .checked_add(forward)
            .ok_or_else(|| Error::Buffer("band selection destination address overflows".into()))?;
        Ok(forward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_duplicates_and_distinct_source_output_payloads() {
        let mut input = [3, 1, 3, 2, 1];
        let selected =
            BandSelection::new(3, Some(&input), 2, 3, DataType::U16, usize::MAX).unwrap();
        input[0] = 1;
        assert_eq!(selected.source_bands(), 3);
        assert_eq!(selected.output_bands(), 5);
        assert!(!selected.is_identity());
        assert_eq!(selected.map_span_bytes(), 20);
        assert_eq!(selected.source_payload_bytes(), 36);
        assert_eq!(selected.output_payload_bytes(), 60);
        assert_eq!(
            (0..5)
                .map(|position| selected.source_index(position).unwrap())
                .collect::<Vec<_>>(),
            [2, 0, 2, 1, 0]
        );
        assert_eq!(selected.source_index(5), None);

        let subset = BandSelection::new(3, Some(&[2]), 2, 3, DataType::U8, usize::MAX).unwrap();
        assert_eq!(subset.output_bands(), 1);
        assert_eq!(subset.source_index(0), Some(1));
    }

    #[test]
    fn implicit_and_explicit_identity_need_no_device_map() {
        let implicit = BandSelection::new(3, None, 2, 2, DataType::U8, usize::MAX).unwrap();
        let explicit =
            BandSelection::new(3, Some(&[1, 2, 3]), 2, 2, DataType::U8, usize::MAX).unwrap();
        assert!(implicit.is_identity());
        assert!(explicit.is_identity());
        assert_eq!(implicit.map_span_bytes(), 0);
        assert_eq!(explicit.map_span_bytes(), 12);
        assert_eq!(explicit.source_index(2), Some(2));
    }

    #[test]
    fn permutation_and_prefix_subset_keep_source_order_and_distinct_band_counts() {
        let permutation =
            BandSelection::new(3, Some(&[3, 2, 1]), 2, 1, DataType::U16, usize::MAX).unwrap();
        assert_eq!(
            (permutation.source_bands(), permutation.output_bands()),
            (3, 3)
        );
        assert!(!permutation.is_identity());
        assert_eq!(permutation.source_payload_bytes(), 12);
        assert_eq!(permutation.output_payload_bytes(), 12);
        assert_eq!(
            (0..3)
                .map(|position| permutation.source_index(position))
                .collect::<Vec<_>>(),
            [Some(2), Some(1), Some(0)]
        );

        let prefix = BandSelection::new(3, Some(&[1, 2]), 2, 1, DataType::U16, usize::MAX).unwrap();
        assert_eq!((prefix.source_bands(), prefix.output_bands()), (3, 2));
        assert!(!prefix.is_identity());
        assert_eq!(prefix.source_payload_bytes(), 12);
        assert_eq!(prefix.output_payload_bytes(), 8);
        assert_eq!(
            (0..2)
                .map(|position| prefix.source_index(position))
                .collect::<Vec<_>>(),
            [Some(0), Some(1)]
        );
    }

    #[test]
    fn invalid_maps_are_argument_errors() {
        for indexes in [&[][..], &[0][..], &[4][..]] {
            assert!(matches!(
                BandSelection::new(3, Some(indexes), 2, 2, DataType::U8, usize::MAX),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            BandSelection::new(0, None, 2, 2, DataType::U8, usize::MAX),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn span_and_payload_overflow_are_resource_limits() {
        assert!(matches!(
            checked_map_span(usize::MAX),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            BandSelection::new(3, None, usize::MAX, 2, DataType::U16, usize::MAX),
            Err(Error::ResourceLimit(_))
        ));
        assert!(matches!(
            BandSelection::new(
                3,
                Some(&[1, 2, 3, 1]),
                usize::MAX / 3,
                1,
                DataType::U8,
                usize::MAX
            ),
            Err(Error::ResourceLimit(_))
        ));
    }

    #[test]
    fn pitched_bip_batch_accepts_exact_forward_extent_and_rejects_one_short() {
        let selected =
            BandSelection::new(3, Some(&[3, 1, 3, 2, 1]), 2, 3, DataType::U16, usize::MAX).unwrap();
        let check = |extent| {
            selected.validate_output(0x1000, extent, 2, 3, DataType::U16, 24, 10, 2, 2, 72)
        };
        assert_eq!(check(140).unwrap(), 140);
        assert!(matches!(check(139), Err(Error::Buffer(_))));
        assert_eq!(
            selected
                .validate_output(0x1000, 136, 2, 3, DataType::U16, 24, 10, 2, 2, 68)
                .unwrap(),
            136
        );
        assert!(matches!(
            selected.validate_output(0x1000, 135, 2, 3, DataType::U16, 24, 10, 2, 2, 68),
            Err(Error::Buffer(_))
        ));
        assert!(matches!(
            selected.validate_output(0x1000, 140, 2, 3, DataType::U16, 24, 10, 2, 2, 67),
            Err(Error::Buffer(_))
        ));
    }

    #[test]
    fn batch_offsets_require_sample_alignment() {
        let selected = BandSelection::new(1, None, 1, 1, DataType::U16, usize::MAX).unwrap();
        let check = |extent, count, stride| {
            selected.validate_output(0x1000, extent, 1, 1, DataType::U16, 2, 2, 2, count, stride)
        };
        assert!(matches!(check(5, 2, 3), Err(Error::Buffer(_))));
        assert_eq!(check(4, 2, 2).unwrap(), 4);
        assert!(matches!(check(3, 2, 2), Err(Error::Buffer(_))));
        assert_eq!(check(6, 2, 4).unwrap(), 6);
        assert_eq!(check(2, 1, 0).unwrap(), 2);
    }

    #[test]
    fn interleaved_batch_views_have_disjoint_addressed_samples() {
        let selected = BandSelection::new(1, None, 2, 3, DataType::U16, usize::MAX).unwrap();
        let mut bytes = std::collections::BTreeSet::new();
        for request in 0..2 {
            for row in 0..3 {
                for pixel in 0..2 {
                    let offset = request * 2 + row * 8 + pixel * 4;
                    assert!(bytes.insert(offset));
                    assert!(bytes.insert(offset + 1));
                }
            }
        }
        let extent = bytes.last().unwrap() + 1;
        assert_eq!(
            selected
                .validate_output(0x1000, extent, 2, 3, DataType::U16, 8, 4, 2, 2, 2)
                .unwrap(),
            extent
        );
    }

    #[test]
    fn forward_overflow_and_invalid_request_count_are_classified() {
        let selected = BandSelection::new(1, None, 1, 1, DataType::U8, usize::MAX).unwrap();
        assert!(matches!(
            selected.validate_output(0x1000, 1, 1, 1, DataType::U8, 1, 1, 1, 0, 1),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            selected.validate_output(
                0x1000,
                usize::MAX,
                1,
                1,
                DataType::U8,
                1,
                1,
                1,
                3,
                usize::MAX
            ),
            Err(Error::Buffer(_))
        ));
    }
}
