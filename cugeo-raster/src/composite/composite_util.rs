// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn duration_ns(value: Duration) -> u64 {
    u64::try_from(value.as_nanos()).unwrap_or(u64::MAX)
}

fn require_len(actual: usize, expected: usize, name: &str) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::Buffer(format!(
            "{name} length is {actual}, expected exactly {expected}"
        )))
    }
}

fn validate_optional_output<T>(
    output: Option<&[T]>,
    requested: bool,
    pixels: usize,
    name: &str,
) -> Result<()> {
    match (requested, output) {
        (true, Some(values)) => require_extent(values.len(), pixels, name),
        (true, None) => Err(Error::Buffer(format!(
            "composite plan requires a {name} output buffer"
        ))),
        (false, Some(_)) => Err(Error::InvalidArgument(format!(
            "composite plan did not request a {name} output"
        ))),
        (false, None) => Ok(()),
    }
}

fn require_extent(actual: usize, required: usize, name: &str) -> Result<()> {
    if actual >= required {
        Ok(())
    } else {
        Err(Error::Buffer(format!(
            "{name} extent is {actual}, requires at least {required}"
        )))
    }
}

fn get_bit(bits: &[u8], index: usize) -> bool {
    bits[index / 8] & (1 << (index % 8)) != 0
}

fn set_bit(bits: &mut [u8], index: usize) {
    bits[index / 8] |= 1 << (index % 8);
}

fn pixels_as_u64(pixels: usize) -> Result<u64> {
    u64::try_from(pixels).map_err(|_| {
        Error::ResourceLimit("composite pixel count does not fit receipt counters".into())
    })
}

fn checked_add(left: u64, right: u64, name: &str) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| Error::ResourceLimit(format!("{name} overflows uint64")))
}

fn record_status_rejection(
    counts: &mut RejectionCounts,
    status: CandidateStatus,
    policy: UpstreamFailurePolicy,
) -> Result<()> {
    if policy == UpstreamFailurePolicy::CollapseIntoInvalid {
        counts.collapsed_upstream_failure = checked_add(
            counts.collapsed_upstream_failure,
            1,
            "collapsed upstream failure count",
        )?;
        return Ok(());
    }
    let (counter, name) = match status {
        CandidateStatus::Valid => return Ok(()),
        CandidateStatus::Masked => (&mut counts.masked_status, "masked-status rejection count"),
        CandidateStatus::OutsideSource => {
            (&mut counts.outside_source, "outside-source rejection count")
        }
        CandidateStatus::SourceNodata => {
            (&mut counts.source_nodata, "source-nodata rejection count")
        }
        CandidateStatus::CoordinateFailure => (
            &mut counts.coordinate_failure,
            "coordinate-failure rejection count",
        ),
        CandidateStatus::TerrainFailure => (
            &mut counts.terrain_failure,
            "terrain-failure rejection count",
        ),
        CandidateStatus::SensorFailure => {
            (&mut counts.sensor_failure, "sensor-failure rejection count")
        }
        CandidateStatus::SourceFailure => {
            (&mut counts.source_failure, "source-failure rejection count")
        }
    };
    *counter = checked_add(*counter, 1, name)?;
    Ok(())
}

fn add_rejections(left: RejectionCounts, right: RejectionCounts) -> Result<RejectionCounts> {
    Ok(RejectionCounts {
        validity_mask: checked_add(
            left.validity_mask,
            right.validity_mask,
            "validity-mask count",
        )?,
        masked_status: checked_add(
            left.masked_status,
            right.masked_status,
            "masked-status count",
        )?,
        outside_source: checked_add(
            left.outside_source,
            right.outside_source,
            "outside-source count",
        )?,
        source_nodata: checked_add(
            left.source_nodata,
            right.source_nodata,
            "source-nodata count",
        )?,
        coordinate_failure: checked_add(
            left.coordinate_failure,
            right.coordinate_failure,
            "coordinate-failure count",
        )?,
        terrain_failure: checked_add(
            left.terrain_failure,
            right.terrain_failure,
            "terrain-failure count",
        )?,
        sensor_failure: checked_add(
            left.sensor_failure,
            right.sensor_failure,
            "sensor-failure count",
        )?,
        source_failure: checked_add(
            left.source_failure,
            right.source_failure,
            "source-failure count",
        )?,
        collapsed_upstream_failure: checked_add(
            left.collapsed_upstream_failure,
            right.collapsed_upstream_failure,
            "collapsed-upstream-failure count",
        )?,
    })
}

fn candidate_fingerprint(candidate: &CompositeCandidate<'_>, pixels: usize) -> u64 {
    let mut hash = Fingerprint::new();
    hash.u64(candidate.provenance.scene_id);
    hash.u64(candidate.provenance.timestamp as u64);
    hash.u64(candidate.provenance.scene_ordinal);
    match candidate.values {
        CompositeCandidateValues::F64(values) => {
            hash.byte(0);
            hash.f64_slice(values);
        }
        CompositeCandidateValues::Raster(values) => {
            hash.byte(1);
            hash.u64(values.width as u64);
            hash.u64(values.height as u64);
            hash.u64(values.bands as u64);
            hash.u64(values.row_stride as u64);
            hash.u64(values.pixel_stride as u64);
            hash.u64(values.band_stride as u64);
            hash.u64(u64::from(values.dtype as u32));
            for row in 0..values.height {
                for column in 0..values.width {
                    for band in 0..values.bands {
                        // Raster construction validated this logical element.
                        hash.u64(u64::from(unsafe {
                            values.get_native_bits(row, column, band)
                        }));
                    }
                }
            }
        }
    }
    hash.bool(candidate.validity.is_some());
    for pixel in 0..pixels {
        hash.bool(candidate.validity.is_none_or(|bits| get_bit(bits, pixel)));
    }
    hash.bool(candidate.status.is_some());
    for pixel in 0..pixels {
        hash.byte(
            candidate
                .status
                .map_or(CandidateStatus::Valid, |status| status[pixel]) as u8,
        );
    }
    hash.optional_f64_slice(candidate.key);
    hash.bool(candidate.qa_class.is_some());
    if let Some(values) = candidate.qa_class {
        hash.u64(values.len() as u64);
        for value in values {
            hash.u64(u64::from(*value));
        }
    }
    hash.optional_f64_slice(candidate.score);
    hash.optional_f64_slice(candidate.metric);
    hash.finish()
}

struct Fingerprint(u64);

impl Fingerprint {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn byte(&mut self, value: u8) {
        self.0 ^= u64::from(value);
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn bool(&mut self, value: bool) {
        self.byte(u8::from(value));
    }

    fn u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.byte(byte);
        }
    }

    fn f64_slice(&mut self, values: &[f64]) {
        self.u64(values.len() as u64);
        for value in values {
            self.u64(value.to_bits());
        }
    }

    fn optional_f64_slice(&mut self, values: Option<&[f64]>) {
        self.bool(values.is_some());
        if let Some(values) = values {
            self.f64_slice(values);
        }
    }

    const fn finish(self) -> u64 {
        self.0
    }
}
