// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn input_value_valid(dtype: DataType, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    match dtype {
        DataType::U8 => value.fract() == 0.0 && (0.0..=f64::from(u8::MAX)).contains(&value),
        DataType::U16 => value.fract() == 0.0 && (0.0..=f64::from(u16::MAX)).contains(&value),
        DataType::F32 => {
            let narrowed = value as f32;
            narrowed.is_finite()
                && f64::from(narrowed) == value
                && (value != 0.0 || narrowed.is_sign_negative() == value.is_sign_negative())
        }
    }
}

fn convert_output(value: f64, output: OutputPrecision, dtype: DataType) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    match output {
        OutputPrecision::F64 => Some(value),
        OutputPrecision::Native => match dtype {
            DataType::U8 => Some(value.clamp(0.0, f64::from(u8::MAX)).round_ties_even()),
            DataType::U16 => Some(value.clamp(0.0, f64::from(u16::MAX)).round_ties_even()),
            DataType::F32 => {
                let narrowed = value as f32;
                narrowed.is_finite().then_some(f64::from(narrowed))
            }
        },
    }
}

/// Returns `Some(true)` for better, `Some(false)` for worse, and `None` for a
/// numeric tie. Numeric equality deliberately makes -0 and +0 tie.
fn scalar_better(candidate: f64, current: f64, direction: KeyDirection) -> Option<bool> {
    if candidate == current {
        return None;
    }
    Some(match direction {
        KeyDirection::Minimize => candidate < current,
        KeyDirection::Maximize => candidate > current,
    })
}

fn scalar_better_u32(candidate: u32, current: u32, direction: KeyDirection) -> Option<bool> {
    if candidate == current {
        return None;
    }
    Some(match direction {
        KeyDirection::Minimize => candidate < current,
        KeyDirection::Maximize => candidate > current,
    })
}

fn provenance_better(candidate: Provenance, current: Provenance, ties: TiePolicy) -> bool {
    if candidate.timestamp != current.timestamp {
        match ties.time {
            TimePreference::Earlier => return candidate.timestamp < current.timestamp,
            TimePreference::Later => return candidate.timestamp > current.timestamp,
            TimePreference::Ignore => {}
        }
    }
    if candidate.scene_ordinal != current.scene_ordinal {
        return match ties.ordinal {
            OrdinalPreference::Lower => candidate.scene_ordinal < current.scene_ordinal,
            OrdinalPreference::Higher => candidate.scene_ordinal > current.scene_ordinal,
        };
    }
    candidate.scene_id < current.scene_id
}

fn dtype_bits(dtype: DataType) -> usize {
    match dtype {
        DataType::U8 => 8,
        DataType::U16 => 16,
        DataType::F32 => 32,
    }
}

fn relevant_mask(total_bits: usize, prefix_bits: usize) -> u32 {
    if prefix_bits == 0 {
        return 0;
    }
    let relevant = if total_bits == 32 {
        u32::MAX
    } else {
        (1_u32 << total_bits) - 1
    };
    relevant & (u32::MAX << (total_bits - prefix_bits))
}

fn ordered_key(dtype: DataType, value: f64) -> u32 {
    match dtype {
        DataType::U8 => value as u32,
        DataType::U16 => value as u32,
        DataType::F32 => {
            let value = if value == 0.0 { 0.0_f32 } else { value as f32 };
            let bits = value.to_bits();
            if bits & 0x8000_0000 != 0 {
                !bits
            } else {
                bits ^ 0x8000_0000
            }
        }
    }
}

fn decode_ordered_key(dtype: DataType, key: u32, zero_witness: Option<u8>) -> f64 {
    match dtype {
        DataType::U8 => f64::from(key as u8),
        DataType::U16 => f64::from(key as u16),
        DataType::F32 => {
            let mut bits = if key & 0x8000_0000 != 0 {
                key ^ 0x8000_0000
            } else {
                !key
            };
            if bits == 0 && zero_witness == Some(2) {
                bits = 0x8000_0000;
            }
            f64::from(f32::from_bits(bits))
        }
    }
}

fn bit_is_set(bits: &[u8], index: usize) -> bool {
    bits[index / 8] & (1 << (index % 8)) != 0
}

fn set_bit(bits: &mut [u8], index: usize, value: bool) {
    let mask = 1 << (index % 8);
    if value {
        bits[index / 8] |= mask;
    } else {
        bits[index / 8] &= !mask;
    }
}

fn require_output_extent(actual: usize, required: usize, name: &str) -> Result<()> {
    if actual < required {
        return Err(Error::Buffer(format!(
            "{name} needs {required} elements but extent is {actual}"
        )));
    }
    Ok(())
}

fn validate_output_product<T>(
    values: Option<&[T]>,
    supported: bool,
    required: usize,
    name: &str,
) -> Result<()> {
    if let Some(values) = values {
        if !supported {
            return Err(Error::InvalidArgument(format!(
                "reducer does not produce {name}"
            )));
        }
        require_output_extent(values.len(), required, name)?;
    }
    Ok(())
}

fn candidate_fingerprint(candidate: &ReducerCandidate<'_>, pixel_count: usize) -> u64 {
    let mut hash = Fnv1a::new();
    hash.bytes(&candidate.provenance.scene_id.to_le_bytes());
    hash.bytes(&candidate.provenance.timestamp.to_le_bytes());
    hash.bytes(&candidate.provenance.scene_ordinal.to_le_bytes());
    match candidate.values {
        ReducerCandidateValues::F64(values) => {
            hash.byte(0);
            hash.usize(values.len());
            for value in values {
                hash.bytes(&value.to_bits().to_le_bytes());
            }
        }
        ReducerCandidateValues::Raster(values) => {
            hash.byte(1);
            hash.usize(values.width);
            hash.usize(values.height);
            hash.usize(values.bands);
            hash.usize(values.row_stride);
            hash.usize(values.pixel_stride);
            hash.usize(values.band_stride);
            hash.bytes(&(values.dtype as u32).to_le_bytes());
            for row in 0..values.height {
                for column in 0..values.width {
                    for band in 0..values.bands {
                        // The validated raster extent covers every indexed
                        // element. Hash native bits, not padding bytes.
                        let bits = unsafe { values.get_native_bits(row, column, band) };
                        hash.bytes(&bits.to_le_bytes());
                    }
                }
            }
        }
    }
    hash.byte(u8::from(candidate.validity.is_some()));
    for pixel in 0..pixel_count {
        hash.byte(u8::from(
            candidate
                .validity
                .is_none_or(|bits| bit_is_set(bits, pixel)),
        ));
    }
    hash.optional_f64(candidate.key);
    if let Some(values) = candidate.qa_class {
        hash.byte(1);
        hash.usize(values.len());
        for value in values {
            hash.bytes(&value.to_le_bytes());
        }
    } else {
        hash.byte(0);
    }
    hash.optional_f64(candidate.score);
    hash.optional_f64(candidate.metric);
    hash.finish()
}

struct Fnv1a(u64);

impl Fnv1a {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn byte(&mut self, byte: u8) {
        self.0 ^= u64::from(byte);
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.byte(*byte);
        }
    }

    fn usize(&mut self, value: usize) {
        self.bytes(&(value as u64).to_le_bytes());
    }

    fn optional_f64(&mut self, values: Option<&[f64]>) {
        if let Some(values) = values {
            self.byte(1);
            self.usize(values.len());
            for value in values {
                self.bytes(&value.to_bits().to_le_bytes());
            }
        } else {
            self.byte(0);
        }
    }

    const fn finish(self) -> u64 {
        self.0
    }
}
