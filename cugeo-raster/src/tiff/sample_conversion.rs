// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl NativeSampleType {
    pub(crate) unsafe fn convert_sample(
        self,
        source: *const u8,
        destination_type: Self,
        destination: *mut u8,
    ) {
        if self == destination_type {
            std::ptr::copy_nonoverlapping(source, destination, self.size());
        } else {
            destination_type.store_converted(destination, self.load(source));
        }
    }

    pub(crate) unsafe fn convert_write_sample(
        self,
        source: *const u8,
        destination_type: Self,
        destination: *mut u8,
    ) {
        if self == destination_type {
            std::ptr::copy_nonoverlapping(source, destination, self.size());
            return;
        }
        let value = self.load(source);
        let integer = || {
            // The pinned Rasterio/NumPy cast truncates through signed 32 bits
            // before narrowing, using INT32_MIN for invalid conversions.
            let truncated = value.trunc();
            if (i32::MIN as f64..=i32::MAX as f64).contains(&truncated) {
                truncated as i32
            } else {
                i32::MIN
            }
        };
        match destination_type {
            Self::U8 => destination.write(integer() as u8),
            Self::U16 => destination.cast::<u16>().write_unaligned(integer() as u16),
            Self::I16 => destination.cast::<i16>().write_unaligned(integer() as i16),
            Self::I32 => destination.cast::<i32>().write_unaligned(integer()),
            Self::F32 => destination.cast::<f32>().write_unaligned(value as f32),
            Self::F64 => destination.cast::<f64>().write_unaligned(value),
        }
    }

    pub(crate) unsafe fn store_converted(self, destination: *mut u8, value: f64) {
        let integer = |minimum: f64, maximum: f64| {
            if value.is_nan() {
                0.0
            } else {
                value.clamp(minimum, maximum).round()
            }
        };
        match self {
            Self::U8 => destination.write(integer(0.0, u8::MAX as f64) as u8),
            Self::U16 => destination
                .cast::<u16>()
                .write_unaligned(integer(0.0, u16::MAX as f64) as u16),
            Self::I16 => destination
                .cast::<i16>()
                .write_unaligned(integer(i16::MIN as f64, i16::MAX as f64) as i16),
            Self::I32 => destination
                .cast::<i32>()
                .write_unaligned(integer(i32::MIN as f64, i32::MAX as f64) as i32),
            Self::F32 => {
                let converted = if value.abs() > f32::MAX as f64 {
                    f32::INFINITY.copysign(value as f32)
                } else {
                    value as f32
                };
                destination.cast::<f32>().write_unaligned(converted);
            }
            Self::F64 => destination.cast::<f64>().write_unaligned(value),
        }
    }
}
