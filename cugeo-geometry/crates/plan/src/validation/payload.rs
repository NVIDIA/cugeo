// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::dto::{NormalizedPlan, SchemaSnapshot, SemanticEnvironment};
use serde::Serialize;
use serde_json::ser::{CharEscape, CompactFormatter, Formatter};
use std::io::{self, Write};

struct PayloadCounter {
    used: usize,
    limit: usize,
    in_string: bool,
    exceeded: bool,
}
impl PayloadCounter {
    fn add(&mut self, bytes: usize) -> io::Result<()> {
        self.used = self.used.saturating_add(bytes);
        if self.used > self.limit {
            self.exceeded = true;
            return Err(io::Error::other("payload limit"));
        }
        Ok(())
    }
}
impl Write for PayloadCounter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.add(bytes.len())?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
macro_rules! scalar {
    ($($method:ident: $ty:ty),* $(,)?) => { $(
        fn $method<W: ?Sized + Write>(&mut self, _: &mut W, value: $ty) -> io::Result<()> {
            if self.in_string {
                CompactFormatter.$method(self, value)
            } else {
                self.add(8)
            }
        }
    )* };
}
impl Formatter for &mut PayloadCounter {
    scalar! {
        write_bool: bool, write_i8: i8, write_i16: i16, write_i32: i32,
        write_i64: i64, write_i128: i128, write_u8: u8, write_u16: u16,
        write_u32: u32, write_u64: u64, write_u128: u128,
        write_f32: f32, write_f64: f64,
    }
    fn write_null<W: ?Sized + Write>(&mut self, _: &mut W) -> io::Result<()> {
        self.add(8)
    }
    fn write_number_str<W: ?Sized + Write>(&mut self, _: &mut W, value: &str) -> io::Result<()> {
        self.add(if self.in_string { value.len() } else { 8 })
    }
    fn begin_string<W: ?Sized + Write>(&mut self, _: &mut W) -> io::Result<()> {
        self.in_string = true;
        Ok(())
    }
    fn end_string<W: ?Sized + Write>(&mut self, _: &mut W) -> io::Result<()> {
        self.in_string = false;
        Ok(())
    }
    fn write_string_fragment<W: ?Sized + Write>(
        &mut self,
        _: &mut W,
        value: &str,
    ) -> io::Result<()> {
        self.add(value.len())
    }
    fn write_char_escape<W: ?Sized + Write>(&mut self, _: &mut W, _: CharEscape) -> io::Result<()> {
        self.add(1)
    }
    fn write_byte_array<W: ?Sized + Write>(&mut self, _: &mut W, value: &[u8]) -> io::Result<()> {
        self.add(value.len().saturating_mul(8))
    }
}
fn measure(value: &impl Serialize, limit: usize) -> Result<usize, ()> {
    let mut counter = PayloadCounter {
        used: 0,
        limit,
        in_string: false,
        exceeded: false,
    };
    let result = value.serialize(&mut serde_json::Serializer::with_formatter(
        io::sink(),
        &mut counter,
    ));
    if counter.exceeded {
        Err(())
    } else {
        result.expect("finite DTO");
        Ok(counter.used)
    }
}

// DTO structs have distinct fields and enum tags, string-keyed maps have unique
// keys, and custom serializers emit strings. Counting repeated object keys would
// differ from Value's last-key-wins measure, so this entry accepts only these DTOs.
pub(super) fn exceeds(
    input: &NormalizedPlan,
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limit: usize,
) -> bool {
    measure(&(input, schema, env), limit).is_err()
}

#[cfg(test)]
mod tests;
