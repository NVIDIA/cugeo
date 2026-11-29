// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Representation-only decoding. No finite, envelope or topology computation.
use crate::{
    error::{push, reserve},
    Error, ErrorKind, Result,
};

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    offset: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct Header {
    pub family: u32,
    pub dimensions: u8,
    pub little: bool,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or_else(|| Error::input("WKB offset overflow"))?;
        let span = self
            .data
            .get(self.offset..end)
            .ok_or_else(|| Error::input("Truncated WKB"))?;
        let mut out = [0; N];
        out.copy_from_slice(span);
        self.offset = end;
        Ok(out)
    }
    fn u32(&mut self, little: bool) -> Result<u32> {
        let b = self.bytes()?;
        Ok(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }
    pub fn header(&mut self, srid: i32) -> Result<Header> {
        let little = match self.bytes::<1>()?[0] {
            0 => false,
            1 => true,
            _ => return Err(Error::input("Invalid WKB byte order")),
        };
        let raw = self.u32(little)?;
        if raw & 0x10000000 != 0 {
            return Err(Error::input("Unsupported EWKB flag"));
        }
        let (family, dimensions) = if raw & 0xf0000000 != 0 {
            (
                raw & 0x0fffffff,
                u8::from(raw & 0x80000000 != 0) + 2 * u8::from(raw & 0x40000000 != 0),
            )
        } else {
            (
                raw % 1000,
                (raw / 1000)
                    .try_into()
                    .map_err(|_| Error::input("Invalid WKB dimensions"))?,
            )
        };
        if !(1..=7).contains(&family) || dimensions > 3 {
            return Err(Error::input("Invalid WKB family/dimensions"));
        }
        if raw & 0x20000000 != 0 && self.u32(little)? as i32 != srid {
            return Err(Error::input("Embedded and batch SRIDs disagree"));
        }
        Ok(Header {
            family,
            dimensions,
            little,
        })
    }
    pub fn count(&mut self, little: bool, minimum: usize) -> Result<usize> {
        let n = self.u32(little)? as usize;
        if n > (self.data.len() - self.offset) / minimum {
            return Err(Error::input("Declared WKB count exceeds remaining bytes"));
        }
        Ok(n)
    }
    pub fn coordinate(&mut self, h: Header) -> Result<[f64; 4]> {
        let mut c = [0.; 4];
        for (i, value) in c.iter_mut().enumerate() {
            if i < 2 || (i == 2 && h.dimensions & 1 != 0) || (i == 3 && h.dimensions & 2 != 0) {
                let b = self.bytes()?;
                *value = f64::from_bits(if h.little {
                    u64::from_le_bytes(b)
                } else {
                    u64::from_be_bytes(b)
                });
            }
        }
        Ok(c)
    }
    pub fn polygon(
        &mut self,
        h: Header,
        coordinates: &mut Vec<f64>,
        rings: &mut Vec<u64>,
    ) -> Result<usize> {
        let n = self.count(h.little, 4)?;
        reserve(rings, n)?;
        let width = 2 + usize::from(h.dimensions & 1 != 0) + usize::from(h.dimensions & 2 != 0);
        for _ in 0..n {
            let count = self.count(h.little, width * 8)?;
            reserve(
                coordinates,
                count
                    .checked_mul(4)
                    .ok_or_else(|| Error::capacity("Coordinate count overflow"))?,
            )?;
            for _ in 0..count {
                coordinates.extend_from_slice(&self.coordinate(h)?);
            }
            push(rings, (coordinates.len() / 4) as u64)?;
        }
        Ok(n)
    }
    pub fn finish(self) -> Result<()> {
        if self.offset != self.data.len() {
            Err(Error::input("Trailing WKB bytes"))
        } else {
            Ok(())
        }
    }
}

pub(crate) fn expected(actual: u32, allowed: &[u32]) -> Result<()> {
    if allowed.contains(&actual) {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::Unsupported,
            "Native grouped-query ingestion supports Point and Polygon/MultiPolygon only",
        ))
    }
}
