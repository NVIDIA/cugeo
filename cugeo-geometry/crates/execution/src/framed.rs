// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pilot file adapter (not Arrow or a public interchange standard).
//! Header: eight bytes `SXWKB\x01P\0` or `SXWKB\x01Z\0`, then little-endian
//! int32 SRID. Zone rows start with ID-present byte (0/1), then int64 ID if 1.
//! Every row has uint64 WKB length (u64::MAX means NULL), followed by those bytes.
//! EOF at a row boundary ends the stream. Assurance is never serialized.
use crate::{error::reserve, Error, PointBuilder, Points, Result, ZoneBuilder, Zones};
use std::io::{ErrorKind, Read};

pub const DEFAULT_MAX_ROW_BYTES: usize = 64 * 1024 * 1024;

pub struct Rows<R> {
    reader: R,
    pub srid: i32,
    zones: bool,
    max_row_bytes: usize,
}
pub struct Row {
    pub wkb: Option<Vec<u8>>,
    pub id: Option<i64>,
}
impl<R: Read> Rows<R> {
    /// # Errors
    /// Returns I/O errors for truncated/unreadable frames, input errors for
    /// invalid framing or WKB, and resource errors for row-size/allocation limits.
    pub fn new(mut reader: R, zones: bool, max_row_bytes: usize) -> Result<Self> {
        let mut header = [0u8; 12];
        reader.read_exact(&mut header).map_err(Error::io)?;
        let expected = if zones {
            b"SXWKB\x01Z\0"
        } else {
            b"SXWKB\x01P\0"
        };
        if &header[..8] != expected {
            return Err(Error::input("Incorrect framed WKB version/role"));
        }
        let srid = i32::from_le_bytes(header[8..].try_into().expect("fixed header width"));
        Ok(Self {
            reader,
            srid,
            zones,
            max_row_bytes,
        })
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        self.reader.read_exact(&mut out).map_err(Error::io)?;
        Ok(out)
    }
    /// # Errors
    /// Returns I/O errors for truncated/unreadable frames, input errors for
    /// invalid framing or WKB, and resource errors for row-size/allocation limits.
    pub fn next_row(&mut self) -> Result<Option<Row>> {
        let mut first = [0];
        match self.reader.read_exact(&mut first) {
            Ok(()) => (),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(Error::io(e)),
        }
        let (id, length) = if self.zones {
            let id = match first[0] {
                0 => None,
                1 => Some(i64::from_le_bytes(self.bytes()?)),
                _ => return Err(Error::input("Invalid framed nullable ID tag")),
            };
            (id, u64::from_le_bytes(self.bytes()?))
        } else {
            let mut length = [0; 8];
            length[0] = first[0];
            length[1..].copy_from_slice(&self.bytes::<7>()?);
            (None, u64::from_le_bytes(length))
        };
        let wkb = if length == u64::MAX {
            None
        } else {
            let n = usize::try_from(length)
                .map_err(|_| Error::capacity("Framed WKB length overflow"))?;
            if n > self.max_row_bytes {
                return Err(Error::capacity("Framed WKB exceeds per-row byte limit"));
            }
            let mut bytes = Vec::new();
            reserve(&mut bytes, n)?;
            bytes.resize(n, 0);
            self.reader.read_exact(&mut bytes).map_err(Error::io)?;
            Some(bytes)
        };
        Ok(Some(Row { wkb, id }))
    }
}
/// # Errors
/// Returns I/O errors for truncated/unreadable frames, input errors for
/// invalid framing or WKB, and resource errors for row-size/allocation limits.
pub fn read_points(reader: impl Read, max_row_bytes: usize) -> Result<Points> {
    let mut rows = Rows::new(reader, false, max_row_bytes)?;
    let mut builder = PointBuilder::new(rows.srid);
    while let Some(row) = rows.next_row()? {
        builder.push(row.wkb.as_deref())?;
    }
    builder.finish()
}
/// # Errors
/// Returns I/O errors for truncated/unreadable frames, input errors for
/// invalid framing or WKB, and resource errors for row-size/allocation limits.
pub fn read_zones(reader: impl Read, max_row_bytes: usize) -> Result<Zones> {
    let mut rows = Rows::new(reader, true, max_row_bytes)?;
    let mut builder = ZoneBuilder::new(rows.srid);
    while let Some(row) = rows.next_row()? {
        builder.push(row.wkb.as_deref(), row.id)?;
    }
    builder.finish()
}
