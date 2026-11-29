// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming decoder for PostgreSQL `COPY ... TO STDOUT (FORMAT binary)`.
//!
//! The decoder consumes the byte stream in arbitrary chunks (a CopyData
//! message usually carries one tuple, but nothing here depends on that) and
//! emits Arrow-style column batches bounded by a row count and a wire-byte
//! count. It never holds more than one incomplete tuple plus the batch being
//! built, so the whole result is never materialized on the host.
//!
//! Every value is checked against the declared column type: a wrong field
//! count, width, non-UTF-8 text, special numeric/date/timestamp value or
//! decimal overflow is a typed [`CopyError`], never a coercion.

use std::{collections::VecDeque, fmt};

/// `PGCOPY\n\377\r\n\0`, the fixed binary COPY signature.
pub const SIGNATURE: &[u8; 11] = b"PGCOPY\n\xff\r\n\0";

/// Header flag bits 16-31: critical format changes, of which the only one
/// defined is bit 16 (an OID column precedes every tuple). A reader refuses
/// any of them; bits 0-15 are backwards-compatible and ignored.
const FLAG_CRITICAL: u32 = 0xffff_0000;

/// Days from 1970-01-01 to PostgreSQL's 2000-01-01 epoch.
pub(crate) const PG_EPOCH_DAYS: i32 = 10_957;
/// Microseconds from 1970-01-01 to PostgreSQL's 2000-01-01 epoch.
pub(crate) const PG_EPOCH_MICROS: i64 = 946_684_800_000_000;

/// Physical wire type of one COPY column.
///
/// This names the binary send format, not the planner type. `Geometry`
/// carries `geometry_send` output (EWKB, see [`crate::postgis`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PgWireType {
    Bool,
    Int2,
    Int4,
    Int8,
    Float4,
    Float8,
    /// `numeric(precision, scale)`; values become exact `i128` decimals at
    /// `scale`. Precision is 1..=38.
    Numeric {
        precision: u8,
        scale: u8,
    },
    /// `text` or `varchar`, validated UTF-8.
    Text,
    Bytea,
    Date,
    Timestamp,
    Timestamptz,
    /// `geometry` (EWKB bytes, unvalidated here).
    Geometry,
}

/// Arrow-style values of one column in one batch.
///
/// Fixed-width values occupy one slot per row; a NULL row holds zero.
/// Variable-width values use Arrow `Binary`/`Utf8` layout: `rows + 1`
/// nonnegative, nondecreasing `i32` offsets into `data`, with NULL rows empty.
#[derive(Clone, Debug, PartialEq)]
pub enum PgColumnValues {
    /// One byte per row, 0 or 1.
    Bool(Vec<u8>),
    Int16(Vec<i16>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    /// Unscaled values; the value is `unscaled * 10^-scale`.
    Decimal128 {
        precision: u8,
        scale: u8,
        values: Vec<i128>,
    },
    /// Days since 1970-01-01 (Arrow `date32`).
    Date32(Vec<i32>),
    /// Microseconds since 1970-01-01, no time zone (Arrow `timestamp[us]`).
    TimestampMicros(Vec<i64>),
    /// Microseconds since 1970-01-01 UTC (Arrow `timestamp[us, UTC]`).
    TimestampMicrosUtc(Vec<i64>),
    /// UTF-8 text.
    Utf8 {
        offsets: Vec<i32>,
        data: Vec<u8>,
    },
    /// Opaque bytes (`bytea`).
    Binary {
        offsets: Vec<i32>,
        data: Vec<u8>,
    },
    /// EWKB exactly as `geometry_send` produced it.
    Ewkb {
        offsets: Vec<i32>,
        data: Vec<u8>,
    },
}

impl PgColumnValues {
    fn empty(ty: PgWireType, rows: usize) -> Self {
        let offsets = || {
            let mut offsets = Vec::with_capacity(rows + 1);
            offsets.push(0);
            offsets
        };
        match ty {
            PgWireType::Bool => Self::Bool(Vec::with_capacity(rows)),
            PgWireType::Int2 => Self::Int16(Vec::with_capacity(rows)),
            PgWireType::Int4 => Self::Int32(Vec::with_capacity(rows)),
            PgWireType::Int8 => Self::Int64(Vec::with_capacity(rows)),
            PgWireType::Float4 => Self::Float32(Vec::with_capacity(rows)),
            PgWireType::Float8 => Self::Float64(Vec::with_capacity(rows)),
            PgWireType::Numeric { precision, scale } => Self::Decimal128 {
                precision,
                scale,
                values: Vec::with_capacity(rows),
            },
            PgWireType::Date => Self::Date32(Vec::with_capacity(rows)),
            PgWireType::Timestamp => Self::TimestampMicros(Vec::with_capacity(rows)),
            PgWireType::Timestamptz => Self::TimestampMicrosUtc(Vec::with_capacity(rows)),
            PgWireType::Text => Self::Utf8 {
                offsets: offsets(),
                data: Vec::new(),
            },
            PgWireType::Bytea => Self::Binary {
                offsets: offsets(),
                data: Vec::new(),
            },
            PgWireType::Geometry => Self::Ewkb {
                offsets: offsets(),
                data: Vec::new(),
            },
        }
    }

    /// Variable-width `(offsets, data)`, if this is a variable-width column.
    pub fn var_width(&self) -> Option<(&[i32], &[u8])> {
        match self {
            Self::Utf8 { offsets, data }
            | Self::Binary { offsets, data }
            | Self::Ewkb { offsets, data } => Some((offsets, data)),
            _ => None,
        }
    }
}

/// One decoded column of a batch.
#[derive(Clone, Debug, PartialEq)]
pub struct PgColumn {
    values: PgColumnValues,
    /// Arrow LSB-first validity bitmap; `None` when no row is NULL.
    validity: Option<Vec<u8>>,
    null_count: usize,
}

impl PgColumn {
    pub fn values(&self) -> &PgColumnValues {
        &self.values
    }

    /// Arrow LSB-first validity bitmap covering every row, or `None` when the
    /// batch holds no NULL in this column.
    pub fn validity(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }

    pub fn null_count(&self) -> usize {
        self.null_count
    }

    pub fn is_null(&self, row: usize) -> bool {
        self.validity
            .as_ref()
            .is_some_and(|bits| bits[row / 8] & (1 << (row % 8)) == 0)
    }
}

/// One bounded batch of decoded tuples.
#[derive(Clone, Debug, PartialEq)]
pub struct PgBatch {
    first_row: u64,
    rows: usize,
    wire_bytes: usize,
    columns: Vec<PgColumn>,
}

impl PgBatch {
    /// Zero-based position of this batch's first tuple in the COPY stream.
    pub fn first_row(&self) -> u64 {
        self.first_row
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Tuple bytes on the wire (field counts, lengths and values).
    pub fn wire_bytes(&self) -> usize {
        self.wire_bytes
    }

    pub fn columns(&self) -> &[PgColumn] {
        &self.columns
    }

    pub fn into_columns(self) -> Vec<PgColumn> {
        self.columns
    }
}

/// Batch bounds. A batch closes when the next tuple would exceed either bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchBounds {
    max_rows: usize,
    max_bytes: usize,
}

impl BatchBounds {
    /// `max_bytes` bounds a batch's tuple wire bytes, so every variable-width
    /// column fits `i32` offsets; it must be in `1..=i32::MAX`. A single
    /// tuple larger than `max_bytes` is a [`CopyError::TupleExceedsBatchBytes`].
    ///
    /// # Errors
    /// Returns `InvalidBounds` for zero limits or a byte bound above `i32::MAX`.
    pub fn new(max_rows: usize, max_bytes: usize) -> Result<Self, CopyError> {
        if max_rows == 0 || max_bytes == 0 || max_bytes > i32::MAX as usize {
            return Err(CopyError::InvalidBounds {
                max_rows,
                max_bytes,
            });
        }
        Ok(Self {
            max_rows,
            max_bytes,
        })
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }
}

impl Default for BatchBounds {
    /// 64 Ki rows or 64 MiB of tuple bytes, whichever closes first.
    fn default() -> Self {
        Self {
            max_rows: 1 << 16,
            max_bytes: 64 << 20,
        }
    }
}

/// A binary COPY stream the decoder refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyError {
    InvalidBounds {
        max_rows: usize,
        max_bytes: usize,
    },
    BadSignature,
    /// A critical header flag (bits 16-31, including the OID flag) is set.
    UnsupportedHeaderFlags(u32),
    InvalidHeaderExtension(i32),
    FieldCount {
        row: u64,
        expected: usize,
        found: i16,
    },
    InvalidFieldLength {
        row: u64,
        column: usize,
        length: i32,
    },
    /// A fixed-width value whose length differs from its type's width.
    FieldWidth {
        row: u64,
        column: usize,
        ty: PgWireType,
        length: usize,
    },
    InvalidValue {
        row: u64,
        column: usize,
        ty: PgWireType,
        reason: &'static str,
    },
    TupleExceedsBatchBytes {
        row: u64,
        bytes: usize,
        max_bytes: usize,
    },
    /// Bytes follow the trailer.
    TrailingData,
    /// The stream ended before the trailer.
    Truncated,
    /// Input after the decoder already failed or finished.
    Closed,
}

impl fmt::Display for CopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBounds {
                max_rows,
                max_bytes,
            } => write!(
                f,
                "invalid COPY batch bounds: {max_rows} rows, {max_bytes} bytes \
                 (rows must be positive, bytes in 1..=2^31-1)"
            ),
            Self::BadSignature => f.write_str("binary COPY signature is missing or wrong"),
            Self::UnsupportedHeaderFlags(flags) => {
                write!(f, "unsupported binary COPY header flags {flags:#010x}")
            }
            Self::InvalidHeaderExtension(length) => {
                write!(f, "invalid binary COPY header extension length {length}")
            }
            Self::FieldCount {
                row,
                expected,
                found,
            } => write!(
                f,
                "COPY tuple {row} has {found} fields; the source declares {expected}"
            ),
            Self::InvalidFieldLength {
                row,
                column,
                length,
            } => write!(
                f,
                "COPY tuple {row} column {column} has invalid length {length}"
            ),
            Self::FieldWidth {
                row,
                column,
                ty,
                length,
            } => write!(
                f,
                "COPY tuple {row} column {column}: {length}-byte value for {ty:?}"
            ),
            Self::InvalidValue {
                row,
                column,
                ty,
                reason,
            } => write!(f, "COPY tuple {row} column {column} ({ty:?}): {reason}"),
            Self::TupleExceedsBatchBytes {
                row,
                bytes,
                max_bytes,
            } => write!(
                f,
                "COPY tuple {row} is {bytes} bytes, above the {max_bytes}-byte batch bound"
            ),
            Self::TrailingData => f.write_str("data follows the binary COPY trailer"),
            Self::Truncated => f.write_str("binary COPY stream ended before its trailer"),
            Self::Closed => f.write_str("binary COPY decoder is closed"),
        }
    }
}

impl std::error::Error for CopyError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Header,
    Tuples,
    Done,
    Failed,
}

/// Incremental binary COPY decoder.
///
/// Feed bytes with [`push`](Self::push), take closed batches with
/// [`pop_batch`](Self::pop_batch), and call [`finish`](Self::finish) at the
/// end of the stream to validate the trailer and take the last partial batch.
/// After any error the decoder is closed.
pub struct CopyBinaryDecoder {
    types: Vec<PgWireType>,
    bounds: BatchBounds,
    state: State,
    pending: Vec<u8>,
    /// Bytes of `pending` needed before the next parse can make progress.
    need: usize,
    builder: BatchBuilder,
    ready: VecDeque<PgBatch>,
    next_row: u64,
}

impl CopyBinaryDecoder {
    pub fn new(types: Vec<PgWireType>, bounds: BatchBounds) -> Self {
        let builder = BatchBuilder::new(&types, 0, bounds);
        Self {
            types,
            bounds,
            state: State::Header,
            pending: Vec::new(),
            need: 0,
            builder,
            ready: VecDeque::new(),
            next_row: 0,
        }
    }

    pub fn column_types(&self) -> &[PgWireType] {
        &self.types
    }

    /// Consume one chunk of the COPY stream.
    ///
    /// # Errors
    /// Returns `Closed` after failure, `TrailingData` after the trailer, or COPY
    /// framing, field, row-size and buffer-limit errors; failure closes the decoder.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), CopyError> {
        match self.state {
            State::Failed => return Err(CopyError::Closed),
            State::Done if !chunk.is_empty() => return self.fail(CopyError::TrailingData),
            _ => {}
        }
        self.pending.extend_from_slice(chunk);
        if self.pending.len() < self.need {
            return Ok(());
        }
        let result = self.drain();
        if let Err(error) = result {
            return self.fail(error);
        }
        Ok(())
    }

    /// The oldest closed batch, if any.
    pub fn pop_batch(&mut self) -> Option<PgBatch> {
        self.ready.pop_front()
    }

    /// End of stream: the trailer must have been read. Returns the last,
    /// possibly partial, batch after every closed batch has been popped.
    ///
    /// # Errors
    /// Returns `Closed` after failure or `Truncated` before a complete COPY trailer.
    pub fn finish(&mut self) -> Result<Option<PgBatch>, CopyError> {
        match self.state {
            State::Done => {}
            State::Failed => return Err(CopyError::Closed),
            State::Header | State::Tuples => return self.fail(CopyError::Truncated),
        }
        if let Some(batch) = self.ready.pop_front() {
            return Ok(Some(batch));
        }
        if self.builder.rows == 0 {
            return Ok(None);
        }
        let next = BatchBuilder::new(&self.types, self.next_row, self.bounds);
        Ok(Some(std::mem::replace(&mut self.builder, next).finish()))
    }

    /// Whether the trailer has been read.
    pub fn is_done(&self) -> bool {
        self.state == State::Done
    }

    fn fail<T>(&mut self, error: CopyError) -> Result<T, CopyError> {
        self.state = State::Failed;
        self.pending = Vec::new();
        self.ready.clear();
        Err(error)
    }

    fn drain(&mut self) -> Result<(), CopyError> {
        let mut position = 0;
        loop {
            let rest = &self.pending[position..];
            let step = match self.state {
                State::Header => parse_header(rest)?,
                State::Tuples => self.parse_tuple(position)?,
                State::Done => {
                    if !rest.is_empty() {
                        return Err(CopyError::TrailingData);
                    }
                    Step::Consumed(0)
                }
                State::Failed => return Err(CopyError::Closed),
            };
            match step {
                Step::Consumed(0) => break,
                Step::Consumed(bytes) => {
                    position += bytes;
                    if self.state == State::Header {
                        self.state = State::Tuples;
                    }
                }
                Step::Trailer => {
                    position += 2;
                    self.state = State::Done;
                }
                Step::Need(bytes) => {
                    self.need = bytes;
                    break;
                }
            }
        }
        self.pending.drain(..position);
        if self.need <= position {
            self.need = 0;
        } else {
            self.need -= position;
        }
        if self.state == State::Done && !self.pending.is_empty() {
            return Err(CopyError::TrailingData);
        }
        Ok(())
    }

    /// Parse one tuple at `self.pending[start..]`, committing it only once
    /// every field is present.
    fn parse_tuple(&mut self, start: usize) -> Result<Step, CopyError> {
        let data = &self.pending[start..];
        let Some(count) = read_i16(data, 0) else {
            return Ok(Step::Need(start + 2));
        };
        if count == -1 {
            return Ok(Step::Trailer);
        }
        let row = self.next_row;
        if count < 0 || count as usize != self.types.len() {
            return Err(CopyError::FieldCount {
                row,
                expected: self.types.len(),
                found: count,
            });
        }
        let mut cursor = 2usize;
        for column in 0..self.types.len() {
            let Some(length) = read_i32(data, cursor) else {
                return Ok(Step::Need(start + cursor + 4));
            };
            cursor += 4;
            if length < -1 {
                return Err(CopyError::InvalidFieldLength {
                    row,
                    column,
                    length,
                });
            }
            // Length words, NULLs and empty values count toward the bound.
            cursor += length.max(0) as usize;
            if cursor > self.bounds.max_bytes {
                return Err(CopyError::TupleExceedsBatchBytes {
                    row,
                    bytes: cursor,
                    max_bytes: self.bounds.max_bytes,
                });
            }
        }
        if data.len() < cursor {
            return Ok(Step::Need(start + cursor));
        }
        let tuple_bytes = cursor;
        if self.builder.rows > 0
            && (self.builder.rows == self.bounds.max_rows
                || self.builder.wire_bytes + tuple_bytes > self.bounds.max_bytes)
        {
            let next = BatchBuilder::new(&self.types, row, self.bounds);
            let closed = std::mem::replace(&mut self.builder, next).finish();
            self.ready.push_back(closed);
        }
        let mut cursor = 2usize;
        for (column, ty) in self.types.iter().enumerate() {
            let length = read_i32(data, cursor).expect("sized above");
            cursor += 4;
            if length == -1 {
                self.builder.columns[column].push_null();
                continue;
            }
            let value = &data[cursor..cursor + length as usize];
            cursor += length as usize;
            self.builder.columns[column].push(*ty, value, row, column)?;
        }
        self.builder.rows += 1;
        self.builder.wire_bytes += tuple_bytes;
        self.next_row += 1;
        Ok(Step::Consumed(tuple_bytes))
    }
}

enum Step {
    Consumed(usize),
    Trailer,
    /// Total bytes of `pending` (from its start) needed to progress.
    Need(usize),
}

/// PostgreSQL writes an empty header extension; a larger one than this is
/// rejected rather than buffered.
const MAX_HEADER_EXTENSION: i32 = 1 << 16;

fn parse_header(data: &[u8]) -> Result<Step, CopyError> {
    let prefix = data.len().min(SIGNATURE.len());
    if data[..prefix] != SIGNATURE[..prefix] {
        return Err(CopyError::BadSignature);
    }
    let (Some(flags), Some(extension)) = (read_u32(data, 11), read_i32(data, 15)) else {
        return Ok(Step::Need(19));
    };
    if flags & FLAG_CRITICAL != 0 {
        return Err(CopyError::UnsupportedHeaderFlags(flags));
    }
    if !(0..=MAX_HEADER_EXTENSION).contains(&extension) {
        return Err(CopyError::InvalidHeaderExtension(extension));
    }
    let total = 19 + extension as usize;
    if data.len() < total {
        return Ok(Step::Need(total));
    }
    Ok(Step::Consumed(total))
}

fn read_i16(data: &[u8], at: usize) -> Option<i16> {
    Some(i16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?))
}

fn read_i32(data: &[u8], at: usize) -> Option<i32> {
    Some(i32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

struct BatchBuilder {
    first_row: u64,
    rows: usize,
    wire_bytes: usize,
    columns: Vec<ColumnBuilder>,
}

impl BatchBuilder {
    fn new(types: &[PgWireType], first_row: u64, bounds: BatchBounds) -> Self {
        // Reserve modestly; a batch may close long before max_rows.
        let reserve = bounds.max_rows.min(1024);
        Self {
            first_row,
            rows: 0,
            wire_bytes: 0,
            columns: types
                .iter()
                .map(|ty| ColumnBuilder {
                    values: PgColumnValues::empty(*ty, reserve),
                    validity: Vec::with_capacity(reserve.div_ceil(8)),
                    rows: 0,
                    nulls: 0,
                })
                .collect(),
        }
    }

    fn finish(self) -> PgBatch {
        PgBatch {
            first_row: self.first_row,
            rows: self.rows,
            wire_bytes: self.wire_bytes,
            columns: self
                .columns
                .into_iter()
                .map(|column| PgColumn {
                    null_count: column.nulls,
                    validity: (column.nulls > 0).then_some(column.validity),
                    values: column.values,
                })
                .collect(),
        }
    }
}

struct ColumnBuilder {
    values: PgColumnValues,
    validity: Vec<u8>,
    rows: usize,
    nulls: usize,
}

impl ColumnBuilder {
    fn set_valid(&mut self, valid: bool) {
        if self.rows % 8 == 0 {
            self.validity.push(0);
        }
        if valid {
            *self.validity.last_mut().expect("pushed above") |= 1 << (self.rows % 8);
        } else {
            self.nulls += 1;
        }
        self.rows += 1;
    }

    fn push_null(&mut self) {
        match &mut self.values {
            PgColumnValues::Bool(values) => values.push(0),
            PgColumnValues::Int16(values) => values.push(0),
            PgColumnValues::Int32(values) | PgColumnValues::Date32(values) => values.push(0),
            PgColumnValues::Int64(values)
            | PgColumnValues::TimestampMicros(values)
            | PgColumnValues::TimestampMicrosUtc(values) => values.push(0),
            PgColumnValues::Float32(values) => values.push(0.0),
            PgColumnValues::Float64(values) => values.push(0.0),
            PgColumnValues::Decimal128 { values, .. } => values.push(0),
            PgColumnValues::Utf8 { offsets, data }
            | PgColumnValues::Binary { offsets, data }
            | PgColumnValues::Ewkb { offsets, data } => offsets.push(data.len() as i32),
        }
        self.set_valid(false);
    }

    fn push(
        &mut self,
        ty: PgWireType,
        value: &[u8],
        row: u64,
        column: usize,
    ) -> Result<(), CopyError> {
        let width = |expected: usize| {
            if value.len() == expected {
                Ok(())
            } else {
                Err(CopyError::FieldWidth {
                    row,
                    column,
                    ty,
                    length: value.len(),
                })
            }
        };
        let invalid = |reason| CopyError::InvalidValue {
            row,
            column,
            ty,
            reason,
        };
        match &mut self.values {
            PgColumnValues::Bool(values) => {
                width(1)?;
                if value[0] > 1 {
                    return Err(invalid("boolean byte is neither 0 nor 1"));
                }
                values.push(value[0]);
            }
            PgColumnValues::Int16(values) => {
                width(2)?;
                values.push(i16::from_be_bytes(value.try_into().expect("width")));
            }
            PgColumnValues::Int32(values) => {
                width(4)?;
                values.push(i32::from_be_bytes(value.try_into().expect("width")));
            }
            PgColumnValues::Int64(values) => {
                width(8)?;
                values.push(i64::from_be_bytes(value.try_into().expect("width")));
            }
            PgColumnValues::Float32(values) => {
                width(4)?;
                values.push(f32::from_be_bytes(value.try_into().expect("width")));
            }
            PgColumnValues::Float64(values) => {
                width(8)?;
                values.push(f64::from_be_bytes(value.try_into().expect("width")));
            }
            PgColumnValues::Decimal128 {
                precision,
                scale,
                values,
            } => values.push(decode_numeric(value, *precision, *scale).map_err(invalid)?),
            PgColumnValues::Date32(values) => {
                width(4)?;
                let days = i32::from_be_bytes(value.try_into().expect("width"));
                if days == i32::MAX || days == i32::MIN {
                    return Err(invalid("infinite date"));
                }
                values.push(
                    days.checked_add(PG_EPOCH_DAYS)
                        .ok_or_else(|| invalid("date outside the date32 range"))?,
                );
            }
            PgColumnValues::TimestampMicros(values)
            | PgColumnValues::TimestampMicrosUtc(values) => {
                width(8)?;
                let micros = i64::from_be_bytes(value.try_into().expect("width"));
                if micros == i64::MAX || micros == i64::MIN {
                    return Err(invalid("infinite timestamp"));
                }
                values.push(
                    micros
                        .checked_add(PG_EPOCH_MICROS)
                        .ok_or_else(|| invalid("timestamp outside the int64 range"))?,
                );
            }
            PgColumnValues::Utf8 { offsets, data } => {
                if std::str::from_utf8(value).is_err() {
                    return Err(invalid("text is not valid UTF-8"));
                }
                data.extend_from_slice(value);
                offsets.push(data.len() as i32);
            }
            PgColumnValues::Binary { offsets, data } | PgColumnValues::Ewkb { offsets, data } => {
                data.extend_from_slice(value);
                offsets.push(data.len() as i32);
            }
        }
        self.set_valid(true);
        Ok(())
    }
}

const NUMERIC_POS: u16 = 0x0000;
const NUMERIC_NEG: u16 = 0x4000;
const NUMERIC_NAN: u16 = 0xC000;
const NUMERIC_PINF: u16 = 0xD000;
const NUMERIC_NINF: u16 = 0xF000;

/// Decode PostgreSQL's `numeric_send` form into an exact `i128` at `scale`.
///
/// The wire value is `ndigits, weight, sign, dscale` (all 16-bit) followed by
/// `ndigits` base-10000 digits, the first worth `10000^weight`. A value that
/// needs more fractional digits than `scale`, or more than `precision` total
/// digits, is rejected rather than rounded.
pub(crate) fn decode_numeric(value: &[u8], precision: u8, scale: u8) -> Result<i128, &'static str> {
    if value.len() < 8 {
        return Err("numeric header is truncated");
    }
    let word = |index: usize| u16::from_be_bytes([value[2 * index], value[2 * index + 1]]);
    let ndigits = word(0) as usize;
    let weight = word(1) as i16 as i32;
    let sign = word(2);
    let dscale = word(3);
    if value.len() != 8 + 2 * ndigits {
        return Err("numeric digit count disagrees with its length");
    }
    match sign {
        NUMERIC_POS | NUMERIC_NEG => {}
        NUMERIC_NAN => return Err("numeric NaN has no decimal representation"),
        NUMERIC_PINF | NUMERIC_NINF => {
            return Err("numeric infinity has no decimal representation")
        }
        _ => return Err("invalid numeric sign"),
    }
    if dscale & 0xC000 != 0 {
        return Err("invalid numeric display scale");
    }
    let limit = 10i128.pow(u32::from(precision));
    let mut unscaled: i128 = 0;
    for index in 0..ndigits {
        let digit = word(4 + index);
        if digit >= 10_000 {
            return Err("numeric digit is not base 10000");
        }
        // Exponent of this digit's least significant decimal place, relative
        // to 10^-scale.
        let place = 4 * (weight - index as i32) + i32::from(scale);
        let digit = i128::from(digit);
        if place >= 0 {
            let factor = 10i128
                .checked_pow(place as u32)
                .ok_or("numeric exceeds the declared precision")?;
            unscaled = digit
                .checked_mul(factor)
                .and_then(|term| unscaled.checked_add(term))
                .filter(|total| *total < limit)
                .ok_or("numeric exceeds the declared precision")?;
        } else {
            // The digit's value in units of 10^-scale is digit / 10^shift,
            // which must be an integer; digits are below 10^4.
            let shift = (-place) as u32;
            if shift >= 5 {
                if digit != 0 {
                    return Err("numeric has more fractional digits than the declared scale");
                }
                continue;
            }
            let divisor = 10i128.pow(shift);
            if digit % divisor != 0 {
                return Err("numeric has more fractional digits than the declared scale");
            }
            unscaled = unscaled
                .checked_add(digit / divisor)
                .filter(|total| *total < limit)
                .ok_or("numeric exceeds the declared precision")?;
        }
    }
    Ok(if sign == NUMERIC_NEG {
        -unscaled
    } else {
        unscaled
    })
}
