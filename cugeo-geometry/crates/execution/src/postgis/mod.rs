// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct PostgreSQL geometry ingest: planned in Rust, streamed through binary COPY,
//! decoded on the device.
//!
//! A [`PostgisSource`] names a table (optionally a column projection) or a
//! caller SQL query. Planning resolves it inside one `REPEATABLE READ, READ
//! ONLY` transaction into a [`PostgisScanPlan`]: exact wire types for every
//! column and, for each `geometry` column, the SRID the device decoder
//! enforces. Scanning runs `COPY (<select>) TO STDOUT (FORMAT binary)` once
//! and decodes the stream in bounded batches ([`copy_binary`]); the whole
//! result is never held on the host.
//!
//! Geometry arrives as `geometry_send` output, whose captured wire format is
//! little-endian EWKB: the SRID flag (`0x20000000`) and a 4-byte SRID follow
//! the type word only when the value's SRID is nonzero, Z/M use the EWKB
//! flags (`0x80000000`/`0x40000000`), members of a multi geometry repeat the
//! Z/M flags but carry no SRID, and `POINT EMPTY` is a Point with NaN
//! ordinates. The column SRID comes from the column's `geometry(type, srid)`
//! typmod, or from an explicit declaration for unconstrained columns and
//! computed query outputs; it is passed as `identity.srid`, so a row whose
//! EWKB SRID differs fails the decode with `CRS_MISMATCH`. The SRID is never
//! inferred from the data and the geometry is never re-encoded by the server
//! (no `ST_AsBinary`).
//!
//! `geography` columns are a typed rejection. Writes are out of scope.

pub mod copy_binary;
pub mod plan;

#[cfg(feature = "postgis")]
mod client;
#[cfg(feature = "postgis")]
mod device;

pub use copy_binary::{
    BatchBounds, CopyBinaryDecoder, CopyError, PgBatch, PgColumn, PgColumnValues, PgWireType,
};
pub use plan::{
    quote_identifier, ColumnFacts, GeometryColumn, GeometryLayout, GeometryTypmod, PlanError,
    PostgisCatalog, PostgisColumn, PostgisRelation, PostgisScanPlan, PostgisSource, SridSource,
};

#[cfg(feature = "postgis")]
pub use client::{PostgisConnection, PostgisError, PostgisScan, PostgresStream};
#[cfg(feature = "postgis")]
pub use device::{decode_geometry_column, GeometryDecodeError, GeometryDecodeOptions};
