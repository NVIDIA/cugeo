<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Streaming results

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Result streams (every stage program's RESULT)

A pair join can produce far more rows than the device holds: two tables of a million rows each, joined on a
key with 4,000 values, give 250 million rows. `cugeo_geometry_cudf_execute` builds that result whole and fails with
`CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` under a 1 GiB limit.
`cugeo_geometry_cudf_execute_result_stream` runs the same program and publishes its rows in
bounded batches as the join produces them, so the device holds the inputs,
one page of the join and the batches the caller has not released. A sorted
stream also holds the whole sorted relation until it ends
(`src/result_stream.cpp`, `backends/cudf/include/cugeo/geometry/cudf/api.h`).

### Admission

Admission is CPU-only and runs before any device work
(`stage::result_stream_shape`, `src/stage_plan/stage_roles.cpp`). A program
streams its result in one of two shapes:

- **Paged.** RESULT reads the pages of a pair join (SPATIAL_JOIN,
  EQUI_JOIN, KNN_JOIN) through row-local FILTER, PROJECT
  and CONSTANT_JOIN stages. Each page becomes one or more batches as the
  join emits it.
- **Sorted.** RESULT reads, through PROJECT and FILTER, a SORT whose input is
  such pages. The input completes first; its rows
  are then published in order, a slice at a time, and stay on the device
  until the stream ends, fails or is closed.

A materialized stage collects its pages, so a plan with one between the join
and RESULT streams in neither shape. A stream fixes its schema before any
row exists, so a plan with a `CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW` RESULT field
of geometry type 0 (left to the rows) streams in neither shape either.
Every other program fails with
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` and runs through `cugeo_geometry_cudf_execute`: LIMIT, aggregates,
DISTINCT, windows, ORDER BY with LIMIT, and plans without a pair join.
Chunked and partitioned inputs (`cugeo_geometry_cudf_execute_streamed`) are not accepted.

Rust makes the same decision: Select on its `StagePlan`
(`StagePlan::result_stream`,
`crates/execution/src/planning/physical/select/result_stream.rs`),
and `PlannedFileQuery::result_stream`
(`crates/execution/src/file_query/plan.rs`) on the RESULT fields.
The tier-0 admission oracle
(`crates/cases/tests/cases/stage_admission_oracle.rs`) checks that the two
agree on every plan of its corpora and on a fixed set of spatialbench
queries with known shapes.

### Batches

`cugeo_geometry_cudf_result_stream_next` returns one batch per call, and NULL once every
row was published. The execution runs only inside `next`,
`cugeo_geometry_cudf_result_stream_export_arrow_schema` and `cugeo_geometry_cudf_result_stream_close`,
on a thread the stream owns, so nothing runs on the device between calls.
Other calls on the context between them (on a batch, or another execution)
do not run concurrently with the execution. The device memory they still
hold when it resumes is not available to it, and a page or batch it then
cannot fit fails the stream with a resource status.

- **Rows.** An unordered result promises the multiset of rows; a sorted
  result publishes its rows in order. No row is published twice. A whole
  result with no rows is one zero-row batch.
- **Schema.** `cugeo_geometry_cudf_result_stream_export_arrow_schema` exports the stream's
  Arrow schema, built from a zero-row frame of RESULT's input before any
  stage runs, so it runs no join (a row-decided SRID builds it later,
  below). Every batch exported with the same
  `cugeo_geometry_cudf_arrow_export_options` has that schema, except the column owner and
  version identities: each batch is a `cugeo_geometry_cudf_result` of its own and stays
  valid after the stream is closed or released. A
  `CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB` field, which a whole result
  publishes as GeoArrow or ISO WKB as its rows decide, is ISO WKB in the
  stream's schema and every batch, since the schema precedes those rows.
  Explicit GeoArrow and single-family fields are GeoArrow as in a whole
  result.
- **Row-decided SRID.** A RESULT field whose `srid_source` is
  `CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS` has the SRID of the result's non-NULL rows, 0 when
  there are none ([geometry results](geometry-results.md)). The stream
  agrees it per published frame, before building that frame's batches, and
  builds the schema once every such field has one (the execution runs up to
  that frame), else at the end. The schema and every batch name the SRID of
  the first frame with a non-NULL row of the field; a later frame whose
  non-NULL rows carry another SRID fails the stream with
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. The batches of earlier frames, the pages whose rows
  of the field are all NULL, wait in the stream and are returned in order,
  labelled with the agreed SRID, once it is agreed. They count against the
  context's device memory as held batches do (below), and `close` releases
  them.
- **Size.** `chunk_read_limit` bounds each batch's retained device bytes, as
  libcudf's chunked readers bound a chunk. The stream builds its first
  batch from 4,096 rows to measure the bytes per row, then sizes each batch
  from that. A
  batch over the limit is built again with proportionally fewer rows; it
  holds at least one row even when that row alone passes the limit. With
  `chunk_read_limit = 0`, a paged batch is a whole page of the join, and
  sorted batches are sized, the same way, to a quarter of the relational
  page budget.
- **Out of memory.** A batch whose construction runs out of device memory is
  built again with half the rows. A single row that does not fit is
  `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`.

### Held batches and failures

The batches the caller still holds, and those waiting for a row-decided
SRID, count against the context's device memory beside the execution.
Before it builds another batch, the stream compares the context's available
bytes with the largest batch built so far. When batches are held or waiting
and the next one cannot fit, `next` fails with `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`, and
`cugeo_geometry_cudf_result_stream_info.error_held_device_bytes` reports the bytes the
caller holds. The refusal ends the stream, as any failure does, and frees
the waiting batches; a caller avoids the refusal for its own batches by
releasing them before calling `next`. A stream with no batch left to build
ends normally whatever the caller holds.

Any failure moves the stream to `CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED`: every later
`next` returns the same status, and the rows already published are not
published again. `cugeo_geometry_cudf_result_stream_close` cancels the work not yet done
and frees the execution's state before it returns; the last release of an
open stream closes it. A closed stream rejects `next` with
`CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`.

### Validation

`cugeo_geometry_cudf_live_result_stream_test` (`tests/live_result_stream_test.cpp`)
compares streamed results with PostgreSQL as bags, and sorted results as
sequences, over LEFT joins with unmatched rows, duplicate matches, NULL keys
and a geometry output column. It also runs the 250-million-row join above
under a 1 GiB limit against a host model of its rows, and checks held,
released, early-closed and failed streams, the stream schema before any
join runs, the batch sizing (the probe grown to `chunk_read_limit`, halving
on an injected out-of-memory failure, the one-row refusal), batches held to
the end of a stream with no room left, other calls on the context between
`next` calls, and libcudf's pinned resource between calls on a context with
a `host_allocator`.
`cugeo_geometry_cudf_live_result_stream_test_memcheck` runs the held, closed,
failed, interleaved, schema, empty and sorted cases under compute-sanitizer
memcheck with leak checking.

### Rust delivery

`FileQueryAdapter::execute_stream_in_context`
(`crates/execution/src/file_query/adapter.rs`) runs a plan whose
`PlannedFileQuery::result_stream` is a shape as a result stream when its inputs
load resident, and pulls the first batch before it returns. A failure up to
that batch published nothing, so the adapter retries it after a reclaim and
plans again on an observed-family refusal, as it does for `cugeo_geometry_cudf_execute`.
A failure of a later batch is returned as it is. A plan that does not
stream, or an attempt that streams or partitions an input, executes whole
and its result is the one batch.

### Session and Python delivery

`QuerySession::execute_chunked`
(`crates/execution/src/query_cli/session.rs`) delivers the adapter's
batches as `SessionChunks`, read with `has_next` and `read_chunk` after
libcudf's chunked readers. Each chunk is a `SessionResult` that the
session's memory ledger counts. `has_next` computes the next chunk, and the
chunks run the execution only inside those two calls, which the caller
serializes with the session's other calls. The Python package exposes the
chunks as `Session.sql_chunked` and `cugeo.geometry.sql_chunked`
(`python/cugeo/geometry/__init__.py`), which return a
`ChunkedResultReader`. The reader offers `has_next()`, `read_chunk()`,
iteration, `__arrow_c_schema__` and `__arrow_c_device_stream__`. The device
stream takes the reader's unread chunks and reads one per `get_next`, under
the session's lock. The reader, its device stream's `get_next` and `release`
included, waits for that lock and runs native work with the GIL released, so
a Python `memory_resource` can take the GIL on cuGeo's threads meanwhile. A
read that a `memory_resource`'s `KeyboardInterrupt` interrupts raises it and
keeps the chunk it computed for the next read. `sql` and `Session.sql`
return their result whole.
`crates/execution/tests/live/result_stream_live.rs` and the
`GpuChunkedResults` tests in `tests/test_cugeo.py` check these surfaces.
