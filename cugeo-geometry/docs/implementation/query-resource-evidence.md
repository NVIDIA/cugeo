<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Performance and scale

A small result can require a large scan. In the
[first spatial join](../site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md), `LIMIT 100` keeps
100 buildings after counting nearby pickups. cuGeo reads every pickup and
counts matches for every building before it keeps 100. Input rows, geometry
complexity, the number of matching pairs and the state needed for grouping
all affect the work and memory required.

A query runs on one NVIDIA GPU. `Session(device=...)` selects its CUDA device;
cuGeo does not distribute a query across GPUs or machines. The SQL path uses
cuGeo's CUDA geometry library for spatial computation and libcudf for table
operations. PostgreSQL and PostGIS supply test answers, not query execution.

To replace the sample inputs, follow [Query your own files](../site/guide/how-to/query-your-own-map-layers.md).
For reader formats and coordinate declarations, see [Input formats](../site/guide/reference/file-formats-layers-and-coordinate-metadata.md).

## Sizing GPU memory

The size of a compressed Parquet file is not its GPU memory requirement.
Budget for the columns the query reads after decompression, decoded geometry,
spatial indexes, intermediate columns, operator working memory and results.
A polygon with many vertices needs more coordinate storage and geometry work
than a point. A join can produce many more rows than either input when several
features match each other.

Without a session memory limit, cuGeo sizes each query's budget from the
available device memory. Other processes and results you retain leave less
room for that query. `Session(device_memory_limit=...)` caps the context's
budget, including live results and prepared geometry, as well as the running
query. The limit does not reserve that memory against other processes.
On an integrated device, whose GPU memory is the host's, the memory the context
takes beyond its pool's reserve is bounded with or without a session limit: by
the device's allocatable memory less a host reserve
([device memory limit](../../backends/cudf/contracts/device-memory.md#device-memory-limit-every-implementation)).
A lending allocation that the pool serves by growing instead can still pass
that bound, as "Integrated devices" there states.
See [Sessions](../../python/cugeo/geometry/README.md#sessions) for the budget
rules and `retained_device_bytes`.

`cugeo-geometry-query --csv` reads CSV through libcudf. Some allocations on libcudf's worker
threads are not counted toward `--device-memory-limit`, so do not use that
option as a cap on all device memory a CSV read can allocate. The backend's
[CSV allocation guidance](../../backends/cudf/README.md#csv-reads-with-doublequote-handling)
describes this accounting boundary.

`sql` keeps the complete result on the GPU. Reading `result.rows` also builds
a host copy and Python tuples; it does not release the GPU columns. Device
exports can keep those columns alive after the Python result is discarded.
Release results and exports you no longer need before the next large query.

The default device pool keeps its free reserve while the process runs
queries, so queries run back to back reuse it, and returns it once the process
has run no query in a session without a `memory_resource` for one second, or
when a session's native context is
destroyed. Memory freed after that return, such as a result you release later,
stays in the reserve until the process next idles after a query or a session's
native context is destroyed. `set_device_reserve_policy("retain")` keeps the
reserve across longer pauses too. This affects memory available to other GPU
users and the cost of later allocations. Sessions using your own `memory_resource` allocate
from that resource instead, so this policy does not affect them.
The [device reserve reference](../../python/cugeo/geometry/README.md#device-memory-between-queries)
describes its lifetime.

On an integrated device the pool's growth takes host memory while a query
runs, and that growth can cost far more than on a discrete GPU, as
[Pool growth on integrated devices](#pool-growth-on-integrated-devices)
describes.

## Pool growth on integrated devices

On an integrated device, such as Thor or GB10, the GPU uses the host's
memory. cuGeo's process device pool starts empty and grows while a query
allocates. Each growth has the CUDA driver map more host memory into the
pool, in 2 MiB granules on Thor. The Linux kernel can serve a growth in the
thread that asked for the memory: it frees page cache (direct reclaim) and
moves pages together into free blocks (compaction). That thread is cuGeo's
allocating thread, so the query waits for the kernel. Measured on Thor, the
slow growths were all kernel CPU time in that thread, while the kernel's
reclaim and compaction counters rose. That the kernel does this work when it
lacks free 2 MiB blocks is reasoned, not measured. On a discrete GPU the pool
grows in the GPU's own memory; measured on an RTX 6000 Ada, its growth ran no
reclaim or compaction.

The cost was measured with a nearest-neighbor join at SpatialBench scale
factor 100: each building's average distance to its 10 nearest trip pickups
([the nv-knn-building-to-pickups-k10 query](../../tools/spatialbench_generalization/cases/novel-knn/nv-knn-building-to-pickups-k10/query.sql)).
Each run was a new `cugeo-geometry-query` process, so the pool started empty. On Thor and
GB10 the pool grew by 86.94 GiB in every run: 72.19 GiB outside the join's
target partitions and 14.75 GiB inside them. On the RTX 6000 Ada the query ran
in five target partitions and the pool grew by 33.72 GiB. The rates are per
GiB the pool grew, so the rows compare the cost of each GiB, not runs of equal
volume:

| Device | Driver | Growth outside the partitions | Growth inside the partitions | Runs |
| --- | --- | --- | --- | --- |
| Thor (sm_110) | 595.78 | 14.9 to 15.4 ms/GiB, no reclaim or compaction | 313 to 1,428 ms/GiB, all kernel CPU time; 67.7 to 359.1 million pages scanned for compaction and 134 to 221 thousand by direct reclaim | 4 |
| GB10 (sm_121) | 580.178.04 | 37 to 39 ms/GiB | 66 to 67 ms/GiB in two runs, with compaction; the other two ran no reclaim or compaction | 4 |
| RTX 6000 Ada, discrete (sm_89) | not recorded | 0.8 to 0.9 ms/GiB over all of the growth | no reclaim or compaction | 2, on a shared machine |

On Thor the growth took 5.7 to 22.2 s of a 63.6 to 80.6 s query, and it made
all of the run-to-run variance: the target partitions took 54.4 to 70.9 s,
and 49.8 to 50.0 s once their growth time is subtracted. Why the kernel
served the earlier growth without reclaim and the last growth with it is not
established.

The cost is intermittent. In those four Thor runs it tracked the free blocks
of 2 MiB or larger at the first partition's start: 1.4 GiB in the slowest run
against 2.9 to 3.2 GiB in the others. It did not track free or cached memory.
A later set of four runs of the same case on Thor (sm_110; that record names
no driver version) did not bear the block count out. The cost appeared in one
run, at 887 ms/GiB with a 62.9 s target partition. In the other three the same
growth cost 31 to 57 ms/GiB and the target partitions took 50.27 to 50.64 s.
The slow run had the most free 2 MiB blocks when the pool was created, and at
the first partition its count lay inside the other runs' range. No measured
reading of the host predicts the cost run by run.

[Reduce pool growth cost on an integrated device](device-pool-growth.md)
shows how to recognize the cost, how to grow the pool before the query with
`cugeo-geometry-query --device-reserve` or `Session(device_reserve=...)`, and which host
settings act on fragmentation.

## Input chunks, result chunks and spill

These mechanisms bound different parts of a query:

| Mechanism | What cuGeo does | Limit |
| --- | --- | --- |
| Input chunking | Reads the point side of an eligible query, from a Parquet file or a registered Arrow table, in successive row ranges, such as pickups counted per building in the tutorial | The execution must reduce that input into mergeable aggregate state; other inputs and working state still need memory |
| Input partitioning | Reads a supported region, point-grid or nearest-neighbor target input, from a Parquet file or a registered Arrow table, in row ranges, including smaller-range retries after memory exhaustion | Only the query shapes described below support it |
| Operator spill | Moves selected intermediate state off the GPU and reads it back for computation | Only operators with a spill implementation can do this |
| Result chunking | `sql_chunked` returns successive parts of an eligible result | Other query shapes return one complete result |

Partitioning supports the region input of an inner Point×region spatial
join, or of a left join that keeps every region row, such as the tutorial's
building polygons.
It also supports the grid-indexed side of a keyless Point×Point `ST_DWithin`
join: one side's points are indexed in spatial bins, and the other side probes
them. Here "keyless" means the join has no equality-key condition. That input
must feed only one such join, must not be a LEFT join's preserved side, and
the other side must not be an upstream join's output pairs.

Partitioning also supports the region side of a generic inner Point×region
spatial join, one that is not fused into an aggregate.

Partitioning also supports the target side of a
[nearest-neighbor join](../site/guide/reference/spatial-sql-and-query-shape-support.md),
the input searched for each query row's `k` nearest rows. cuGeo searches
every target partition for each batch of query rows and keeps the `k`
nearest across all partitions before it returns a pair, so the pairs match
the unpartitioned join's. An aggregate over those pairs, such as each query
row's average distance to its `k` nearest rows, reads the same pairs. That
input must feed only that join, and the query side must not be an upstream
join's output pairs.

The planner checks these shapes through filters, projections and joins to
resident constants; it does not partition other spatial or equality
joins. The
[geometry-input contract](../../backends/cudf/contracts/geometry-inputs.md#geometry-decode-families-streaming-and-partitioning-planner)
states the conditions each shape must meet.

If device memory runs out, cuGeo first reclaims unused retained state and
retries when that frees memory. A query with a partitionable input can then
retry with smaller partitions.

A self-join reads one table twice, as in a join on a key and a distance.
When the query reads no input in chunks, cuGeo loads that table once for
both reads. When loading that table or running the join runs out of device
memory, cuGeo retries once with one read in chunks beside the other, which
reads the table a second time. Only some self-joins get this retry:

- The join returns pairs of rows, as an inner or `LEFT` join does. An
  `EXISTS` or `NOT EXISTS` subquery does not.
- The join condition includes a spatial predicate, such as `ST_DWithin`. A
  join on keys alone does not get the retry.
- The query reads the table exactly twice.
- The chunked read needs more than one chunk. When it fits in one, cuGeo
  raises the first error instead.

If no smaller supported partition fits, or the query has neither a
partitionable input nor such a self-join and reclamation cannot recover
enough memory, or the retry runs out as well, it raises `QueryError`.
Inspect `device_memory_exhausted`, `refusal_class` and `native_status` to
distinguish this failure from other errors; the
[Errors table](../site/guide/reference/errors-refusals-and-diagnostic-fields.md) defines their values. Release unneeded results and device exports, or raise a
session memory limit that leaves too little room, before retrying.

For example, generic mergeable aggregate state and grouped point-hull member
state can spill. The spill store uses host memory while host and cgroup
limits leave headroom, then anonymous temporary files in `TMPDIR` (otherwise
`/tmp`). When a query's spill state that held host memory is released, the
process returns its free heap memory to the operating system (with glibc),
so that on a GPU that shares host memory it does not shrink later queries'
device budgets. Allow room for those files and for host staging buffers.
Spilling adds copies and possibly disk I/O. An equality join's build keys and hash table,
in contrast, stay on the GPU throughout execution. Spill therefore does not
guarantee that an arbitrary query fits. The
[aggregate state contract](../../backends/cudf/contracts/aggregate-state.md#partition-and-spill)
defines the shared partition and spill policy and which aggregate state can
move off the GPU, and [equality joins](../../backends/cudf/contracts/equi-join.md)
state which operator data can move off the GPU.

`sql_chunked` can stream spatial, equality and nearest-neighbor join results
through filters and projections, optionally with `ORDER BY`, without `LIMIT`.
A sorted stream holds the whole sorted relation on the GPU until the reader
ends or is closed; output chunks do not reduce that sorting requirement.
Check `reader.streamed`: an aggregate, or a query whose input is itself read
in chunks or partitions, returns its whole result as one chunk. That result
must fit on the GPU. `chunk_read_limit` bounds a streamed chunk's GPU bytes,
with at least one row per chunk; it does not bound the whole query. Keeping
every chunk in a list defeats the memory saving. Consume and release chunks
as you go. See [Results in chunks](../../python/cugeo/geometry/README.md#results-in-chunks)
for the API and failure behavior.

## Setup and data transfers

Importing `cugeo.geometry` and describing file sources do not initialize CUDA.
The first query or table registration creates the session's native context.
Later queries reuse it;
planning and any required file reads remain part of the query. Input access also
depends on storage and whether the operating system has cached the file data.

When measuring the first result, include CUDA initialization, file reads,
execution and conversion to the form your application consumes. Record process
startup separately if it occurs before query submission. Measure later queries
in the same session separately. A minimal CUDA driver and primary-context probe
in fresh processes on the same GPU measures driver initialization alone. Native
library loading, context setup, first-read setup and kernel loading also
contribute to first use. Their cost is separate from the driver baseline.

Compare the same SQL, input files and delivery steps under comparable GPU load.
Other GPU work can slow reads and execution on later calls too. Interleave
driver probes and full queries, report their spread, and profile the phases
above the driver baseline before attributing that time to initialization.
Excluding setup from a query timer does not establish a reduction in the time
from process start to the first result.

`sql` returns GPU columns. `to_arrow()` copies the result to host columns;
`rows` also converts those columns into Python tuples. A small aggregate
result can make that copy small even when its input is large. Returning every
matching pair can instead require substantial device and host memory. If the
next query consumes a previous result, register it with the same session's
[table_from_arrow](../../python/cugeo/geometry/README.md#arrow-and-result-sources)
to reuse its GPU columns without a host copy. Registration can still allocate
normalized offsets, as the API's memory and lifetime rules describe.

A CPU engine may be preferable for small or occasional queries where GPU
setup and transfers outweigh computation, or when data already resides in a
CPU database with a useful index. Consider the work from reading inputs to
the form your application consumes, including host conversion. There is no
single input-size cutoff: geometry complexity, candidate matches, output size
and available memory change the work. Use another engine for SQL or input
formats outside [cuGeo's supported subset](../site/guide/reference/spatial-sql-and-query-shape-support.md).

## Inspecting input and result chunks

To inspect how the input was divided, make a separate diagnostic run with
`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`. It writes JSON lines to standard error. Events with
`stage="scan_plan"` identify the `input` and report `chunks` (the planned scan
chunks or partitions), `maximum_chunk_rows` and `maximum_chunk_estimated_bytes`.
These counts and estimates describe the diagnostic execution, not a fixed
input capacity. The session's `device_memory_limit` and `memory_resource`
and the reader's `chunk_read_limit` affect available memory and delivery.
See the [session controls](../../python/cugeo/geometry/README.md#sessions) and
[execution profiling reference](../../crates/execution/README.md#run-sql-from-local-files).
Profiling adds synchronization to attribute work to stages. Use it for
diagnosis and leave it off for normal queries. `reader.streamed` tells you
whether `sql_chunked` is streaming the
result or returning one complete chunk; consume chunks as they arrive to
avoid retaining the whole output yourself.
