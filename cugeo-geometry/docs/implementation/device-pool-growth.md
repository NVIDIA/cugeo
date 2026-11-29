<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reduce pool growth cost on an integrated device

On an integrated device, such as Thor or GB10, the same query can take
seconds longer in one run than in the next. Part of a query's time can go to
the Linux kernel, which reclaims page cache and compacts memory while cuGeo's
device pool grows.
[Pool growth on integrated devices](query-resource-evidence.md#pool-growth-on-integrated-devices)
explains why. This guide shows how to recognize that cost, how to grow the
pool before the query, and which host settings act on memory fragmentation.

Each effect below is marked as measured, with the hardware and the runs, or
as reasoned when no run has measured it. The first measurements come from the
nearest-neighbor query that the explanation describes, at scale factor 100.
A Thor sweep of reservations at 25 to 100% of the limit, and paired runs of
four SpatialBench sf100 cases on Thor and five on GB10, add to them where this
guide names them.

## Recognize the cost

The commands below use standard Linux files and `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`; they
need no cuGeo build option.

### Compare runs of the same query

Run the query three or more times, each in a new process, with
`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`. The profile is JSON lines on standard error:

```bash
CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1 CUGEO_GEOMETRY_CUDF_LIBRARY=/path/to/libcugeo_geometry_cudf.so \
target/release/cugeo-geometry-query --sql query.sql \
  --table building=/data/building --table trip=/data/trip \
  > result.tsv 2> profile.jsonl
```

Compare the `elapsed_ms` of the `end_to_end` record and of the `operator`
record across runs. For a nearest-neighbor join the `operator` record also
reports `knn_join_target_partition_ms`. Measured on Thor (sm_110, driver
595.78, four runs): the target partitions took 54.4 to 70.9 s, and the pool's
growth inside them made all of that spread. Reasoned from those runs: a
stage that varies this much while the inputs stay the same suggests the
pool's growth, and the counters below confirm it.

### Watch the reclaim and compaction counters

`/proc/vmstat` counts the pages the kernel scans for compaction
(`compact_migrate_scanned`), the times an allocation waited for compaction
(`compact_stall`) and the pages it scans in direct reclaim (`pgscan_direct`).
Read them before and after the query and print the difference:

```bash
counters='^(compact_stall|compact_migrate_scanned|pgscan_direct) '
grep -E "$counters" /proc/vmstat > vmstat-before.txt
CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1 CUGEO_GEOMETRY_CUDF_LIBRARY=/path/to/libcugeo_geometry_cudf.so \
target/release/cugeo-geometry-query --sql query.sql \
  --table building=/data/building --table trip=/data/trip \
  > result.tsv 2> profile.jsonl
grep -E "$counters" /proc/vmstat > vmstat-after.txt
paste vmstat-before.txt vmstat-after.txt | awk '{ print $1, $4 - $2 }'
```

The counters are for the whole host, so other processes' work adds to them.
Measured on Thor (sm_110, driver 595.78, four runs): the pool's growth inside
the target partitions scanned 67.7 to 359.1 million pages for compaction and
134 to 221 thousand pages in direct reclaim. In a later set of four runs on
Thor (sm_110; that record names no driver version), the one run that paid the
cost scanned 151 million pages for compaction. The three whose growth cost 31
to 57 ms/GiB still scanned up to 2.2 million pages for compaction and 69
thousand in direct reclaim. Reasoned from those runs: a rise of tens of
millions of compaction-scanned pages during the query marks the cost, and a
rise of a few million does not.

### Count free 2 MiB blocks

`/proc/buddyinfo` lists the free blocks of each zone by order: the column for
order *n* counts blocks of 2<sup>*n*</sup> pages. With 4 KiB pages
(`getconf PAGESIZE` prints `4096`), order 9 is a 2 MiB block. This command
prints the free memory in blocks of 2 MiB or larger in each node's `Normal`
zone:

```bash
awk '$4 == "Normal" { s = 0; for (i = 14; i <= NF; i++) s += $i * 2^(i - 14); print "node", $2, s * 2, "MiB" }' /proc/buddyinfo
```

Treat the count as one more reading, not a predictor. Measured on Thor
(sm_110, driver 595.78, four runs), the slowest run started its target
partitions with 1.4 GiB in such blocks, against 2.9 to 3.2 GiB in the others.
In the later set of four runs on Thor, the one slow run had the most free
2 MiB blocks when the pool was created, and a count inside the other runs'
range at the first partition.

## Grow the pool before the query

`cugeo-geometry-query --device-reserve` and `Session(device_reserve=...)` grow the
process device pool once, after the query's native context exists and before
the first query reads input. The query then takes memory the pool already
holds instead of growing it under reclaim. The growth happens only on an
integrated device that allocates from cuGeo's pool; on a discrete device, or
in a session with a `memory_resource`, nothing is reserved. Nothing grows the
pool ahead of a query unless you ask for it.

### Choose the amount

Use the query's device peak. Run the query once with
`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1` and read `peak_bytes` from the `device_memory` record,
which the native context prints when it is released. Round it up to a whole
GiB. In the measured Thor runs the peak was 93,165,648,384 bytes and the
reservation was `87GiB`.

The request is capped at the limit in force: the session's device memory
limit or the integrated bound, whichever is smaller. `limit` asks for that
whole limit. Measured on Thor (sm_110, driver 595.78), in new processes that
reserved 25 to 100% of the limit: reservations within the driver's free memory
figure grew at 10 to 12 ms/GiB. When that figure was below the limit,
reserving 90% and 100% of the limit passed it and took 137 s and 316 s (1.47
and 3.03 s/GiB) in reclaim and compaction. Reserving the whole limit can move
that cost into the reservation itself.

### Reserve with cugeo-geometry-query

`--device-reserve` takes a nonzero size, with the same units as
`--device-memory-limit` (K, M, G and T, or KiB, MiB, GiB and TiB, as binary
multiples), or `limit`:

```bash
CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1 CUGEO_GEOMETRY_CUDF_LIBRARY=/path/to/libcugeo_geometry_cudf.so \
target/release/cugeo-geometry-query --sql query.sql \
  --table building=/data/building --table trip=/data/trip \
  --device-reserve 87GiB > result.tsv 2> profile.jsonl
```

`cugeo-geometry-query` runs one query and keeps the pool's reserve until it exits, so the
reservation serves that query. A value of 0 or one that is not a size is a
usage error, with exit status 2. When the native call fails, `cugeo-geometry-query` writes
a record with the marker `"geometry_query_device_reserve_error": 1` and runs the
query without the reservation.

With `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, the reservation prints a `device_reserve`
record:

| Field | Value |
| --- | --- |
| `outcome` | `reserved`; `not_applicable` on a discrete device or with a device allocator; `refused` when the device refused the growth, which was trimmed back so the query grows the pool on demand |
| `requested_bytes` | The size given, or 2<sup>64</sup> - 1 for `limit` |
| `target_bytes` | The request capped at the limit in force; 0 when not applicable |
| `reserve_before_bytes`, `reserve_after_bytes` | The pool's free reserve before and after the growth |
| `elapsed_ms` | The growth's time |
| `cuda_status` | The CUDA driver status of a refused growth; 0 otherwise |

The `device_memory` record also reports the context's
`reservation_target_bytes` and `reservation_outcome`.

### Reserve from Python

`Session(device_reserve=...)` takes an `int` of bytes from 1 to
2<sup>64</sup> - 1, or `"limit"`. Another type, `bool` included, raises
`TypeError`; an `int` outside that range or another string raises
`ValueError`, before the session opens its native context.
`session.device_reservation` reports the growth as a dict with the fields of
the `device_reserve` record:

```python
from pathlib import Path

import cugeo.geometry

tables = {
    "building": cugeo.geometry.table_from_file("/data/building.parquet"),
    "trip": cugeo.geometry.table_from_file("/data/trip.parquet"),
}
with cugeo.geometry.Session(device_reserve=87 << 30) as session:
    result = session.sql(Path("query.sql").read_text(), tables=tables)
    print(session.device_reservation["outcome"])
```

The growth happens when the session opens its native context, at its first
query or registration. `session.device_reservation` is `None` before then,
without `device_reserve`, and when the native call failed; the queries run in
each case.

The reserve belongs to the process's pool, and the
[reserve policy](../../python/cugeo/geometry/README.md#device-memory-between-queries)
sets how long it lasts:

- Under the default `"release"` policy, the pool keeps the reserve for the
  session's first query and for every query that starts within one second of
  the previous one. Once the process has run no query in a session without a
  `memory_resource` for one second, or the
  session's native context is destroyed, the pool returns it to the device;
  later queries grow the pool on demand.
- Under `cugeo.geometry.set_device_reserve_policy("retain")`, the reserve
  stays for later queries until the process exits. Other processes on the
  host see that memory as used.

See [Reserving ahead](../../python/cugeo/geometry/README.md#reserving-ahead)
for the full rules.

### What the reservation changed

The reservation removes the pool's growth from the query. Whether it shortens
the query depends on whether that run would have paid the cost, which varies
between runs:

- **Thor (sm_110, driver 595.78), two runs.** Growing the pool by the run's
  peak when the pool was created took 0.92 and 0.94 s, and the query grew
  nothing after it. The target partitions took 50.7 and 50.8 s, against 54.4
  to 70.9 s in four runs without it; the queries took 61.2 and 61.4 s, against
  63.6 to 80.6 s. These runs used a test build that grows the pool at its
  creation, not `--device-reserve`.
- **Thor (sm_110; the record names no driver version), one run with
  `cugeo-geometry-query --device-reserve 87GiB`.** The reservation took 937 ms for 93,415,538,688
  bytes. The target partitions took 51.02 s and the query 61.56 s. Of four
  runs in the same set without a reservation, three took 50.27 to 50.64 s in
  the target partitions, because their growth cost only 31 to 57 ms/GiB.
- **GB10 (sm_121, driver 580.178.04), one run.** Growing the pool by the run's
  peak took 2.95 s before the query. The target partitions took 29.5 s,
  against 30.0 to 32.4 s in four runs without it, but the query took 46.5 s,
  against 42.7 to 44.8 s. The reservation moved the cost ahead of the query
  rather than removing it.

Later runs paired each reservation of a case's peak with runs that reserved
nothing, alternating them over three to six rounds per case:

- **Thor (sm_110, driver 595.78), four SpatialBench sf100 cases including this
  one.** The reservation took 0.95 to 1.1 s, and the queries ran 0.26 to 1.9 s
  (0.4 to 6.3%) faster than without it. No run without a reservation reclaimed
  in that window, so these runs do not show what a reservation saves under
  reclaim.
- **GB10 (sm_121, driver 580.178.04), five SpatialBench sf100 cases including
  this one.** The reservation took at most 3.8 s. Three queries ran within the
  range of the runs without it and one 51 ms above that range. In the case
  whose peak was 97.7 GiB the query took 8.8 s longer, and its input reads
  10.5 s longer.

## Change host settings

These settings act on the whole host and need root. Each one changes memory
behavior for every process, so they are the host administrator's decision.
`sysctl -w` lasts until the next boot; a file in `/etc/sysctl.d/` makes a
value persistent, and removing the file you added undoes that. Save a
setting's current value before you change it, and restore that saved value to
undo the change: the host's value may not be the kernel's default.

### Compact memory and drop the page cache before a run

```bash
sync
echo 3 | sudo tee /proc/sys/vm/drop_caches
echo 1 | sudo tee /proc/sys/vm/compact_memory
```

Writing 3 to `drop_caches` frees the clean page cache and reclaimable kernel
objects, and writing 1 to `compact_memory` compacts memory into larger free
blocks, once. Neither leaves a setting behind, so there is nothing to undo;
the page cache refills as files are read.

Measured on Thor (sm_110; the record names no driver version), four runs with
these three commands just before the query, alternating with four runs
without them, none of them reserving:

- In no prepared run did the pool's growth in the target partitions scan a
  page for compaction or direct reclaim, and the target partitions took 50.25
  to 50.29 s.
- The prepared runs' median target partition, 50.28 s, lay inside the
  unprepared runs' range of 50.27 to 62.93 s, so preparation did not shorten
  it.
- The prepared runs' median query time was 62.74 s, against 59.37 s without
  preparation. With the page cache dropped, the query read its inputs from
  storage: 8.4 s against 5.4 s.

The commands were measured together; none was measured alone.

### Raise proactive compaction

`vm.compaction_proactiveness` (0 to 100; the kernel's default is 20) sets how
hard the kernel compacts memory in the background, before an allocation needs
it:

```bash
saved_proactiveness=$(sysctl -n vm.compaction_proactiveness)
sudo sysctl -w vm.compaction_proactiveness=80
```

To undo, restore the saved value:

```bash
sudo sysctl -w vm.compaction_proactiveness="$saved_proactiveness"
```

Reasoned, not measured: more background compaction leaves more free 2 MiB
blocks for the pool's growth, at the cost of kernel CPU time while other work
runs. No cuGeo run has measured it.

### Raise the free-memory watermarks

`vm.min_free_kbytes` is the memory the kernel keeps free.
`vm.watermark_scale_factor` (in units of 0.01% of memory; the kernel's default
is 10) sets how far above that minimum the kernel's background reclaim starts
and stops:

```bash
saved_min_free=$(sysctl -n vm.min_free_kbytes)
saved_scale=$(sysctl -n vm.watermark_scale_factor)
sudo sysctl -w vm.watermark_scale_factor=200
sudo sysctl -w vm.min_free_kbytes=1048576
```

To undo, restore the saved values:

```bash
sudo sysctl -w vm.watermark_scale_factor="$saved_scale"
sudo sysctl -w vm.min_free_kbytes="$saved_min_free"
```

Reasoned, not measured: higher watermarks make the kernel reclaim in the
background earlier and keep more memory free, so fewer of the pool's growths
reclaim in cuGeo's thread. The memory kept free is unavailable to every
process, cuGeo's pool included. No cuGeo run has measured either setting.

### Reserve a CMA or hugetlb region

The two regions hold memory back in different ways:

- A contiguous memory allocator (CMA) region is reserved at boot. While no
  CMA user has claimed its pages, the kernel lends them to movable
  allocations, such as page cache and processes' anonymous memory, so other
  processes can still use them. Unmovable kernel allocations cannot. When a
  CMA user claims pages, the kernel first migrates the borrowed ones out
  ([`cma_pages` in Physical memory](https://docs.kernel.org/mm/physical_memory.html#zones)).
- A persistent hugetlb page leaves the ordinary page allocator. Only programs
  that map huge pages through hugetlbfs, `MAP_HUGETLB` or `SHM_HUGETLB` can use
  it; every other process loses that memory until the count is lowered
  ([HugeTLB pages](https://docs.kernel.org/admin-guide/mm/hugetlbpage.html)).

A CMA region is set with the kernel boot parameter `cma=SIZE`
([kernel parameters](https://docs.kernel.org/admin-guide/kernel-parameters.html)).
Before you change it, check the running kernel's command line for an existing
`cma=` argument and keep a copy of it:

```bash
grep -o 'cma=[^ ]*' /proc/cmdline
```

To undo, restore that argument in the boot loader's configuration and reboot.
Remove `cma=` only when the command printed nothing, so you added it.

A hugetlb pool is set with `vm.nr_hugepages`, a count of huge pages of the size
`Hugepagesize` in `/proc/meminfo` shows:

```bash
saved_hugepages=$(sysctl -n vm.nr_hugepages)
sudo sysctl -w vm.nr_hugepages=4096
```

To undo, restore the saved count:

```bash
sudo sysctl -w vm.nr_hugepages="$saved_hugepages"
```

Reasoned, not measured: whether the CUDA driver serves cuGeo's pool from
either region, and what that would change for cuGeo, are not established. No
cuGeo run has measured either one.
