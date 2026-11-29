<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stable Rust cugeo-geometry-cuda SDK

This crate dynamically loads the installed `cugeo_geometry_cuda_*` C ABI. It does not depend on
`cugeo-geometry-execution`, CUDA compiler tools, nightly Rust or oxide. A trusted native
library is selected explicitly with `unsafe Client::load(path, Provider::CudaCpp)`.
The loader compares `cugeo_geometry_cuda_contract_digest()` with its generated expectation
before reading SDK descriptors. Context creation passes that expectation to
the SDK; a mismatch returns `raw::UNSUPPORTED`.
Build metadata and capabilities describe implementation; they never establish
numerical approval. An unavailable oxide provider returns a native unsupported
implementation error.
Explicit provider selection must match the returned identity. A default choice is
resolved once; subsequent discovery and context creation use that concrete provider.

After loading, safe operations use borrowed host slices and owned context,
geometry, index and result handles. Successful uploads snapshot the geometry;
indices copy keys. Children retain the context and loaded library. Handles stay
on their owning Rust thread. Cross-context/provider use is rejected before native
submission. Native code independently checks descriptors and resource budgets.
Topological assurance remains a caller assertion tied to the geometry version.

The current binding provides blocking host geometry upload, reusable grouped
Intersects/count preparation, indexed nullable Intersects evaluation and bounded
host exports, asynchronous pair/count jobs,
GeoArrow device import, bounded FileGDB device geometry decode, consumer result leases and the five point/region
predicates with explicit operand order. `Client::load` requires every binding
entry point and reports a missing symbol before returning a client. Native submission statistics
are exposed directly; host upload/export calls are separate costs.

```
cargo run --release --example direct -- /installed/lib/libcugeo_geometry_cuda.so
```

The example verifies actual pair and grouped-count results. The crate builds
inside this repository: its build script generates `raw` and the layout test
from the SDK headers with `tools/abi_mirrors.py`, which needs `uv`, Python 3.12
or newer, libclang (`LIBCLANG_PATH` selects one) and CMake at build time; at
run time it needs only the loaded `libcugeo_geometry_cuda.so`. Public manifests use
explicit stable versions and do not inherit workspace data.

For installed qualification, set `CUGEO_GEOMETRY_CUDA_TEST_LIBRARY` to the trusted
installed `libcugeo_geometry_cuda.so` and `CUGEO_GEOMETRY_CUDA_TEST_INCLUDE` to the include
directory installed with that same library. Every test in the `installed` target
is registered `#[ignore]`, so the command passes `--include-ignored` to run them
together with the layout test:

```
cargo test --test layout --test installed -- --include-ignored --nocapture --test-threads=1
```

The layout test compares every public C struct's size and alignment and every
field's offset and size, and every constant, against a C11 compiler; the build
script generates it and `raw` from the headers. Without
`CUGEO_GEOMETRY_CUDA_TEST_INCLUDE` it compiles the crate's relative `../../include`
headers instead of the installed ones, staging the generated digest header
through the SDK's CMake helper.
The installed tests require actual GPU output and validate ownership and
budgets; several print an `EXECUTED` marker. Without `--include-ignored`, Cargo
reports them as ignored and runs none of them, so that invocation is not GPU
qualification evidence. With `--include-ignored` and no
`CUGEO_GEOMETRY_CUDA_TEST_LIBRARY`, each installed test panics and fails; none reports
`SKIP`.

The `cugeo-geometry-execution` crate uses `open_resident_image` for native library
ownership and these bindings for direct PostGIS device ingestion. SQL queries
reach the SDK through cugeo-geometry-cudf stage programs.


`Context::intersects_pairs_submit` and `execute_prepared_submit` copy request spans
before returning an owned `Job`. Query/state, bounded wait, cancellation, stats
and successful result retrieval are safe. `wait(None)` waits indefinitely;
`wait(Some(Duration::ZERO))` polls. A finite timeout is checked against the native
duration range and returns `Ok(false)` only while not ready. Cancellation errors
remain errors, and terminal cancellation is a no-op. Dropping the last job joins
and drains native work before releasing its context. The `jobs`
example demonstrates dropping context and inputs before retrieving the result.

`unsafe Context::reduce_prepared_point_regions_submit(points, index,
&PointRegionReduction)` submits the prepared Point-to-Region reduction
(`contracts/prepared-point-region-reduction.md`) as an owned `Job`: COUNT_VALID
and SUM_VALID_I64 states over device spans aligned with the complete Point
geometry, one result row per physical prepared Region row, read with
`DeviceResult::copy_point_region_reductions`. The request names an explicit
producer stream of the context's CUDA context; the SDK orders its work after
the work enqueued there before the call, so the job cannot complete before that
work does. The caller keeps the stream and every accumulator span alive and
unmodified until the job is terminal. Topology operations only; DWithin
returns Unsupported.

Device-resident input enters through GeoArrow import, which is explicitly unsafe:
`Context::import_arrow_device(&raw::ArrowSchema, &raw::ArrowDeviceArray, kind,
identity)`. It accepts one Arrow C Device column of a native GeoArrow family or
`geoarrow.wkb` on this context's CUDA device, with `kind` `raw::POINT`,
`raw::REGION` or `raw::ANY`. The call is blocking: the SDK waits on
`sync_event` (a `CUevent*` recorded after every write to the buffers, or null
when every such write has completed on the device), validates the
records and every row, and copies into provider-owned storage. Nothing is
retained afterwards and no release callback is invoked, so the caller keeps
ownership of the records and may free them once the call returns. The caller
must guarantee every host pointer reachable from the records is valid and the
device buffers stay mapped and unmodified during the call; the SDK checks device
provenance, extents and contents. MultiPoint and MultiLineString columns import
and report info but no operation executes them yet.

`unsafe DeviceResult::borrow_device(stream, Rc<StreamOwner>)` returns a
`DeviceLease`. The caller must provide a live stream from the result's context,
keep every queued read within `[0, length)`, and enqueue all reads before release.
The lease retains the result, library/context and stream owner even after their
parent handles are dropped. `release(&mut self)` waits for the consumer stream;
on error the lease and view remain live and release can be retried. Successful
release invalidates the view. Drop attempts release; if that fails, it deliberately
leaks the still-live native lease **and** its library/context/stream guard to avoid
freeing resources under outstanding reads. Use explicit release when cleanup
errors must be observed. All these handles remain neither Send nor Sync.

The installed interop tests execute an accepted cancel of a reduction job held on its
producer stream, cancellation racing completion after observable native progress,
copied targets, early parent release, device import without caller storage retention,
producer-stream ordering and consumer device-copy completion. Host doubles cover retryable failed
lease release and guard retention on failed Drop. C11 layout probes include all
new job/device descriptors. Set `CUGEO_GEOMETRY_CUDA_TEST_CUDA_INCLUDE` if the CUDA headers
are elsewhere; without them the probe declares the two CUDA handle types itself, so
the interop layouts are still compared. The layout test compiles the headers of the
revision `raw` was generated from; headers from another revision fail it.


`Context::grouped_predicate_counts` uses the operation-preserving prepared
entry for Intersects, Contains, Within, Covers or CoveredBy with explicit operand
order. It groups by the original nullable region keys. Index metadata (region
identity and independent key version) is checked and cached at preparation, then
attached to every request; no build metadata parsing or geometry hashing occurs
per query. The request selects the full SQL-left domain for its orientation.
NULL, typed-empty and CRS checks apply to that domain before pruning. Native
status 12 (`raw::CRS_MISMATCH`) identifies an evaluated PostGIS semantic error.


`Context::evaluate_pairing` exposes the blocking paired-domain entry.
`Pairing::Aligned` checks equal vector lengths; `BroadcastPoint` and
`BroadcastRegion` require exactly one row on that side even if the other side is
empty. `Indexed` takes two checked host `&[u64]` maps, preserving order and duplicates;
`u64::MAX` denotes a missing operand. Index spans are consumed before return.
Operation operand order is independent of the point/region map roles. Results
remain nullable Booleans; any evaluated CRS error rejects the complete result.
Geometry/context/library ownership follows the other blocking calls.
Entry-point availability does not approve a build.

`PreparedQuery` specifies an original SQL-left `Range<u64>` and a typed consumer.
`Context::execute_prepared` supports CountRows, Exists and NotExists. Selection
exports are sorted unique `u64` row IDs; NotExists includes NULL/empty rows without
a TRUE partner and does not apply nullable negation. `execute_prepared_submit`
copies the request and returns the existing owned Job; every input is SDK-owned,
so the job retains only its context until its final draining release.

`Context::pair_cursor` preflights the selected operation domain; the native cursor
retains its inputs. `PairCursor::next(capacity)` returns an independent immutable
DeviceResult batch. An empty ACTIVE batch is not EOF; only DONE establishes a
complete bag. Prior batches remain valid after further next calls, cancellation,
or dropping cursor/input/context wrappers. Capacity rejection before work leaves
ACTIVE and is retryable; consult info because failure after work is terminal.
Cancel is nonblocking and does not turn prior partial output into a complete bag.
Its info state may retain the committed ACTIVE snapshot until next observes
cancellation; do not spin waiting for state alone.
Cursor and Job handles remain thread-local, without Send/Sync promises.

`copy_selection` and `copy_pairs` export unsigned IDs with checked host budgets.
`borrow_rows_device` creates a separate RowDeviceLease with typed `*const u64`
left/right pointers; selection has a null right pointer. It uses the same unsafe
explicit-stream contract, blocking retryable release and guard-preserving failure
behavior as DeviceLease. The original Boolean/count view rejects row-ID results.
Each output owns its storage: batches/row leases retain context/library and their
consumer stream, without retaining any input after cursor/job drop.
Run `examples/consumers.rs` against
an installed SDK to exercise bounded cursor continuation and a submitted selection.

`LogicalPairing` names the actual left/right operands and retains aligned, indexed and singleton domains;
Point/Point and both Point/Region orientations use `dwithin_pairs`. `ScalarRadius`
retains binary64 bits and explicit validity. `Radius::PerPair` supplies one value
and validity byte per declared occurrence, including missing or duplicate maps.
Lengths, map bounds, validity bytes and singleton cardinality are always checked,
including zero-pair domains. Negative, NaN and infinite payloads are not rejected
at acquisition: strict NULL precedes negative-radius status13, CRS status12,
typed empties and the pinned numerical evaluator. Radius zero remains DWithin.

`dwithin_pair_cursor` supports scalar thresholds over a selected SQL-left range
and emits original logical left/right row IDs. A changed radius can reuse the
native index. Per-pair or unbound cursor thresholds remain unsupported. Explicit
pair submission still copies all host maps and thresholds before returning an
owned Job. Cursor batches use the existing row-pair and device-lease contracts.
Entry-point and capability checks do not grant qualification.
