# Raster array contract

This contract defines Python imagery axes, file-read allocation and dtype
conversion, residency, streams, completion and native memory obligations. It governs interface
changes; it does not certify a
codec, dtype or execution path. The [Python API reference](python-api.md)
and [memory layout reference](memory-layout.md) describe delivered behavior.
Python imagery uses CHW views, and non-overlap is a caller obligation.
Runtime support remains bounded by the selected codec
and operation.

## File-read allocation and completion

By default, allocating file reads return `cupy.ndarray` on the current CuPy
device. This includes allocating batch and iterator results;
collections retain their structure. Submission interfaces retain their
pending handles, whose allocated image results follow the same rule.
Interfaces requiring caller output continue to require it. Existing
Sentinel-2 per-band reads inherit the ordinary reader contract.

Only ordinary `DatasetReader.read()` has a host-only allocation exception:
when the native build lacks `cuda`, `out` is omitted, and no explicit
`context`, `stream` or device codec backend is requested, supported reads
return a completed `numpy.ndarray`. Explicit host backend selectors retain this
behavior. Recognized device requests retain typed missing-capability errors;
invalid selectors remain invalid arguments. CUDA-enabled builds keep their
device-first default. Batch, iterator, mask and submission allocation retain
the CuPy rule above.

Do not add a device selector, host-read convenience method or global setting.
Supplied output determines residency and retains exact identity. A NumPy
output requests a supported host path; a CUDA output requests a supported
device path. Host output is complete when an ordinary read returns. Host
paths do not require CuPy import or CUDA initialization. Keep CuPy lazily
loaded for paths that need it; this contract does not mandate another
allocator provider or a specific CUDA wheel dependency.

Missing CuPy, CUDA or native codec capability on a device request produces an
explicit error. Device allocation never falls back to NumPy or host
decode/upload. Preserve the distinction between invalid arguments, missing
capability and resource exhaustion. File allocation policy does not change array-computation
residency or add codec profiles, band-selection support or common-grid reads.

GPU work uses the current CuPy stream when the interface omits a stream;
existing explicit stream overrides remain authoritative. Capture the current
device and stream on the calling thread, including the default stream, and
preserve native context validation. Supplied device output must match the
execution context; do not introduce peer-device access or migration.

This selection rule also governs ordinary masks, point samples, affine work,
reprojection, orthorectification, pixel writes and mask writes. Explicit
execution arguments accept version-0 `__cuda_stream__()` returning
`(0, handle)`, integer handles, `.ptr` objects and legacy `ctypes.c_void_p`
handles. The protocol takes precedence over `.ptr`. Booleans, unsupported
versions, malformed protocol results and handles outside `uintptr_t` are
invalid. Execution values 0 and 1 name the legacy default stream; 2 names the
submitting thread's default stream. These values do not relax CAI metadata:
a producer tag of 0 remains invalid.

Resolving an explicit stream requires no CuPy dependency. Caller-buffer APIs
retain their existing CuPy-independent paths; APIs allocating CuPy output or
scratch retain that requirement.
Omission without CuPy's current-stream provider is a missing capability (2).
Native interfaces always receive the resolved handle. No other array
library supplies an implicit current stream.

Preparation selects a stream only when it accepts one. Prepared scalar
nvTIFF and JPEG2000 execution inherits that stream for `stream=None` and
accepts an explicit operation override. Context-only compute preparations
select per enqueue. Sessions and reusable resource-bound readers retain their
bound ordering; their methods expose no stream override. The
[Python stream inventory](python-api.md#cuda-streams) names these boundaries,
including synchronous I/O, allocation and completion.

Ordinary warp and write adapters establish CAI producer dependencies with
events. Ordinary read/mask composition joins producers where its route accepts
them; point sampling and advanced borrowed-array enqueues, including
orthorectification geometry and sampling, require readiness on
the selected stream unless they expose producer handoff. A different producer
tag is rejected there; the caller establishes readiness and publishes that
fact before submission. Consumers on another stream or host thread establish
their own dependency. In particular, a PTDS tag does not identify another
thread's stream.

Owners that can submit or drain from another thread use recorded completion
events or a stable managed stream. Capture PTDS dependencies on the submitting
thread before handoff. A managed stream waits for selected-stream work before
access and publishes a dependency back before an ordinary array returns.
Completion and failure draining retain buffers and stream owners until safe
release. This contract adds no graph-capture support.

An ordinary GPU read may return before device completion. Before returning,
establish ordering so subsequent work on the selected stream can consume the
result without a host wait. Internal worker streams must join that ordering;
merely scheduling a host worker is insufficient. Other consumer streams
require caller-established dependencies, as with CuPy arrays. Submission
handles keep their documented completion and error-observation methods.

Do not add an unconditional completion wait merely to return an array.
Host I/O, admission, SDK requirements and integrity/error observation may
still block. A path whose application-level decode errors cannot be exposed
through normal CUDA synchronization must observe those errors before
returning an ordinary array. Requesting a completed receipt is a completion
boundary, and receipts report actual waits and transfers. Do not add a new
pending-array wrapper or silently discard errors to avoid a wait.

Retain backing allocations, output, decoder state, streams and staging until
completion and failure draining, independently of reader closure or early
array destruction. Reuse existing native resource owners and whole-backing
budget accounting; a small view does not reduce its retained allocation.
Release retained execution resources after safe completion. Returning an
array does not permit immediate execution destruction or early pool reuse.

Point sampling takes device `(N,2)` coordinates and returns `(N,bands)` CuPy
values, retaining the band axis for scalar selection. It follows this stream,
completion and lifetime policy; its coordinate-array input and stored-sample
semantics are in the [point contract](dataset-metadata-contract.md#point-samples).

## Image axes

Interpret a rank-three Python image as `(bands, height, width)` (CHW),
regardless of its physical storage. Interpret stacked image batches as
`(requests, bands, height, width)` (NCHW) and temporal image stacks as
`(time, bands, height, width)` (TCHW). These conventions apply to ordinary
and advanced imagery interfaces, including read, write, compute, explicit
layout copy and allocation helpers. They do not require an interface that
accepts individual scenes to accept a stacked tensor.

Single-image band selection follows these rank rules:

| Selection | Result shape |
| --- | --- |
| All bands | `(C, H, W)`, including `(1, H, W)` for a single-band source |
| Integer band index | `(H, W)` |
| Ordered singleton sequence | `(1, H, W)` |
| Ordered sequence of M bands | `(M, H, W)` |

Preserve requested band order and repetitions. A stacked batch retains its
channel axis for integer selection: `(N, 1, H, W)`. A collection of separate
image results retains its collection structure and applies the single-image
rule to each element. Shape conventions do not add unsupported band-selection
capabilities.

Image-shaped constructor arguments and Python image-shape properties use HW
or CHW. An explicit singleton channel axis is meaningful; do not squeeze it
merely because its length is one. Spatial grid, tile and window sizes remain
HW or their existing named width/height fields. Per-pixel validity, status,
provenance, QA and score fields remain spatial fields; packed bitmaps and
workspaces retain their own representations. Coordinate arrays, lookup
tables and other non-image tensors retain their documented dimensions.

Do not infer HWC from shape, even when dimensions are equal. Python keywords
that select an axis presentation have no role in this contract. Physical
layout classifications and explicit packing allocators remain useful, but
their image arrays use the same logical axes.

## Storage and execution support

CHW and NCHW do not guarantee C-contiguous storage. An allocating reader may
expose codec-friendly storage through a strided view without moving pixels.
The result retains its backing owner. This freedom is part of the public
contract, not an undocumented property of a backend.

Caller-provided output defines the requested dimensions, dtype, residency
and strides. Return that same object on success, including asynchronous
completion. Do not replace it to obtain a preferred packing. Contiguous
output is subject to the selected route's execution support just like any
other output.

The descriptor domain uses positive, sample-aligned strides, including on
length-one axes, and a checked
accessible forward extent from the logical origin. It includes interior
crops, spatial steps, padding and CHW views over BIP, BIL or BSQ storage.
Descriptor validity does not imply support by every operation. A valid
layout outside a route's supported domain receives a typed capability
refusal. Keep that refusal distinct from malformed descriptors and resource
exhaustion, preserving the owning layer's error codes.

Preserve existing direct paths, accelerators and explicitly supported
conversion operations. Do not add implicit layout conversion or staging
solely to admit an otherwise unsupported layout, except for complete-image
writer input. CUDA writers accept positive sample-aligned source strides and
use native encoder descriptors or an admitted whole-image GPU packing buffer.
Their receipts report conversion, D2D bytes and managed device capacity.
Source strides never select output-file interleaving or creation defaults.
Complete GeoTIFF writes also support
[creation dtype conversion](raster-writing.md#geotiff-write-dtype).
A view's axis permutation is metadata, not a pixel conversion. Existing
operations that require intermediates retain their bounded accounting and truthful receipts.
There is no hidden host staging or backend retry to satisfy this contract.

## Native addressing and caller obligations

Native width, height, bands and named byte strides retain their meanings.
For Python CHW strides `(sC, sH, sW)`, map band stride to `sC`, row stride to
`sH` and pixel stride to `sW`. For sample size `S`, the address and minimum
forward extent are:

```text
address(c, h, w) = data + c*sC + h*sH + w*sW
extent = (C-1)*sC + (H-1)*sH + (W-1)*sW + S
```

Batch and time strides address successive images. Native records need no
field rearrangement merely to express Python CHW. Check arithmetic,
dimensions, dtype, writability, alignment and accessible extent; an interior
pointer does not inherit the allocation's full byte count as forward extent.
Preserve current-context validation and producer/completion ordering.

Writable samples must occupy disjoint byte ranges. Inputs and outputs, and
separate outputs including in-flight operations, must not overlap where the
operation forbids it. A violation is outside the supported contract and has
no guaranteed diagnostic or result. Preserve the supported read-only alias
domain; negative strides and zero-stride broadcast support are not implied.
Native unsafe borrowing contracts must state these obligations explicitly.
A safe Rust constructor that cannot guarantee non-overlap without runtime
alias validation must become `unsafe`, with the caller obligation in its
`# Safety` documentation; safe code must not acquire undefined behavior by
choosing overlapping strides.

Removing alias checks does not remove ownership, completion, resource or
internal scheduling guarantees. Retain arrays, backing allocations, streams
and foreign owners through completion and failure draining. Bounds checks,
codec integrity checks and checks that internal work assignments are correct
remain separate from caller-buffer alias validation.

## Read dtype conversion

Host TIFF and ordinary CUDA reads, batches, submissions and chips convert into
caller-selected native dtypes on their existing routes. The
[Python API reference](python-api.md) describes delivered routes.

Conversion changes sample storage without applying radiometric scale, offset,
normalization, color conversion or nodata remapping. Dataset `dtypes`,
`profile`, `nodata`, scales and offsets continue to describe the source.
The [dataset mask contract](dataset-mask-contract.md) owns validity independently
of converted values. The conversion domain does not widen codec admission.

### Output dtype and argument precedence

Ordinary `read()` accepts keyword-only `out_dtype=None`.
There is no second `dtype` argument. Accept dtype strings, NumPy scalar type
objects and NumPy dtype objects, normalized by one Python adapter. This includes
equivalent native-endian spellings such as `"u1"`, `"uint8"` and `np.uint8`.
No Rasterio import is required. Explicit `None` means omitted.

Normalize a supplied `out_dtype` before choosing the destination. A malformed
dtype spelling or object raises `TypeError`, even with supplied output.
After successful normalization, supplied output determines the destination
dtype; a different normalized `out_dtype` is ignored. An ignored recognized
dtype does not require an executable conversion to that dtype. This matches
Rasterio 1.4.4's precedence, including `out_dtype="float16"` with UInt8 output.

| `out` | `out_dtype` | Destination |
| --- | --- | --- |
| Omitted | Omitted or `None` | Selected source dtype |
| Omitted | Recognized admitted dtype | Allocate that dtype |
| Supplied | Omitted, `None` or any successfully normalized dtype | Exact supplied object and its dtype |
| Any | Malformed dtype | `TypeError`, before allocation, mutation or submission |

The [window contract](window-contract.md) owns sizing: `out` and `out_shape`
remain mutually exclusive, even when they agree. Combining an admitted
`out_dtype` with `out_shape` is valid. A dtype option changes neither rank
nor spatial extent. Existing argument validation order otherwise holds.
A fill-bearing read also returns the supplied object, unlike reference
paths that allocate a filled masked-array copy.

### Types and numerical rules

The conversion domain is the Cartesian product of these six native-endian
scalar types: 36 pairs, including identity conversions.

| Type | Integer range or floating representation |
| --- | --- |
| `uint8` | 0 through 255 |
| `uint16` | 0 through 65535 |
| `int16` | -32768 through 32767 |
| `int32` | -2147483648 through 2147483647 |
| `float32` | IEEE binary32 |
| `float64` | IEEE binary64 |

This domain describes conversion, not codec or sampler admission. Host TIFF
can supply all six types. Device decoders retain their source-profile checks;
every admitted source type can convert to any of the six destinations.
Requesting Float64 output does not enable Float64 decoding by a codec that
cannot decode it. The conversion kernels must implement all six types without
changing the separate imagery sampler's dtype domain.

Recognized scalar numeric types outside this domain, including Int8, UInt32,
Int64, UInt64, Float16 and complex types, receive `UNSUPPORTED` code 2 when
selected as the destination. Boolean, text, object, structured, datetime,
timedelta and subarray dtypes are invalid pixel destinations and raise
`TypeError`. Non-native-endian numeric destinations receive code 2; there is
no byte-order reinterpretation. These checks apply to the effective output
dtype, after supplied-output precedence. Unsupported source dtypes retain
the source owner's capability refusal.

Dtype admission also runs for identity and empty reads. An admitted empty
allocation retains its selected dtype and the window contract's empty shape.

Numeric conversion uses these rules on host and CUDA:

| Conversion | Result |
| --- | --- |
| Same dtype | Preserve sample bits, including floating signed zero and NaN payloads, when no sampling or fill changes the sample |
| Integer to integer | Clamp to the destination range; never wrap |
| Finite float to integer | Round to nearest integer, exact half ties away from zero, and clamp to destination range |
| NaN to integer | Zero; validity is unchanged |
| Positive/negative infinity to integer | Destination maximum/minimum, respectively; unsigned minimum is zero |
| Integer to Float32 | Nearest representable binary32, ties to even |
| Integer to Float64, Float32 to Float64 | Exact finite value; preserve signed zero and infinity signs |
| Float64 to Float32 | Finite magnitude greater than the largest finite binary32 becomes signed infinity; otherwise nearest binary32, ties to even, with underflow through subnormals to signed zero |
| Floating NaN to another floating dtype | NaN; no payload preservation requirement across widths |

Float-to-integer rounding is a mathematical rule on the represented input,
not a low-precision `x + 0.5` recipe. Check nonfinite values and range before
any integer cast. The [reference probe](../scripts/probe_dtype_conversion.py)
uses exact rational arithmetic to check this rule at half-integer boundaries.

GDAL 3.8.4 has reference defects in float-to-integer conversion. Float32
NaN to Int32 can enter a C++ cast without a NaN guard and produce the
platform's minimum Int32. The vectorized Float32-to-Int16 SIMD clamp also
lacks a NaN guard and can produce -32768, while scalar conversion produces
zero. Adding half a unit before casting can lose
precision: values immediately below half a unit can round upward, and odd
Float32 integers in `[2^23, 2^24)` can increase in magnitude. For example,
`0.4999999701976776` must convert to zero, and `8388609.0` to `8388609`.
Scalar and vectorized conversion can also disagree.

Classify every reference integer observation against the independent exact
model. An agreement compares exactly. Accept a mismatch as a reference defect
only for the missing Float32-to-Int32 NaN guard, Float32 NaN-to-Int16
with observed -32768 and independently expected zero, or a proven inexact
half-unit addition; retain both the observed result and the model's expected result.
Every other mismatch fails the probe and requires investigation. Never
promote a mismatching reference observation into an expected cuGeo value.
The probe retains these observations without requiring shape-dependent
results, low-precision rounding recipes or unsafe casts in cuGeo.

Pure storage conversion compares finite floating values exactly under the
rules above, including GDAL's Float32 overflow threshold. Compare floating
NaN classification and signed zeros/infinities where specified; do not
require cross-width NaN payloads. Computed sampling values retain the sampler's declared tolerances.

### Sampling, overviews and validity

Source selection and sampling precede output conversion:

```text
source image and overview selection -> native decode
    -> source validity and admitted sampling -> source-typed sample
    -> numeric conversion -> caller output
```

The overview owner selects the source grid from the request's geometry and
policy, independently of destination dtype. Stored overviews and JPEG2000
discard levels retain their own sample values and mapping. An exact selected-
resolution decode does not execute a sampler merely because conversion is
requested. Receipts distinguish those operations.

Nearest converts the selected stored value. Bilinear retains the
[pixel contract](pixel-contract.md)'s arithmetic, contributor validity and
source-type rounding before conversion. In particular, converting an integer
source read to Float32 does not recover fractions already rounded by the
source-typed sampler. GDAL 3.8.4's UInt16 `[0,1]` two-row ramp enlarged to
four columns and read as Float64 yields `[0,0,1,1]`; the Float32-source ramp
yields `[0,0.25,0.75,1]`. Source bilinear ties-to-even and final storage
conversion's ties-away rule have different owners. This contract changes
neither generic warp/reprojection sampling nor its documented reference
differences, and claims no wider RasterIO reduction-filter equivalence.

Resolve nodata and masks in the source domain before conversion. Saturation,
rounding, NaN-to-zero or fill equality must never create or remove validity.
Separate mask reads remain UInt8 and have no `out_dtype` argument. Band
selection preserves order and duplicates; it cannot borrow another band's
validity merely because converted values collide. Metadata remains source
metadata even when its nodata value cannot be represented in the output.

### Fill conversion

Explicit `fill_value` uses the same native numerical rules for bounded and
boundless reads. Convert the scalar directly to the effective destination
dtype, without first narrowing it to the source dtype. Accept Python and
NumPy real integer/floating scalars, excluding booleans; strings, complex
values, arrays and other objects raise `TypeError`. The native scalar carrier
is binary64. Normalize accepted scalars to that carrier before conversion;
all six source types' integer values are exact there. A Python integer that
overflows the carrier raises `OverflowError` before mutation. Wider NumPy
floating types outside the six-type domain receive code 2; arbitrary-precision
fill arithmetic is outside this interface.

For UInt8 output, explicit fills of 300, -1, 1.5, NaN and positive infinity
become 255, 0, 2, 0 and 255 respectively. For Float32 output, 0.1 rounds to
the nearest binary32 value; exact representability is not required. Fill
conversion is deterministic and does not depend on NumPy's installed cast
behavior. A lossy fill conversion does not emit a warning or change validity.

The [dataset mask contract](dataset-mask-contract.md#windows-resampling-and-fill)
owns which samples receive fill and the admission of mask sources.

Omitted or `None` fill retains the source owner's effective nodata/default-
fill interpretation, then converts that value to the destination dtype.
An absent or ineffective source nodata declaration uses zero. Do not
reinterpret a declaration in destination units or introduce validity by
comparing converted pixels with the converted fill. Source-invalid and
valid samples may legitimately become equal after conversion.

This explicit-fill rule intentionally differs from Rasterio 1.4.4. Its
bounded path uses NumPy masked-array filling, which with NumPy 2.2.6 truncates
fractions and rejects out-of-range, NaN and infinite fills for integer output.
Its boundless VRT path uses GDAL conversion. cuGeo selects one destination
conversion rule for both paths. The reference probe retains those
different observations; implementation tests check cuGeo's declared rule
against an independent numeric model, rather than claiming Rasterio fill
parity. The mask contract's source-exact fill subset remains valid within
this broader conversion domain.

### Native ownership and execution

One native sample-conversion owner supplies host scalar conversion and CUDA
conversion, parameterized by explicit source and destination sample types.
Use the existing six-type `NativeSampleType` and native raster descriptors;
do not widen the three-type generic imagery ABI merely to present a converted
read. Python owns dtype spelling and array presentation, never pixel casting.
Rust/C/C++ callers reach the same native read conversion and status rules.
Any changed signature, descriptor, mirror or generated pin changes together.

Place conversion in the read output/scatter stage. An initial implementation
may use a bounded, explicit source-typed intermediate, then run the shared
converter. Fusing decode, scatter or sampling with conversion is permitted
only when it preserves the source-typed sampling result and numerical rules.
Identity conversions retain existing direct paths. Conversion does not force
a full-image intermediate where existing decode works in bounded tiles.

Conversion inherits this contract's allocation, stream ordering, output identity,
resource retention and failure-draining obligations. Pending completion includes
conversion as well as decode. Conversion may scatter into admitted destination
strides; it does not admit an unsupported codec, method or source layout.

Admission counts source decode storage, conversion intermediates, destination
storage and overlapping live work under the existing whole-backing budgets.
A smaller destination dtype does not shrink codec decode memory. Receipts use
destination item size for output bytes, source sizes for decode, and actual
scratch, allocations, copies, transfers and waits. Requested accounting stays
distinct from foreign allocator quantities the library cannot measure.

Preflight malformed arguments fail before mutation or submission. Missing
conversion/codec capability uses `UNSUPPORTED` code 2, insufficient resource
capacity uses `RESOURCE_LIMIT` code 8, short caller storage uses
`BUFFER_ERROR` code 3, corrupt admitted source data uses
`IO_ERROR` code 4, and missing CUDA support uses `CUDA_UNAVAILABLE` code 5.
Runtime device failures retain code 6. A failure after enqueue can partially
modify output and must drain; conversion adds no rollback or atomic-batch
guarantee. Python preserves native status codes.

### Batch and submission coverage

The following dtype additions preserve existing shapes, method/geometry
admission, collection structures and completion methods.

| Surface | Required dtype behavior |
| --- | --- |
| `read` | Scalar interface above, on admitted host TIFF and device TIFF/JPEG2000 routes, including SAFE band readers |
| `read_many` with requests | One optional `out_dtype` applies to allocated outputs; supplied individual outputs retain their own dtypes, and a stacked output has its single dtype |
| `plan_reads` and `read_many(plan)` | Plan records effective source/destination types and their memory requirements; execution cannot change a frozen destination dtype |
| `submit`, `submit_many` | Same output precedence; existing pending handle, busy result and error-observation methods cover conversion completion |
| `iter_chips` | Optional `out_dtype` controls allocated chip storage; batches retain independent backing, edge traversal and accounting/lifetime rules |

A planned read with a conflicting execution `out_dtype` is `ValueError`;
omitted or matching dtype is accepted. Unlike an unplanned supplied output,
a plan is an immutable execution specification. Do not silently rebuild it.
At plan construction, supplied output takes precedence as above. A sequence
of unplanned outputs may have different admitted destination types; allocating
heterogeneous source requests with omitted `out_dtype` retains each source
dtype. No implicit common-type promotion or per-request dtype sequence is
introduced. Existing route limits still determine whether such a batch is
executable.

Low-level scalar codec-specific decode APIs, GDS tile reads, writers,
generic array compute and prepared affine/orthorectification interfaces keep
their existing contracts. They supply native samples to ordinary reads but
gain no `out_dtype` argument through this design. Complex imagery, additional
integer widths, Float16, byte swapping, calibrated reads and broader sampler
methods are outside this conversion domain.

Reference observations, defect checks and implementation validation belong to the
[qualification contract](qualification-contract.md#read-conversion-evidence).
