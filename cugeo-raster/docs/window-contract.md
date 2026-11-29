<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Window and ordinary read geometry contract

This engineering contract defines required window behavior and the native
ownership needed to implement it. It establishes no installed support or
qualification and is outside the published-page selection in
[the Sphinx configuration](conf.py). The installed Window represents real
offsets and nonnegative lengths. Shared native normalization clips and sizes
geometry. Host TIFF executes bounded fractional/clipped sampling and integer
boundless nearest into caller NumPy output. Direct CUDA JPEG2000 executes the
same scalar geometry with device scratch; CUDA TIFF retains integer scope.
The [Python API reference](python-api.md#bands-windows-output-shape-and-resampling)
describes that delivered behavior.

## Reference and ownership

Rasterio 1.4.4 defines Python window values, utilities and read arguments:
its [released window source](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/windows.py)
and [read source](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_io.pyx)
are the API reference. GDAL 3.8.4 defines raster pixels. Neither is a runtime
dependency or fallback. The [pixel contract](pixel-contract.md) owns source
coordinates and sampling validity; the [memory contract](memory-layout.md)
owns native stride and buffer addressing.
Python transform objects and coefficient admission belong to the common Affine
adapter; window helpers consume that adapter rather than defining a transform
type or a second coefficient validator.

| Concern | Authority |
| --- | --- |
| Band indexes, order/repetition, HW/CHW ranks, allocation residency, streams, completion, output identity and storage admission | [Array contract](array-contract.md) |
| Window evaluation, spatial sizes, out/out_shape conflicts, clipping, boundless geometry and fill argument applicability | This contract |
| Output dtype selection, conversion order and fill representability | Read-time dtype contract |
| Source masks, nodata precedence, masked return representation and validity of fill pixels | Dataset mask contract |
| TIFF overview association and automatic level selection | TIFF overview selection contract |
| Python transform type and native coefficient conversion | Affine contract |
| Public exception types and inheritance | Common errors contract |

These are concern boundaries, not claims that the corresponding capabilities
are delivered. Until a mask or conversion combination is implemented it receives
a capability refusal, never a fabricated all-valid mask or NumPy conversion.

## Python value and interchange

`cugeo.raster.windows.Window` is the sole cuGeo Python window class. Its frozen,
hashable fields and positional/keyword constructor are
`(col_off, row_off, width, height)`. Offsets may be negative or fractional;
lengths may be zero or fractional and negative lengths raise ValueError.
Numeric values are real Python/NumPy scalars. Integers retain their values;
no constructor rounding is performed. Nonfinite real values can be represented,
as in Rasterio; executing or geometrically evaluating them raises ValueError
before allocation, integer conversion or native dispatch. Complex values,
strings, None and arrays are TypeError inputs. No x/y keyword or property,
flat iteration or second public Python window class is part of this required
interface. The col_off/row_off fields are the coordinate fields; Window has no x/y
aliases or implicit iteration. Positional construction uses column before row.

For scalar and advanced calls alike, a window is integer-equivalent when all
four encoded real fields are finite and integral-valued. Python/NumPy integers
and integral floats use exact checked integer conversion and retain integer
admission regardless of scalar type. Large exact integers never pass through
binary64 to reach an integer path. If any field is nonintegral, the request
retains binary64 fractional geometry without integer rounding or truncation.
Geometry class depends on field values, not Python class names. Thus an
in-bounds `Window(0.0,0.0,8.0,8.0)` retains existing integer bilinear reduction
admission, and `Window(-1.0,0,3,3)` with boundless=True and nearest resampling
is integer boundless geometry.

A boundary accepts this class and an external object with all four named
real scalar fields col_off, row_off, width, height, copied once into the cuGeo
value. This permits Rasterio Window without importing Rasterio. Missing fields
or nonnumeric values raise TypeError; negative lengths raise ValueError.
Object stringification, iterable flattening and partial attribute matching
are not interchange mechanisms.

Ordinary read and dataset window utilities additionally accept a two-item
row/column pair, `((row_start, row_stop), (col_start, col_stop))`, with each
inner item a two-endpoint tuple/list or slice. An unsupported outer form,
including a flat `(x, y, width, height)` sequence, raises TypeError; callers
construct Window explicitly. Once the outer two-item pair is admitted,
malformed inner structure such as `((0,2),(0,3,4))` raises WindowError through
from_slices. Invalid numeric endpoint types raise TypeError. These stages do
not depend on the exception classes' inheritance. Advanced read requests
accept Window or the named-field external object, not a second tuple
interpretation. Update every tracked Python caller, annotation and example
directly.

## Helpers

The required utility surface includes Window.from_slices, flatten, todict,
toranges, toslices, crop, round_offsets and round_lengths. `cugeo.raster.windows`
exports Window plus crop, transform and bounds; DatasetReader
provides window_transform and window_bounds wrappers. The metadata helpers
evaluate pair forms with height=0 and width=0, including the dataset wrappers;
they do not substitute image dimensions. Module bounds accepts explicit
height and width arguments, both defaulting to zero. General unions,
intersections, subdivision, get_data_window and world-bounds-to-window
inversion are outside this surface. Missing helpers are absent, not stubs
that imply execution support.

from_slices follows the reference's evaluation, including its treatment of
slice steps: steps do not select strided samples. None starts are zero;
None stops require the respective dataset dimension. With boundless=False,
negative endpoints add that dimension once; missing dimensions raise a
cuGeo WindowError. With boundless=True, negative
endpoints stay literal. Length is max(stop-start, 0). There is no implicit
crop and no Python slice.indices clamping. Malformed inner pair/slice structure
and missing sizes raise WindowError; invalid numeric endpoint types raise
TypeError and nonfinite evaluation raises ValueError. The Python exception
contract owns its public module and inheritance; this contract owns when it
is raised.
Finite real endpoints and dimensions are required by cuGeo geometry evaluation.

flatten returns (col_off, row_off, width, height); toranges and toslices
are row-first. todict returns the four named fields in constructor order.
crop takes height, width, as does the module-level crop after its window
argument. toslices clamps negative endpoints to zero, floors starts
and ceils stops. crop clamps each endpoint independently to [0, extent] and
returns nonnegative lengths, including zero. round_offsets uses
floor(offset+0.1), leaving lengths unchanged. round_lengths uses
floor(length+0.5), leaving offsets unchanged. These utility rounding rules
are never substituted for fractional read geometry.

window_transform is T * translation(col_off,row_off), including shear and
rotation; it does not scale for out_shape or clip the window. With endpoints
c0,c1,r0,r1, window_bounds returns the transformed (c0,r1) and (c1,r0)
coordinates as (left,bottom,right,top), matching the pinned helper. It is
not the envelope of all four corners on a rotated grid. Returned transforms
use the canonical affine type. These metadata utilities do not require an
executable decode profile.

For `T = Affine(2, 1, 10, -1, -3, 20)` and `Window(1, 2, 3, 4)`, the
window transform is `Affine(2, 1, 14, -1, -3, 13)`: its origin is
`T(1,2) = (14,13)`. The two bounds corners are `T(1,6) = (18,1)` and
`T(4,2) = (20,10)`, giving `(18,1,20,10)`. The four-corner envelope would
instead be `(14,-2,24,13)` and is not this helper's result. The installed
metadata helpers implement these examples without pixel execution.

## Scalar read geometry

Ordinary scalar `read` takes keyword-only
`boundless: bool = False` and `fill_value = None`. The fill value accepts a
real scalar or None under the dtype owner's representability rules. These
controls apply to ordinary scalar reads.

A requested window names pixel-corner coordinates in the explicitly selected
image (`image=0` by default). Explicit image selection retains that image's
own dimensions and transform. Let the requested endpoints be
`c0, c1 = col_off, col_off+width` and `r0, r1 = row_off, row_off+height`.
For a bounded read, clamp both column endpoints to `[0,image_width]` and
both row endpoints to `[0,image_height]`. Their differences define the
effective, clipped footprint. For a boundless read, the effective footprint
equals the requested one; its intersection with the image is source coverage.

The effective footprint determines the destination map in selected-image
coordinates. A codec-resolution adapter maps that footprint and map into the
actual sampling grid. The adapter records the grid origin, dimensions and
scale; it cannot reinterpret the request as codec-grid pixels or confuse
another TIFF page with an overview. TIFF overview association and automatic
selection belong to their separate owner; this contract adds no new TIFF
automatic overview selector.

Validate out versus out_shape before execution: when both are non-None,
raise ValueError even when their dimensions agree. With out alone, its
spatial dimensions are the requested output resolution, independent of
source window size. Preserve its object identity and authoritative strides;
no replacement or implicit repacking is introduced. With out_shape alone,
validate band/rank under the array contract and use its H,W dimensions.
With neither, derive H,W by floor(effective length+0.5). No output buffer is
allocated solely to find that a request is unsupported.

JPEG2000 `OverviewPolicy.AUTO` evaluates the existing selection policy on
the effective footprint's width and height in the explicitly selected-image,
full-resolution pixel frame, using the actual destination W,H. Bounded
clipping or preservation of the boundless footprint precedes selection;
codec-grid conversion and bilinear admission follow it. Fractional spans
remain fractional; neither rounded spans nor decode-ROI dimensions replace
them. Extend the existing selector owner to consume these spans, keeping its
threshold and resolution ladder. This supports existing JPEG2000 AUTO for
the required scalar requests without adding a second selector.

Explicit `discard_levels` remains admitted with its existing integer/type,
range and `overview_policy="base"` conflict rules. After automatic or explicit
selection, apply the exact selected-grid mapping and the same bilinear
admission test. A request cannot select another resolution level merely to
pass that test. An allocating empty result follows the empty-result rule
below without a nonempty decode or sampling plan.

For positive effective width `w`, height `h`, origin `(ce,re)` and positive
output `W,H`, destination center `(j+0.5,i+0.5)` maps to:

```text
source_x = ce + (j+0.5)*w/W
source_y = re + (i+0.5)*h/H
native destination-to-source = [ce, w/W, 0, re, 0, h/H]
```

Nearest selects `(floor(source_y),floor(source_x))`. A decoder receives a
checked integer ROI enclosing the contributing samples, including bilinear
halos. Rounding that ROI never rounds the fractional map. Subtracting its
origin produces scratch-local coordinates; tile alignment and ROI edges
never become physical dataset boundaries. The
[pixel contract](pixel-contract.md#validity-and-boundaries) owns bilinear
contributors, edge normalization, nodata and numeric conversion. Its point
sampler is not a general GDAL RasterIO downsampling filter.

For a 5-column by 4-row image, `Window(-2,-1,4,3)` clips to
`Window(0,0,2,2)`. With default bounded output, centers `(0.5,0.5)` through
`(1.5,1.5)` select the upper-left 2-by-2 pixels. With integer boundless
nearest and default output `(H,W)=(3,4)`, output `(row=1,col=2)` maps to
`(0.5,0.5)`; the first row and first two columns receive fill.

For `Window(0.75,0.25,2.5,2.5)` and output `(H,W)=(2,3)`, column centers
map to `7/6, 2, 17/6` and row centers to `7/8, 17/8`. Nearest therefore
selects columns `1,2,2` and rows `0,2`. On the analytic source
`value(row,col)=5*row+col`, the result is `[[1,2,2],[11,12,12]]`.
This map reduces the row axis and does not enter the new bilinear class below.

For JPEG2000 discard divisor `D`, full reference-grid origin `O` and selected
resolution origin `Os`, a selected-image coordinate `s` maps to
`(O+s)/D-Os`. The origin terms matter: with `O=3`, `Os=2`, `D=2`, the
map `s=2*x` becomes `x-0.5`, not `x`. A zero-origin width 101 grid at
discard level one has width 51, so its coordinate scale is still `1/2`, not
`51/101`. The existing
[JPEG2000 affine planner](../src/jpeg2000_affine.rs) exercises both cases.

For boundless reads, source coverage determines fill placement on this same
map. fill_value applies to uncovered pixels when boundless=True; None,
including omission, selects source nodata where present, otherwise zero.
Bounded reads do not pad. Explicit bounded fill replaces source-invalid samples
according to resolved per-band validity in the
[dataset mask contract](dataset-mask-contract.md#windows-resampling-and-fill).
Scalar routes return `Unsupported` (code 2) before output writes when that
composition is unavailable. Ordinary unmasked reads without explicit fill
retain their existing admission. A valid
source sample equal to the fill remains valid. The dtype owner decides fill
conversion and representability. This contract introduces no mask type or
numeric conversion policy.

## Required scalar execution and current gaps

Value and utility admission does not establish pixel execution support.
Host TIFF implements bounded fractional/clipped nearest and non-reducing
bilinear, plus integer boundless nearest. Its native operation preserves the
fractional map and computes a separate checked storage ROI. Direct CUDA
JPEG2000 maps that footprint into the selected grid before admission and
decodes the integer ROI into device scratch for shared sampling. CUDA TIFF uses
the same composition with its admitted base-IFD profiles and native integer ROI
decode. Decoder ROI edges do not replace physical image edges.

Implementation completion requires scalar ordinary `read` on
all three routes: host TIFF, CUDA TIFF and CUDA JPEG2000. Each route must
support clipped/fractional bounded nearest, the qualified bounded bilinear
class below, and integer boundless nearest, including wholly outside windows.
These requirements use existing admitted codec source profiles, source dtypes
and output storage; they add no codec profile, dtype conversion, arbitrary
layout conversion or host JPEG2000 route. Host output is synchronous; device
stream and completion behavior follows the array contract.

For a newly admitted fractional or clipped bilinear request, let `ws,hs` be
the effective footprint's spans in the actual selected sampling grid.
Admission requires `ws/W <= 1` and `hs/H <= 1`: neither axis reduces that
grid. Apply this test after clipping and codec-resolution mapping, before
subtracting the decode ROI origin. It uses neither the original uncut span
nor the padded decode dimensions. Existing source/dtype admission and
independent sampling qualification are additional requirements. New bilinear
reductions are a missing capability, including mixed enlargement/reduction.

For example, an effective span `(w,h)=(3,2)` in the base grid with output
`(H,W)=(4,6)` has ratios `(1/2,1/2)` and enters the new class. With output
`(4,2)`, its column ratio is `3/2`, so it is unsupported as a new bilinear
request. Codec-selected spans, rather than base-grid spans, decide the test
when an admitted resolution adapter is used.

Already-admitted in-bounds integer bilinear reads and reductions retain their
current admission and documented point-sampling pixel contract. The new
test cannot revoke those paths or force integer requests through binary64.
No new Rasterio RasterIO-filter parity claim applies to them. A wider
GDAL-equivalent reduction filter is not required to complete this feature.

With neither out nor out_shape, a derived zero spatial dimension produces an
empty HW/CHW array, for both bounded reads and admitted integer boundless
nearest reads. It requires no decode, sampling or nonempty native descriptor.
An explicit out_shape with a nonpositive spatial dimension raises ValueError;
a supplied empty out also raises ValueError under the nonempty buffer
contract. This retains cuGeo's output-size restriction; Rasterio also accepts
explicit zero-size output, which is outside this compatibility subset.
A zero-length effective window resampled into an explicit nonempty
output raises Unsupported, including the reference's zero-width RasterIO
behavior; it is never represented as a singular warp. Native APIs that require
nonempty views continue to require them.

CUDA TIFF composed sampling is a current gap, required by this contract.
Existing TIFF CUDA integer ROI and JPEG2000 direct native/selected-resolution
paths remain available. Fractional boundless and boundless bilinear are
excluded. A missing optimized strategy uses a generic CUDA strategy where
the operation/profile is implemented; no CPU fallback or alternate-codec
retry is introduced.

read_many, submit, submit_many, plan_reads, low-level integer codec methods
and chips do not gain fractional, clipped or boundless execution. Their
existing in-bounds integer scope remains; integer-equivalent Window fields
use the same value-based rule and exact checked conversion as scalar calls.
A represented but unexecuted request raises Unsupported, not InvalidArgument.
Chip traversal, overlap, ordering, NCHW presentation and completion lifetimes
retain their own contracts.

## Native geometry and sampling authority

Rust must own one read-geometry normalization operation shared by Rust, C,
C++ and Python across host TIFF, CUDA TIFF and CUDA JPEG2000. Its request
retains exact integer geometry or binary64 fractional geometry under the
shared integer-equivalence rule, selected image, optional destination H,W,
boundless and resolved fill according to the dtype and validity owners.
Its result retains requested and effective footprints, output dimensions,
destination-to-source map, physical coverage, selected-grid mapping and
checked integer decode ROI with
its origin and required halo. These are required meanings, not existing
request/result symbol names. Validate finite endpoints, checked size
arithmetic and the existing exact-f64 coordinate envelope on sampling paths.
Keep direct integer requests in checked integer arithmetic; the floating
coordinate envelope is not a new restriction on integer decode.

The existing unsigned native io::Window, PixelWindow and codec ROI records
continue to describe checked nonempty storage extents. They are not widened
to carry Python value semantics. The operation request/result is a distinct
meaning, not a competing Python Window. Read normalization extends the
existing window helpers; Python does not duplicate clipping or output-size
policy per codec. Python-only slice interpretation precedes native geometry.

Reuse [AffinePlan](../src/warp.rs) for sampling geometry and host execution
and [cuda::Prepared](../src/cuda/affine.rs) for device sampling. Extract the
reusable decode-to-sampling coordination from
[JPEG2000 composition](../src/jpeg2000_affine.rs), including ROI localization,
scratch admission and completion/failure ownership, into the common native
owner. TIFF adapters consume that owner; they do not copy JPEG2000 orchestration
or add Python sampling policy. Codec-specific decode, resolution facts and
source admission stay with the codec owners. Direct integer strategies remain
beside composed strategies under the shared authority.

New device composition may decode to bounded device scratch and sample into
the admitted caller output. Scratch budgets include whole retained backing
allocations, halos and status storage. A wholly uncovered integer boundless
read can fill output without creating a nonempty decoder ROI. Keep the
original physical boundary and interpolation choice when localizing a crop;
a one-row decode ROI is not proof that the whole source has one row.

Decode and sampling use explicit native streams in the captured context;
dependencies must order every producer before its consumer. Retain output,
scratch, codec leases, prepared plans and completion events until completion
or safe failure draining. Failure after submission must drain the owned
chain before cleanup or reuse. Reuse existing fallible-close behavior;
do not introduce an unconditional device-wide wait. The array contract owns
ordinary current-stream capture and return ordering.

Receipts report actual backend, sampling execution, requested/effective and
selected-grid geometry, decode ROI, scratch, transfers and waits, with unknown
foreign facts left unknown. Recording geometry does not require a new
per-query resource-attribution system. This contract adds no atomic output
preservation on failure or deterministic scheduling guarantee.

## Error ownership

Malformed native geometry is InvalidArgument. Python rejects unsupported
outer window forms and invalid numeric endpoint types with TypeError.
Once a two-item row/column input is admitted, malformed inner pair/slice
structure or missing required sizes raises WindowError. Negative Window
lengths and nonfinite geometry evaluation raise ValueError. These Python
stages do not require native dispatch. A valid unimplemented execution is
Unsupported/UnsupportedError (missing capability). Checked output/scratch
capacity failure is ResourceLimit/native code 8. Decode failures retain their I/O
or codec category. No caller classifies diagnostic text. Native request/result
records have strict ABI-size/reserved checks and every mirror and generated
pin changes with the interface.

## Qualification boundary

Python API observations use Rasterio 1.4.4 linked to GDAL 3.8.4; record both
versions. Window representation, slice evaluation, rounding, rotated bounds,
clipping, nearest coordinates, output sizing and argument conflicts can be
checked independently of a CUDA product build. Those observations establish
reference behavior, not cuGeo implementation or device qualification.

The common sampler requires one independent qualification against GDAL 3.8.4
pixels and analytic geometry for the newly admitted class, using the pixel
contract's validity encoding: any-band nodata and source invalidity form a
shared union encoded as GDAL source alpha where applicable. This retains
the existing mapped-pixel validity and contributor rules. Rasterio 1.4.4 is
the API/argument oracle; it establishes no bit-for-bit read-mask or
RasterIO-filter equivalence. Pure nodata/mask presentation belongs to the
mask owner.

Resized boundless Rasterio reads can assign a different outside footprint.
For a one-column source `[10,20,30]`, window `(0,1,1,5)`, output `(3,1)` and
fill 99, Rasterio returns `[20,30,99]`; the required map and GDAL Warp return
`[20,99,99]`. The middle y center is 3.5, outside height 3. Preserve this
ordinary-read observation separately; it does not replace geometric coverage
with Rasterio's buffer clipping convention.

Qualification distinguishes fractional origins, each clipping edge,
enlargement and unit scale, physical boundaries, nonzero-weight halos,
one-row/one-column sources and existing nodata rules.
Nearest comparisons preserve native values exactly;
bilinear comparisons declare dtype-specific numeric bounds and rounding
expectations rather than assuming RasterIO and warp filters agree. Existing
integer reductions remain covered by their existing pixel contract and tests.

Each codec needs focused integration evidence that its selected-grid map,
decoded halo, scratch origin and physical coverage feed that same sampler.
CUDA integration additionally establishes explicit-stream ordering, retained
owners, early close and partial-failure cleanup. It does not duplicate the
whole sampling matrix for each codec. Reusing a host sampler's fingerprints
alone is not an independent pixel oracle; the
[existing affine matrix](../tests/affine_matrix/README.md) states that
distinction. The new class remains unqualified until these comparisons run.

## Source owners and callers

This inventory names existing owners and consumers. `ReadGeometryRequest`,
`ReadGeometry` and `normalize_read_geometry` in `src/window.rs` provide the
common scalar normalization records and operation. The C ABI, C++ wrappers and
ctypes mirrors expose that operation; `cugeo.raster.windows` owns the Python
value and utilities. Host TIFF, CUDA TIFF and direct CUDA JPEG2000 consume these
records for scalar sampling. Array presentation and common Affine/error adapters
retain their separate contracts.

| Boundary | Existing owners and callers | Responsibility for the required contract |
| --- | --- | --- |
| Python value and advanced requests | [Window](../cugeo/raster/windows.py), [ReadRequest](../cugeo/raster/_core.py), [request conversion](../cugeo/raster/_operations/read_requests.py) | Normalize external fields once; keep checked integer conversion for advanced calls |
| Ordinary scalar reads | [DatasetReader](../cugeo/raster/io/_reader.py), [presentation](../cugeo/raster/io/_presentation.py), [CUDA routes](../cugeo/raster/io/_reader_cuda.py) | Introduce out/out_shape exclusivity in host/CUDA preflight; add scalar boundless/fill_value parameters, annotations and forwarding; delegate geometry and preserve source coverage/output identity |
| Python codec and batch consumers | [TIFF source bindings](../cugeo/raster/_operations/io.py), [JPEG2000 bindings](../cugeo/raster/io/jpeg2000.py), [prepared JPEG2000](../cugeo/raster/io/_jpeg2000_prepared.py), [nvTIFF bindings](../cugeo/raster/io/nvtiff.py), [nvTIFF request conversion](../cugeo/raster/io/_nvtiff_convert.py), [GDS binding](../cugeo/raster/io/gds.py), [chips](../cugeo/raster/io/_chips.py) | Replace Python Window field/tuple consumers directly without widening batch, submit, plan or traversal scope |
| Python shared types and exports | [ordinary types and receipts](../cugeo/raster/io/_types.py), [root exports](../cugeo/raster/__init__.py), [I/O exports](../cugeo/raster/io/__init__.py), [facade](../cugeo/raster/_facade.py), [advanced exports](../cugeo/raster/lowlevel.py) | Expose Window through the windows module; consume the common Affine/error adapters; extend geometry receipts without duplicating value classes |
| Native windows and public API | [pixel-window helpers](../src/window.rs), [unsigned I/O Window](../src/io/values.rs), [Dataset](../src/io/mod.rs), [crate exports](../src/lib.rs) | Own common normalization and checked footprints; preserve nonempty integer storage records and direct paths |
| Shared sampling | [scalar admission](../src/io/sampling.rs), [AffinePlan and host sampler](../src/warp.rs), [decode/sampling composition](../src/decode_sampling.rs), [CUDA prepared sampling](../src/cuda/affine.rs), [CUDA kernel](../kernels/cuda/warp.cu) | Preserve the full coordinate map and physical coverage independently of decoded storage; retain halo, completion and allocation owners |
| Portable TIFF | [source planning](../src/tiff/source_plan.rs), [source reads](../src/tiff/source_read.rs), [decode](../src/tiff/decode.rs), [batch planning](../src/read_batch/planning.rs) | Decode checked integer storage ROIs and compose host sampling without adding scalar geometry to the batch API |
| CUDA TIFF | [nvTIFF preparation](../src/nvtiff/prepared.rs), [admission](../src/nvtiff/validate.rs), [decode](../src/nvtiff/decode.rs), [device preparation](../src/device_read/preparation.rs), [execution](../src/device_read/execution.rs), [codec bridge](../kernels/io/nvtiff.cpp), [enqueue adapter](../kernels/io/nvtiff/enqueue.hpp) | Preserve admitted TIFF profiles and integer ROI strategies; connect decode to common device composition |
| CUDA JPEG2000 | [AUTO selector](../cugeo/raster/io/_presentation.py), [selector caller](../cugeo/raster/io/_reader_cuda.py), [affine composition](../src/jpeg2000_affine.rs), [selection and resolution](../src/jpeg2000_prepared.rs), [source](../src/jpeg2000/source.rs), [codec bridge](../kernels/io/nvjpeg2k.cpp) | Extend the existing AUTO owner to effective fractional spans before codec-grid conversion; supply codec-grid mapping and decode; extract reusable composition rather than copy it into TIFF |
| C ABI and Python mirrors | [public header](../include/cugeo/raster/raster.h), [Rust records](../src/ffi/descriptors.rs), [dataset adapters](../src/ffi/io/dataset.rs), [JPEG2000 affine ABI](../src/ffi/codecs/jpeg2000_affine.rs), [nvTIFF ABI](../src/ffi/codecs/nvtiff.rs), [ctypes records](../cugeo/raster/_ffi/structures.py), [signatures](../cugeo/raster/_ffi/signatures.py), [codec ABI mirrors](../cugeo/raster/io/_abi.py), [nvTIFF mirrors](../cugeo/raster/io/_nvtiff_abi.py) | Marshal the shared request/result with strict size/reserved validation and matching ownership; keep integer ABI records' meaning |
| C++ consumers | [read facade](../include/cugeo/raster/read.hpp), [JPEG2000 facade](../include/cugeo/raster/jpeg2000.hpp), [buffer descriptors](../include/cugeo/raster/buffers.hpp) | Mirror native contract changes directly and retain explicit storage/lifetime contracts |
| Error mapping | [native errors](../src/error.rs), [FFI common behavior](../src/ffi/common.rs), [Python errors](../cugeo/raster/_ffi/errors.py) | Preserve typed invalid, capability, resource and decode failures; consume common public exceptions |
| Package and build | [pyproject](../pyproject.toml), [setup](../setup.py), [source manifest](../MANIFEST.in), [Rust build](../build.rs), [CMake](../CMakeLists.txt), [production build contract](../config/production-build.txt) | Include required utility exports in installed artifacts; keep Rasterio out of runtime dependencies; preserve codec feature boundaries |
| Behavioral evidence | [ordinary reads and runtime method signatures](../python_tests/test_io_facade.py), [read-many](../python_tests/test_read_many.py), [device reads](../python_tests/test_device_read_gpu.py), [nvTIFF integration](../python_tests/test_nvtiff_c1_gpu.py), [JPEG2000 composition](../tests/jpeg2000_affine_runtime.cu), [native TIFF](../tests/tiff_io/reads.rs), [warp tests](../tests/warp.rs), [shared matrix](../tests/affine_reference_matrix.rs) | Cover scalar parameters, forwarding and host/CUDA exclusivity; separate API/analytic evidence, shared sampling qualification and focused codec integration; preserve existing integer admission |
| Oracles and installed-package checks | [bilinear oracle generator](../scripts/generate_bilinear_edges.py), [JPEG2000 fixture generator](../scripts/generate_jpeg2000_qualification.py), [namespace package test](../python_tests/test_namespace_package.py), [installed JPEG2000 wheel check](../tools/test-jpeg2000-installed-wheel.py) | Generate independent evidence with provenance and verify exports without a Rasterio runtime dependency |
| ABI/API pins and guards | [ABI guide](../tests/abi/README.md), [mirror inventory](../tests/abi/mirrors.json), [ABI generator](../tests/abi/inspect_header.py), [generated guards](../tests/abi/generated/), [ABI snapshots](../tests/abi/snapshots/), [API guide](../tests/api/README.md), [API inspector](../tests/api/inspect_public_api.py), [API snapshots](../tests/api/snapshots/) | Regenerate affected native ABI and Rust surface pins with every caller/mirror; update Python export snapshots only for changed exports; runtime API tests cover Python method signatures |

`DatasetReader.read` rejects jointly supplied out/out_shape before dispatch.
The facade tests cover that rejection for host and CUDA outputs and use out
alone for decoder/receipt cases.

The same file's
`test_reader_signatures_receipt_schema_and_resampling_values_are_frozen`
checks the `read` signature, including the keyword-only parameters
`boundless` and `fill_value`, their defaults and their annotations.
The API inspector's Python inventory
records exports and the public version attribute, not method signatures;
adding parameters alone does not change that snapshot. The required windows
module's exports do require export-snapshot generation.

Tracked [examples](../examples/) and the [public usage guide](python-api.md)
construct Window values explicitly and distinguish value/utility admission
from executable pixel routes.
