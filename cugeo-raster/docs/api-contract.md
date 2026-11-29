<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Public API contract

This page states the memory, ownership and naming contract that the Rust, C,
C++20 and Python surfaces share, and names the checks that freeze each surface.
`docs/pixel-contract.md` is authoritative for numerical, validity, boundary and
status behavior.

`raster_grid::AffineCoordinates` owns finite/nonsingular affine admission and
extent-free binary64 evaluation. Its checked inverse reuses the warp inverse
owner. `GeoGrid::coordinate` shares its forward arithmetic. `window::floor_coordinate`
supplies exact floor without an integer-width restriction; the existing
`window::exact_coordinate_window` supplies nearest-pixel coverage.
`RpcTransformer` owns RPC point options, DEM resources and reference inverse
initialization. `RpcInversePolicy::Grid` retains the planner's bounded Newton
policy. Independent `RpcPreparation` selects bounded exact-demand reads or
creation-time immutable point nodes. The C constructor takes both selections;
the C++ factory requires the preparation selection. `RpcPointResult` separates
point status from call-level errors. The C
`cugeo_raster_rpc_transformer_*` functions expose retained host and asynchronous
CUDA execution; `rpc.hpp` supplies C++ ownership. Python `RPCTransformer` and
module/dataset helpers share these owners. The [RPC contract](rpc-contract.md)
defines point shapes, height arithmetic, failures and resource policy.
Terrain retains its separate height and validity rules.
`RpcImageCorrection`, `RpcTransformer::from_gdal_corrected` and
`SensorModelHandle::corrected_rpc` retain separate specialist image-plane
state. C constructors copy an optional six-double correction; C++
`rpc_transformer::create` accepts the corresponding optional `std::array`.
Python exposes `lowlevel.CorrectedRPCTransformer` and corrected
`lowlevel.RpcModel` for point and reusable warped-pixel execution.
The [correction contract](rpc-contract.md#image-plane-correction-and-uncertainty)
owns operation-specific inverse admission and guarded plain serialization.
`SensorModelHandle::uncertainty_host`/`uncertainty_host_into` and the `cuda`
`enqueue_uncertainty_cuda` method expose the specialist uncertainty operation.
The C `cugeo_raster_sensor_model_uncertainty_*` functions use a copied
`cugeo_raster_rpc_uncertainty_options` and packed caller arrays. C++ `rpc_model`
owns the same sensor and returns owned host vectors or a
`rpc_uncertainty_execution`; Python adds `RpcModel.uncertainty` and typed
`lowlevel.RpcUncertaintyStatus`, `RpcUncertaintyCause`, `RpcUncertaintyResult`.
All are advanced (`A`) interfaces. Their units, layouts, static frame/epoch
meaning, uncertainty assumptions and numerical causes follow the
[uncertainty contract](rpc-contract.md#callable-uncertainty-surface).

The optional [Sentinel-2 physical model](../extensions/sentinel2/physical/README.md)
exposes advanced (`A`) Rust `extensions::sentinel2::physical` owners, C
`cugeo_raster_sentinel2_physical_*` calls, C++
`extensions::sentinel2::physical_model` and Python
`cugeo.raster.extensions.sentinel2.PhysicalModel`. Explicit preparation loads the
separate native artifact; ordinary discovery and capability queries do not.
CUDA direct grids feed the existing generic inverse and reprojection owners.
Numerical, device and installed lifecycle qualification is not established.

The advanced Rust `FileIdentity` primitive captures a canonical local path and
device/inode, length and nanosecond modification/change times without reading
content. `unchanged` rejects a replaced or modified source. Callers keep files
immutable throughout preparation and execution. `HgtTile::validate_descriptor`
checks cell coordinates and supported node extents before filesystem access.
The C ABI exposes `cugeo_raster_affine_xy` and `cugeo_raster_affine_rowcol_batch`
for equal-length host coordinate arrays and `cugeo_raster_affine_rowcol` for
scalar inverse calls. C++ wraps the forward arrays and scalar inverse in
`warp.hpp`. The native header states storage and failure rules. Python `cugeo.raster.transform` and `DatasetReader.xy/index`
use the same native maps. `cugeo_raster_affine_bounds` supplies pixel-edge
bounds to the Python module and `DatasetReader.bounds`.

The [resampling interface contract](resampling-contract.md) defines the approved
Python enum, input normalization and method admission, including argument names,
property types and binding error codes. Python public IDs and native numeric
values are distinct; the binding maps between them without changing native
schemas or layouts.

The [raster array contract](array-contract.md) defines the required Python
axes, file-read allocation, residency, streams, completion and native alias
policy. Runtime imagery uses HW/CHW and NCHW views. Ordinary allocating file
reads use CuPy on the current device and stream, including the default stream;
explicit host output keeps host execution. Non-overlap is a caller obligation.

The [SAFE reader contract](sentinel2-safe-contract.md) defines Sentinel-2
metadata admission, source radiometry and product ownership requirements. It
distinguishes those requirements from delivered interface limitations.
SAFE products, assets, bands, groups, metadata and raw reads are core interfaces
in every feature selection. Rust exports the catalog types at the crate root;
Python uses `cugeo.raster.io.sentinel2`, and C++ uses `io::sentinel2` in
`jpeg2000.hpp`. All SAFE C functions retain their real implementations.
`extensions.sentinel2` reports linked processing only; it does not control SAFE
availability or activation of the separate physical-model module. Raw reads
retain the selected JPEG2000 backend's admission and lifetime contracts.
The [TIFF page subdataset contract](portable-tiff-decode.md#page-subdatasets) defines
discovery and reopening requirements for multi-page TIFF and BigTIFF.

The [dataset metadata and helpers contract](dataset-metadata-contract.md) defines required
ordinary Python properties, metadata containers, namespaces, profile-copy
semantics, affine coordinate helpers and GPU point sampling. The
[affine contract](affine-contract.md#public-affine-coordinate-utilities) specifies
the shared public affine utilities. Both state delivered gaps separately from
their requirements.

`DatasetReader.mode` is a read-only opening-mode property returning `"r"`,
including after close, for TIFF, JPEG 2000 and SAFE band readers.

The [ordinary warp contract](warp-contract.md) defines the
Rasterio-shaped NumPy/CUDA interface with supplied or suggested grids, output
allocation, native sampling policies and complete CRS transport to existing
2D operation profiles.
`raster_grid::{aligned_target, transform_bounds, suggested_output, suggested_rpc_output,
calculate_default_transform}` and the matching C/C++/Python
utilities perform synchronous host metadata calculations. Suggestion accepts a
planning `GeoGrid` or dimensions/bounds proxy and a tagged `GridOverride`.
C `cugeo_raster_suggested_output` and C++ `suggested_output` take
`use_bounds_proxy`: false uses the planning affine directly; true derives
Rasterio-compatible array bounds natively from an original source affine.
The ordinary allocating workflow selects that proxy while retaining the
original affine for sampling.
The C `cugeo_raster_grid_override` distinguishes omission, positive resolution
and explicit dimensions; inactive fields are zero. Suggestion outputs are
initialized on every error path. The C++ `grid_override` factories supply those
tags. These interfaces allocate no image buffers. `GeoGrid` and native
validation are shared with reprojection; cugeo-proj owns coordinate execution
and closed-domain certification.

RPC suggestion borrows the immutable `RpcTransformer` through Rust
`suggested_rpc_output`, C `cugeo_raster_rpc_suggested_output` and C++
`rpc_transformer::suggested_output`. Model/options/DEM resources survive both
mapping directions and are shared with subsequent point consumers. Source
width/height and a complete target CRS are required. Python adapts the ordinary
`calculate_default_transform(rpcs=..., **rpc_options)` call without another
planner or inverse. These host utilities submit no CUDA work.

`ReprojectPlan::new_rpc` retains an `Arc<RpcTransformer>` and supplies ordinary
RPC geometry to the shared imagery sampler. C
`cugeo_raster_rpc_reproject_plan_create` snapshots that retained owner. C++
`reproject_plan::from_rpc` exposes the same plan; `reproject_execution::memory`
reports the native RPC scratch and waits alongside coordinate preparation.

`FileWarp` accepts a `FileWarpSource` selecting native TIFF or JPEG2000,
retains a geometry plan and an admitted source snapshot, ordered one-based band
selection and `FileWarpOptions`. The C `cugeo_raster_file_warp_*` functions and
C++ `file_warp`/`file_warp_execution` expose bounded host and CUDA execution,
receipt JSON, query, wait and retryable close. Geometry maps and decoded ROIs
use full-source pixel coordinates. Host native TIFF decode and CUDA staging
are accounted separately. Caller image/status/validity views remain borrowed
through completion; native owners retain source, terrain, prepared coordinate
resources and the final wave. Errors may return a drained partial receipt.
The file receipt distinguishes submitted work from completion, reports known
storage peaks and leaves opaque device/pinned storage unknown. These advanced
Rust/C/C++ interfaces and Python `band`/`io.Band` additions are frozen by the
same API and ABI snapshot owners as the ordinary surface.

`cugeo_raster_file_source` carries a size guard, codec kind and matching borrowed
dataset/JPEG2000 handle. File construction retains its input independently of
caller close. `cugeo_raster_file_source_get_facts` inspects demanded metadata
without decoding. JPEG2000 file execution requires CUDA and nvJPEG2000 and is
unqualified. Its compressed snapshot, decoder records, device/pinned callback
requests and selected-band copy share the controller's known-storage cap;
`codec_known_peak_bytes` and `codec_device_copy_bytes` expose those costs.

`geolocation::FileWarp` supplies registered geometry to that same controller
through `cugeo_raster_geolocation_file_warp_cuda` and C++
`geolocation_plan::file`. It retains complete source registration and
the prepared coordinate/inverse owners; empty maps preserve geometry status
without decoding. `FileWarpOptions::retained_auxiliary_bytes` charges known
retained payload absent from declared output backings, including native
output-owner controls and unpacked validity results. It is included even when
a foreign output's full backing capacity is unknown. Native opening of an
internally owned path admits parser growth and retained source metadata under
the cap. Explicitly admitted sources also retain that charge during execution;
unadmitted reader metadata remains external. Known first-party coordinate
construction and transport requests are admitted through the coordinate
owner. Opaque provider, XML-library, allocator and driver storage remains
unknown. The [ordinary warp contract](warp-contract.md) describes reprojection
plan admission and its retained-host facts.

The [raster CRS contract](crs-contract.md) defines the required shared CRS type,
default cugeo-proj dependency, metadata mapping and serialization/operation
boundaries. Its requirements are separate from the delivered descriptor API.

The surfaces themselves are inventoried by their checked snapshots, not by this
page:

| Surface | Snapshot | Check |
| --- | --- | --- |
| C exported symbols, ELF version nodes | `tests/abi/snapshots/exported-symbols.txt`, `tests/abi/snapshots/experimental-exported-symbols.txt` | `tools/test-abi.sh` |
| C function signatures | `tests/abi/snapshots/function-signatures.txt` | `tools/test-abi.sh` |
| C constants and enum values | `tests/abi/snapshots/constants-enums.txt` | `tools/test-abi.sh` |
| C record size, alignment and field offsets (LP64) | `tests/abi/snapshots/layout-lp64.txt` | `tools/test-abi.sh` |
| Rust public items | `tests/api/snapshots/rust-public-api.txt` | `tools/test-api-surface.sh` |
| Python module exports | `tests/api/snapshots/python-exports.txt` | `tools/test-api-surface.sh` |

`tests/api/README.md` describes what the Rust and Python inspectors follow,
where they fail closed, and how a snapshot is updated.

## Native sampling policies and validity conversion

The scalar host TIFF operation `Dataset::read_window_into` consumes
`ReadGeometryRequest` and returns `io::ScalarReadReceipt`. The advanced
`io::ReadSampling` record holds normalized geometry, executed interpolation
and the optional checked storage ROI. C `cugeo_raster_dataset_read_window_host`
and C++ `dataset::read_window_into` expose the same source-dtype operation.
The C receipt includes requested/effective/coverage geometry, optional actual
decode ROI, completion, sampling execution, decoded backing and selection-map
bytes, plus the native decode receipt. Descriptor/policy errors precede writes;
cancellation or decode failure returns IO_ERROR with a partial receipt and
unchanged destination. This extends scalar reads only; native integer batch
records retain their checked unsigned windows.

Host admission includes bounded fractional/clipped nearest and non-reducing
bilinear and integer boundless nearest. New reductions on either selected-grid
axis, fractional boundless and boundless bilinear remain missing capabilities.
The [window contract](window-contract.md) owns the map and qualification limits.

Native `RasterSource::mask_sources` returns detached `io::BandMaskInfo`
records with selected source kind, GDAL flags, storage image/band and effective
nodata. `plan_masks` returns a `MaskReadPlan` borrowing the source snapshot and
its owned sidecars. Its `MaskGrid` records carry selected-to-storage scale and
checked ROIs, including overview/base-mask fallback, for executor reuse.
`admit_masks_host` checks the host executor's source/profile, geometry and
workspace admission without decoding or writing output. Temporary resources
are released on return; it reserves nothing for a later read.
`read_masks_into` executes host nearest masks into a native uint8 destination;
`Dataset` forwards discovery and host execution. Raw declarations remain in
image metadata. `NativeSampleType::normalize_nodata` and C
`cugeo_raster_normalize_nodata` own comparison and omitted-padding conversion.
Python sampling calls that authority rather than repeating dtype rules.

C `cugeo_raster_mask_source` mirrors native source facts through
`cugeo_raster_dataset_mask_source`; `cugeo_raster_dataset_read_masks_host`
executes band or dataset masks. `cugeo_raster_dataset_masks_host_admit` exposes
the same native admission without execution; ordinary host warning reads call
it before emission. Dataset combination follows sampling. C++
`dataset::{mask_source,read_masks_into,dataset_mask_into}` forwards those calls.
`cugeo_raster_dataset_reopen` returns an independent, validated native snapshot
using the captured source path, retaining the public path spelling. Existing
owners remain live. Discovery uses the embedded metadata catalog and retained
TIFF graph. Python presents `read_masks`, `dataset_mask`, and `mask_flag_enums`
and rejects masked-array requests before output access. Ordinary nearest TIFF
CUDA reads compose native source/validity planning, qualified device decode and
the common mask/selection/fill engine. They preserve scalar/sequence rank,
ordered repeats, positive strides and supplied-output identity. Internal
uncompressed bit masks use native GPU unpack; external byte codecs require
independent admission. Unsupported profiles refuse before caller writes,
without a host or lower-precedence fallback. The
[CUDA mask boundary](cuda-masks.md) states profiles, ownership and accounting.
The [mask contract](dataset-mask-contract.md) owns precedence, flags,
association, output bytes, fill and combination rules.

Ordinary RGBA TIFF mask reads project native band color interpretation and
resolved mask flags into `errors.NodataShadowWarning`. Emission follows
argument/source/route admission and precedes caller writes or submission.
The scan covers dataset bands independently of selection and uses standard
Python filters and caller location. A promoted warning preserves supplied
storage and array metadata, with ordinary primary/cleanup precedence; it
introduces no native warning callback or synchronization boundary.

`Jpeg2000Source::mask_source` inspects one zero-based band without pixel decode
or CUDA initialization. C `cugeo_raster_jpeg2000_mask_source` and C++
`io::jpeg2000::source::mask_source` return the same detached source record.
The native parser establishes channel validity; source opening freezes PAM
and lowercase/uppercase mask-sidecar discovery, including typed failures.
SAFE band sources retain their independently optional inherited nodata after
catalog closure. Saturation does not supply validity. Alpha and sidecar
validity receive code 2. GeoJP2 payloads reuse the bounded native TIFF parser;
their TIFF pixel nodata, alpha and masks do not apply to the JP2 codestream.
Uninspected embedded metadata and XML/UUID metadata outside the inspected
profile receive code 2 for masks. These metadata accessors
provide no device mask executor or host JPEG2000 decode.

The advanced native `warp::WarpOptions` fields `nodata_policy` and
`invalid_output_policy` use `warp::NodataPolicy::{AnyBand, AllBands}` and
`warp::InvalidOutputPolicy::{Fill, Preserve}`. The C enums
`cugeo_raster_nodata_policy` and `cugeo_raster_invalid_output_policy` use values
0 and 1 in that order. Both native affine and reprojection option records
carry the fields explicitly. Unknown values return InvalidArgument (code 1)
before submission; exact descriptor-size checks reject mismatched layouts.
C++ `affine_warp::create` accepts the policies after `output_fill`, defaulting
to any-band/fill. Existing Python reusable plans retain those defaults.
`OrthorectifyOptions::new` accepts either nodata policy and refuses Preserve
as Unsupported before host or CUDA planning; orthorectification fills invalid
imagery, terrain and geometry results.
The [pixel contract](pixel-contract.md#validity-and-boundaries) defines the
shared host/CUDA behavior, including preserved invalid samples and valid
samples equal to output nodata.

Advanced C `cugeo_raster_validity_convert` and C++ `convert_validity` use
`cugeo_raster_validity_io` to convert HW boolean bytes to/from the prepared
sampler's row-major LSB-first bitmap. Pack (0) treats zero as false and
nonzero as true; unpack (1) writes 0 or 1. Positive row/pixel strides and
accessible extents are validated. General positive strides are admitted without
an overlap or injectivity proof. Disjoint writable samples are a caller
obligation; packing admits read-only aliases among boolean samples. The bitmap needs `ceil(width*height/8)`
bytes. Initialize unused high bits before packing; they are preserved.
Both buffers must be nonoverlapping and in the declared host, pinned-host
or CUDA residency. Host conversion completes synchronously with zero context
and stream. CUDA requires the explicit current context and queues on the
selected stream, including CUDA default-stream handles. Keep both buffers, context and stream live until
stream completion. The adapter allocates no scratch, copies no image and
performs no transfer or synchronization. A binding that allocates boolean
fields or packed bitmaps must account their capacities in its receipt.
Lowlevel sampling continues to accept packed bitmaps directly.

## Standalone Sentinel-2 L1B source facts

`Sentinel2Level::L1B` and `CUGEO_RASTER_SENTINEL2_LEVEL_L1B` have value 3;
L1C and L2A retain values 1 and 2. `Sentinel2Product::source_metadata()` owns
PSD source text. The C caller-buffer query
`cugeo_raster_sentinel2_product_get_source_text_v1(product, key, ...)` copies a
field by name; an absent field returns the empty string. `required` includes
NUL, a null buffer with zero capacity queries size, and insufficient capacity
returns code 3. The C++ facade exposes `product::source_text(key)`.
`cugeo_raster_sentinel2_product_get_processing_baseline_v1` and the C++
`product::processing_baseline()` expose the validated baseline spelling from
the retained product independently of the copied tags.

Band `pixel_interpretation` uses 0 absent, 1 area, 2 point, independently of
geometry availability. Python maps these native facts and retains copied source
metadata on band readers. The existing optional geometry, Q, source-offset and
joint-conversion records govern L1B without assigning reflectance semantics.
Invalid metadata, dimensions or containment return code 1, unsupported meaning
code 2, and a selected missing source code 4. Codec/device/resource failures keep
their existing classifications. See the [Python reference](python-api.md) for
the delivered profile and the [capability matrix](capabilities.md) for evidence.

L1B source keys are `PROCESSING_BASELINE`, `GRANULE_ID`, `DATASTRIP_ID`,
`DETECTOR_ID`, `SENSING_TIME`, `EXT_POS_LIST`, `RASTER_CS_TYPE` and `PIXEL_ORIGIN`.
Angle keys prefix `ZENITH_ANGLE` or `AZIMUTH_ANGLE` with `INCIDENCE_ANGLES_`
or `SOLAR_ANGLES_`; values retain source degrees. `EXT_POS_LIST` retains PSD
latitude, longitude and EGM96-height triples as text.

## Classification

Items carry one of these classifications:

| Code | Classification | Meaning |
| --- | --- | --- |
| SF | stable floor | Foundational semantics or API needed by ordinary dependency-light callers. |
| A | advanced surface | Public, supported specialized or optional API that needs lifecycle, feature, backend or workflow knowledge. |
| CA | compatibility alias | A second spelling or location of an item that delegates to the canonical item without changing semantics. |
| ID | implementation detail | Internal bridge, experimental comparison, private binding descriptor or incidental exported symbol. It is not a client API. |

Compatibility aliases exist in Rust and C. Their families include the
`raster_source` C calls and handle beside the `dataset` ones, the C typedef
pairs such as `cugeo_raster_raster_v1` and `cugeo_raster_window_v1` (aliases of
the unsuffixed records, `include/cugeo/raster/raster.h`) and
`cugeo_raster_native_sample_type`, the Rust root and implementation-named paths
re-exported beside the canonical namespaces, and renamed Rust root aliases such
as `TerrainUnits`. The [Rust](#compatibility-aliases-ca) and
[C](#compatibility-symbols-and-typedefs-ca) sections list them; the header and
`tests/api/snapshots/rust-public-api.txt` are complete. They are still
exported, and the `raster_source` C calls do not use the typed dataset
authority.


## Cross-language memory contract

### Logical indexing and address calculation

The logical coordinate order is always `(row, column, band)`. For sample size
`S`, logical-origin pointer `data`, and positive byte strides, the addressed
byte is:

```text
data + row * row_stride_bytes
     + column * pixel_stride_bytes
     + band * band_stride_bytes
```

This order is independent of how a language presents array axes. Python CHW
maps axes to named band, row and pixel strides. In existing ABI v1 descriptors,
`data` is the address of logical element `(0, 0, 0)` and `extent_bytes` bounds the accessible
forward range beginning at that address. It may therefore be an interior
logical origin of a larger allocation, as for a positive-stride sliced Python
view.

All v1 dimensions are nonzero for raster operations. Each multiplication and
addition used to find the maximum addressed byte must be checked. For a
nonempty view, the minimum required extent is:

```text
(height - 1) * row_stride_bytes
+ (width - 1) * pixel_stride_bytes
+ (bands - 1) * band_stride_bytes
+ S
```

ABI v1 accepts native-endian samples and positive, sample-aligned strides.
Negative and zero strides are not accepted. Writable views must be injective: no
two logical samples may name overlapping bytes. Read-only Rust views may
describe overlapping positive-stride samples; writable Rust, C, CUDA, and codec
destinations may not. Batched writable destinations must also be pairwise
nonoverlapping. Keep the bytes written by pending JPEG 2000 batches
disjoint from other in-flight operations. Injectivity and aliasing violations
leave results and diagnostics unspecified. Caller-chosen mutable stride
constructors in Rust are unsafe.

### Recognized layouts

Strides are authoritative. A caller-provided layout label is never trusted in
place of validating its stride pattern. The layout names are:

| Layout | Array alias | Recognized stride relationship |
| --- | --- | --- |
| tightly packed BIP | CHW view | `band=S`, `pixel=bands*S`, `row=width*pixel` |
| pitched BIP | CHW view with row padding | `band=S`, `pixel=bands*S`, `row>=width*pixel` |
| tightly packed BIL | CHW view | `pixel=S`, `band=width*S`, `row=bands*band` |
| pitched BIL | CHW view with line/row padding | `pixel=S`, `band>=width*S`, `row>=bands*band` |
| tightly packed BSQ | CHW | `pixel=S`, `row=width*S`, `band=height*row` |
| pitched BSQ | CHW with row/plane padding | `pixel=S`, `row>=width*S`, `band>=height*row` |
| general strided | no fixed alias | any other valid positive-stride view; writable views remain injective |

BIP means band-interleaved-by-pixel, BIL means band-interleaved-by-line, and
BSQ means band-sequential. Row pitch is physical padding: a larger valid row
stride does not itself constitute a layout conversion. A one-band packed view
is physically both BIP and BSQ; diagnostics use `single-band-packed` when the
distinction would otherwise be meaningless.

Pitched BIP is the preferred accelerated decode-to-compute allocation. BSQ,
BIL, and general strided layouts remain representable first-class inputs and
outputs. Preference never changes caller strides and does not justify a hidden
transpose.

### Residency

The residency vocabulary is `host`, `pinned-host`, and `cuda-device`.
Residency identifies where the allocation described by the base, extent, and
strides lives; it does not describe where metadata lives. A device pointer is
validated in its CUDA context and is never host-dereferenced.

The `cugeo_raster_raster` record has no residency field. Residency is
therefore selected by the operation: host entry points borrow host memory and
CUDA/codec entry points borrow CUDA-device memory. The
`cugeo_raster_native_raster_v1` record carries `cugeo_raster_residency`; its
typed C read accepts `CUGEO_RASTER_RESIDENCY_HOST` only. Rust `RasterView` and
`RasterViewMut` represent `host`, `pinned-host`, and `cuda-device`, while each
operation separately validates which residencies it can execute. Device-
resident output does not imply GPUDirect Storage, zero copy, or absence of
host staging.

### Ownership and asynchronous lifetime

Caller-owned allocations are the stable floor. Byte and alignment queries
precede convenience allocators. Host calls borrow buffers synchronously.
Asynchronous calls borrow the stream, source, destination, masks, status,
scratch, state, and their foreign owners until completion; native execution
objects retain native plans, decoders, and leases needed to make that borrow
safe. Python wrappers retain the foreign Python owners.

CUDA preparation binds to the caller's current context. Enqueue, query, wait,
close/release, allocator callbacks, and destruction that can touch CUDA state
run under that context. Native accelerated operations receive a resolved
caller stream explicitly, including default tokens 0/1/2. Python uses the
[shared stream selection and inheritance rules](python-api.md#cuda-streams).
Streams owned for worker submission or cross-thread cleanup join caller work
with events; their receipts retain actual execution facts. One prepared
workspace permits one in-flight sequence unless its type says otherwise; use
distinct prepared objects for concurrency.

The additive CUDA layout-copy family instead names the context explicitly and
temporarily activates it for prepare, enqueue, completion, callbacks, and
allocation. Context-restoration failure aborts before control can return under
the wrong context. Its prepared object permits repeated executions but exactly one may
be live at a time; distinct prepared objects are required for concurrency.
Positive sample-aligned strides use direct/specialized BIP/BSQ copies where
applicable and `CUGEO_RASTER_LAYOUT_CUDA_PATH_GENERIC_STRIDED` otherwise.
Every execution has independent timing events and retained buffer-owner
leases. Numeric CUDA default-stream sentinels `0`, `1`, and `2` are admitted;
completion uses the recorded event even when close runs on another thread.

The scalar prepared nvTIFF C entry points take an explicit per-operation
`uintptr_t stream`. Python `decode_into(stream=None)` and C++
`io::nvtiff::prepared::enqueue` inherit preparation when the override is absent;
an explicit override selects that operation's stream. Rust `NvTiffPrepared::enqueue`
takes the resolved operation stream. Shared pool/resource and one-in-flight
admission stay with the preparation, and execution retains its source snapshot.

For new asynchronous handle families the canonical lifecycle is:

1. `query` is nonblocking and distinguishes incomplete work from failure.
2. `wait` is the normal fallible completion boundary.
3. `close` is fallible and consumes/releases only after completion is proven.
4. `release` is null-safe and infallible only for already-closed or
   never-submitted state.

Existing v1 void-release functions and the existing composite/orthorect
fallible-release variants keep their documented behavior. They are not
silently reinterpreted. Additive `close` functions may strengthen an existing
family. A destructor may drain as a last resort, but cannot hide a required
observable completion error. Owner-context activation/current-context mismatch,
wait, or destroy errors leave a fallible handle valid for retry. Failure to
restore the caller context is terminal and aborts rather than returning under
the wrong context.

### Bands, color, and sample conversion

Band order and band meaning are caller/source metadata. No API infers RGB from
a three-band shape, reorders channels, applies EXIF orientation, changes color
space, applies TIFF scale/offset, or performs radiometric normalization unless
an explicitly named operation requests it. Python band indexes are
Rasterio-style one-based indexes; an explicit index sequence preserves caller
order. Native logical indexing remains zero-based `(row, column, band)`.

Native TIFF parsing reports photometric and planar configuration without
changing pixels. nvTIFF requests unchanged interleaved output. The existing
public nvImageCodec scalar adapter requests interleaved samples with
`I_UNCHANGED` sample format and `COLORSPEC_UNCHANGED`; that API fact is not a
general runtime-qualification claim. The crate-private nvImageCodec
exact-extension batch path has no public Rust, C, C++ or Python entry point.

Scalar host `Dataset::read_window_into`, `cugeo_raster_dataset_read_window_host`
and C++ `dataset::read_window_into` accept all six native destination sample
types using the existing native raster descriptor. Ordinary Python `read`
adds keyword-only `out_dtype`; supplied output wins after normalization.
The [array contract](array-contract.md#read-dtype-conversion) owns numeric and fill
conversion. CUDA pixel finishing accepts independent six-type native source and
destination descriptors, preserving source-domain sampling and validity before
conversion into positive destination strides. Host batch plans freeze native
destination types independently of source types. JPEG2000 batch output descriptors
use native six-type codes; Deflate TIFF requests carry native raster destinations.
Both batch receipts expose destination `conversion_bytes`. Decode arenas retain
their source sample type and existing codec profile admission.

Affine, CRS reprojection and RPC imagery sampling share the
[pixel contract](pixel-contract.md#validity-and-boundaries): bilinear rejects
an invalid mapped pixel, excludes other invalid neighbors and normalizes
surviving weights. Terrain interpolation keeps its strict contributor rule.

Backend-specific restrictions are validated before submission.

Unchanged-dtype layout copies are bit preserving. BIP/BSQ conversion is an
explicit operation. No layout conversion changes dtype or applies a
radiometric conversion. Storage
endian normalization and predictor reversal are decoding steps and must be
reported separately from layout, dtype, or color conversion.

When `out` is supplied, its validated strides choose the requested layout and
always win. A plan may select direct read/decode into `out`, direct compute on
`out`, an explicitly reported conversion, or typed rejection. No
device-read API allocates output. Callers that want an owned pitched-BIP
convenience allocation may explicitly create `CudaBipAllocation` (or the
corresponding C/C++ owner) and pass its raster to the operation; host facades
may allocate only where their own contract says so. Plans report the route
before execution and receipts report the route actually used. Explicit backend
selection never falls back. A qualified `auto` policy may choose a route only
if both the planned and actual route are observable.

## ABI and surface checks

- The ABI targets 64-bit platforms where `size_t` and pointers are 64 bits.
  `CUGEO_RASTER_ABI_VERSION` and Rust `ABI_VERSION` are 8.
- Versioned C records carry a `_v1` suffix, lead with `abi_size` and `flags`,
  reserve fixed-width storage, and require unknown fields to be zero.
- Optional-feature C symbols are always exported and return an unsupported
  status when the feature is not built.
- The typed C records and Rust types are the programmatic authority for
  metadata, plans and receipts. JSON is a derived diagnostic representation;
  its `schema_version` is the discriminator, consumers ignore unknown keys, and
  a removed, renamed or retyped key takes a new schema version.
- On ELF every supported `cugeo/raster/raster.h` function is a default-version
  export in the `CUGEO_RASTER_8.0` node (`name@@CUGEO_RASTER_8.0`); other
  symbols are local. When the optional `npp` feature is built,
  `cugeo_raster_npp_affine_u16` alone is placed in
  `CUGEO_RASTER_EXPERIMENTAL_0`, which inherits `CUGEO_RASTER_8.0` and does not
  make the symbol a client API. The build emits no SONAME. The audited linker
  wrapper refuses to discard an unexpected caller version script.
- `tools/test-abi.sh` compiles the headers as strict standalone C11 and the
  C++20 facade, checks every LP64 record size, alignment and field offset,
  typed-metadata runtime behavior, the ELF/header symbol allowlist, the ELF
  version map and the experimental export list, under the default linker and
  an available gold override.
- `tools/test-api-surface.sh` checks the Rust and Python snapshots.

## Geolocation descriptors

The advanced Rust `geolocation` module admits borrowed coordinate metadata
and synchronous host inverse mapping. With the `cuda` feature, its native Rust
plan composes device inverse mapping with the shared nearest/bilinear sampler.
C, C++ and [Python registered-array bindings](geolocation.md) retain the same
native geometry and execution owners. Descriptor admission does not certify
coverage, invertibility or numerical completion. The
[pixel contract](pixel-contract.md#geolocation-inverse-contract) records the
inverse semantics and numerical limits.

`CoordinateType` and the sealed `CoordinateSample` trait accept native-endian
Float32 and Float64 coordinates independently of imagery `DataType`.
`CoordinateView` describes a read-only `(row, column)` view with positive,
element-aligned byte strides and an accessible forward extent from its logical
origin. Read-only samples may alias. Each view retains its own dtype and
residency: host, pinned host or CUDA device.

`Coordinates::Dense` holds equal-shaped X/Y planes. `SeparableAxes` holds
X shape `(1, Nx)` and Y shape `(1, Ny)`, defining an `Ny` by `Nx` lattice
without copying or expansion. A caller importing GDAL 1xN X/Y arrays uses
`SeparableAxes`; a native one-row `Dense` view is a paired scanline. Source
and lattice dimensions are nonzero and may differ. One-node axes are admitted
without promising an inverse.

`Registration` checks finite offsets and independent finite nonzero signed
steps. Its `source_position` evaluates the pixel contract's registration
equation without checking image bounds or promising a finite computed result.
`GeolocationGrid` borrows `Crs` metadata and retains the registration and X-only
nodata declaration unchanged, including NaN. There is no Y nodata field or
additional node-validity bitmap. Admission does not scan nodes, normalize
longitudes or perform a CRS operation.

Slice constructors bind the host borrow lifetime and prevent mutation through
that slice. Unsafe raw views require the caller to retain readable, unchanged
allocations and foreign owners through every consuming execution's completion.
Raw descriptor validation checks shape, alignment, positive strides, extent
and address arithmetic only. It neither probes CUDA nor proves residency,
allocation, context or producer-stream compatibility. Device coordinates must
never be host-dereferenced or classified on the host; runtime checks belong
to preparation/execution.

Malformed shapes and registration return `Error::InvalidArgument`. Span,
stride, alignment and address overflow return `Error::Buffer`. Node-count
overflow returns `Error::ResourceLimit` (code 8). For the
approved inverse contract, per-pixel ambiguity or exhausted numerical work
uses the existing `PixelStatus::CoordinateFailure` (3), with fill and invalid
output, as specified in the pixel contract. Actual inability to allocate the
minimum workspace is a global resource-limit error, `Error::ResourceLimit`
(`CUGEO_RASTER_RESOURCE_LIMIT`, code 8), not outside coverage or pixel status 3.
These are distinct code namespaces. No new public interval or reason array
is part of this contract; comparison bounds are qualification evidence.

`InversePlan::new(geometry, interpolation)` checks host-accessible coordinate
residency without reading nodes. The plan retains the geometry borrow and binds
the shared sampler's effective interpolation to the source dimensions.
`create_workspace(budget_bytes)` allocates reusable discriminant arithmetic
buffers and one completion slot. Their minimum requested payload is
`workspace_bytes()`. An insufficient budget, actual retained capacity above
the budget or allocator failure returns `Error::ResourceLimit` before queries
or outputs are accessed. Smaller fixed-capacity arithmetic temporaries use
the call stack outside that heap budget. Mapping reuses the admitted storage;
no per-query heap storage, candidate list, expanded separable grid or persistent
index is allocated.

`map_host(queries, source_coordinates, statuses, workspace)` accepts host X/Y
pairs in the literal lattice chart and writes source pixel-corner coordinates
synchronously. Both output lengths must equal the query count; mismatches
return `Error::Buffer` before writes. Empty batches are valid. Status 0 requires
unique inversion and stable physical coverage and sampling decisions. Proved
absence or half-open coverage failure writes status 1; ambiguity or numerical
uncertainty writes status 3. Invalid coordinates are filled with NaN.
Imagery validity and nodata remain the consuming sampler's responsibility.
Device coordinates return `Error::Unsupported` before node access.
Distinct quadratic branches proved outside the cell's closed first-parameter
band are discarded before recovering the other parameter. Singular affine maps,
repeated eliminant roots and unexcluded zero recovery vectors remain unresolved.
Host mapping has no coordinate-operation or sensor-model fallback.

### Native CUDA geolocation

`CudaPlan::new` binds borrowed geometry, a destination `GeoGrid` and CRS,
imagery dtype/bands and `WarpOptions`. Source coordinates are pixel-corner
coordinates. UInt8, UInt16 and Float32 imagery, positive strides, fill, nodata,
bitmap validity and effective interpolation follow the shared sampler. This
specialist boundary defaults to `NodataPolicy::AnyBand`;
`NodataPolicy::AllBands` selects the existing shared alternative used by ordinary
registered-grid reprojection.

`prepare(context, maximum_pixels, budget_bytes, stream)` binds the current CUDA
context and explicitly resolved stream, checks actual device spans, uploads host
or pinned coordinate fields, prepares the cugeo-proj operation and reserves
workspace and completion resources. Host uploads and kernel warm-ups complete
during preparation. The inverse warm-up uses the selected prepared worker grid; grid and
sampler warm-ups select the existing kernel variants. These zero-work launches
initialize code/resources before producer-dependent enqueue. `CudaMemory`
records raster warm-up launches and waits separately from cugeo-proj preparation.
Borrowed device nodes remain unread by the host. `minimum_workspace_bytes`
reports the inverse payload for one worker, including query coordinates, status,
alignment and worker report. The budget excludes coordinate uploads, cugeo-proj
resources, host bookkeeping and driver-managed local storage; `CudaMemory`
reports these categories separately, together with the sum of borrowed coordinate
spans. Borrowed spans may alias and do not measure allocation peaks. More budget permits more workers up to the
query count and hardware occupancy. Fewer workers process complete query waves
without omitting candidates. A budget below the minimum returns
`Error::ResourceLimit`.

`prepare_auto(context, maximum_pixels, stream)` chooses the inverse payload
from current free device memory, work size and compiled occupancy after
coordinate/sampler preparation. Explicit budgets are caps; smaller waves can
serve the same complete traversal. Allocation pressure can reduce the wave.
The selected wave is warmed before publication and normal enqueue.

Unsafe `CudaPrepared::enqueue(io, stream, producer_events)` accepts borrowed
`CudaIo` raster views and validity/status buffers. The caller retains foreign
owners and prevents conflicting access until execution completes. Native stream
values must already be resolved: explicit legacy-default, per-thread-default and
caller-created streams are valid. Every supplied producer event must be nonnull and is
waited on, even when numeric producer and consumer stream tags match. The caller
must provide dependencies for pending writes to source imagery, geometry and
other borrowed inputs. CAI stream metadata is not this native stream interface.

Normal enqueue submits destination coordinates, CRS mapping, complete inverse
and shared sampling without host node classification, coordinate downloads,
allocation or host synchronization. Exactly one live execution may retain a
prepared workspace; another enqueue returns `Error::InvalidArgument` until
`close`. Separate preparations permit independent executions.
`CudaExecution::query` polls completion; `wait` completes the sequence and reads
worker reports, reporting actual arithmetic-storage exhaustion as a global
resource error. Numerical predicate or refinement limits remain per-point
status 3. The execution retains the prepared plan, uploads, coordinate resources,
scratch and completion event; dropping public aliases cannot release them early.
`close`, drop and partial-submission errors drain queued work before ending
borrows or releasing storage. Context restoration follows the existing native
execution owner.

`CudaReceipt` reports the shared sampler receipt, destination pixels, coordinate
operation count, actual preparation uploads, memory categories, borrowed I/O
spans and explicit
completion transfer bytes. Sampler byte counts describe logical work, not
measured memory traffic. `CudaPlan::is_available` and the
`native_geolocation_cuda` capability indicate compiled CUDA availability;
preparation still validates the context and coordinate operation. Without CUDA,
metadata construction and minimum-byte queries remain callable and execution
returns `Error::Unsupported` before any device access.

### Registered public bindings

[Registered arrays](geolocation.md) document ordinary construction and execution.
`GeolocationGrid::from_pair` owns raw-pair normalization.
`suggested_output` and `suggested_output_auto` complete geometry-only CUDA
planning and return its grid plus actual work/memory facts. Pixel inverse
coverage remains separate. Host/device/mixed coordinate fields are admitted;
image execution is CUDA-only.

C `cugeo_raster_geolocation_planning_options` selects workspace scope 0 or
owned scope 1. Workspace scope preserves array planning's upload/host-owner
exclusions; a zero budget selects automatic workspace. Owned scope requires
a positive budget and includes coordinate uploads, admitted host containers,
coordinate text/parser storage, control reservations, retained input/output
charges and growth overlap. Implicit file-grid planning selects owned scope.
It completes before file execution begins, so the composed known peak is the
maximum of the two phases. The planning receipt reports admission requests,
acquisitions, attempts and resource retries separately from device allocation
counters. `work_counts_complete=0` means failed-attempt work is not fully
published. Opaque provider/driver allocations and CCCL internal launch counts
remain unknown. C++ `geolocation_grid::suggested_output` accepts the same
options record; Python `GeolocationGrid.suggested_output(memory_budget_bytes=...)`
selects owned scope instead of `workspace_budget_bytes`.

C exposes `cugeo_raster_geolocation_grid`, `cugeo_raster_geolocation_plan`,
`cugeo_raster_geolocation_prepared` and `cugeo_raster_geolocation_execution`.
The `grid_create`, `grid_metadata`, `grid_suggested_output`, `plan_create`,
`prepare_cuda`, `prepared_memory`, `enqueue_cuda`, execution query/wait/receipt
and pointer-to-pointer close functions share the `cugeo_raster_geolocation_`
prefix. Handles enforce creator-thread/process affinity before accessing native
`Rc` owners. Consumers retain coordinate/CRS owners across early alias closure;
foreign C arrays remain caller borrows through completion. No unsafe `Send`
guarantee is added. Feature-off execution returns `Unsupported`.

C field dtype is 0=Float32, 1=Float64; residency uses the common enum. Form is
0=dense, 1=separable, 2=raw pair. Convention is 0=corner, 1=center. Pair form
requires inactive registration/nodata fields zero. Metadata preserves exact
X-nodata bits in `x_nodata_bits`, including a NaN declaration. The planning
receipt records actual submitted work and requested payloads. Prepared memory
facts separate uploads, native arithmetic, coordinate resources and compiled
local demand. Execution receipt covers the shared sampling stage and actual
worker-report readback; ordinary Python aggregates preparation and planning.

C++ uses `<cugeo/raster/geolocation.hpp>`: `geolocation_grid::create/from_pair`,
`plan`, `geolocation_plan::prepare` and
`geolocation_prepared::enqueue` return the same native owners. Optional
`resource_lease` values retain foreign storage. All methods, close and final
release remain on the creator thread/process. Unleased arrays retain the C
caller's lifetime obligations.

The canonical Python class is `cugeo.raster.geolocation.GeolocationGrid`.
It retains actual NumPy/CAI buffers and full CRS metadata, and ordinary
`reproject` accepts it or a raw X/Y pair. The shared current/explicit stream
adapter and ordinary output/nodata/status/receipt owners apply. Ordinary
execution observes application resource errors before returning.

## Rust export inventory

The inventory unit is an addressable Rust item. Public variants, public record
fields, trait methods, inherent methods, and documented `unsafe` preconditions
belong to the named item's source-level contract; listing a type once does not
make its members private. Feature gates shown here are part of availability,
not permission to reuse a name with different semantics.

### Stable floor (`SF`)

- Crate identity: `VERSION`, `ABI_VERSION`, `Error`, `Result`.
- Public modules: `io` and `memory`.
- Raster memory: `DataType`, `Raster`, `RasterMut`, `NativeSampleType`,
  `NativeRasterMut`; and `memory::{Residency, LayoutClass, Layout,
  RasterSample, RasterView, RasterViewMut, required_extent_bytes,
  validate_raster_view, validate_raster_view_mut}`. `RasterSample` is sealed
  and implemented for `u8`, `u16`, and `f32`, with associated `DATA_TYPE`.
  `RasterView` and `RasterViewMut` are also re-exported at the root. The warp
  family is UInt8/UInt16/Float32, while native TIFF views also cover
  Int16/Int32/Float64 without creating a general C/Python imagery claim.
- Typed native dataset: `io::{Window, ByteOrder, ContainerFormat, ImageRole,
  SampleType, SampleFormat, PlanarConfiguration, Compression, BlockLayout,
  PhotometricInterpretation, ColorInterpretation, MetadataValue, BandInfo,
  MetadataCatalog, MetadataDomain, MetadataItem, MetadataAvailability,
  BandMaskInfo, MaskSourceKind,
  MetadataDomainKind, MetadataOrigin, BandText,
  PixelInterpretation, CrsKind, Crs, Georeference, SupportStatus, ImageInfo,
  DatasetInfo, Backend, Conversion, PlanStatus, IoStrategy, ReadPlan, Dataset}`.
  `Dataset` and `Window` are also re-exported at the root. The typed
  `cugeo_raster::io::ImageInfo` is distinct from the legacy root
  `cugeo_raster::ImageInfo` described under `CA`.
- Same-dataset native batch read: `io::{BackendPolicy, ReadPolicy,
  ReadDestinationSpec, ReadRequestSpec, ReadRequest, ReadBatchPlan,
  ReadResult, ReadStatus, ReadBatchCompletion, ReadBatchReceipt,
  ReadCancellation}`. The plan owns a bounded reusable workspace and is bound
  to its originating open dataset instance.
- Native mask plans: `io::{MaskReadPlan, MaskGrid}` borrow the source snapshot,
  retain its associations and expose the normalized per-source storage grids.
  With `nvtiff`, `NvTiffPrepared::plan_masks` delegates selected-image planning
  to that preparation's retained dataset, including its original file and
  sidecars. An external mask-storage binding returns Unsupported. It submits no CUDA and proves no decoder eligibility.
- CUDA mask compute (`cuda`): `io::{CudaMaskInput, CudaMaskSampling, CudaMaskExecution,
  CudaMaskReadExecution, CudaMaskReadReceipt, enqueue_any_valid, enqueue_unpack}`
  consume native source facts, grids and already decoded device storage.
  `MaskReadPlan::enqueue_all_valid_cuda` generates masks without decoding for
  the direct all-valid grid. `MaskReadPlan::enqueue_internal_storage_cuda`
  reads a resolved uncompressed packed mask into its storage ROI using retained
  preallocated resources; it does not admit ordinary pixel/mask composition.
  The execution borrows caller buffers until close.
- Affine sampling: `AffinePlan`, `Interpolation`, `PixelStatus`, `SourceWindow`,
  `Tile`, `TileSchedule`, `WarpOptions`.
- Window module and root re-exports: `window`, `RasterExtent`, `PixelWindow`,
  `SamplingFootprint`, `CoordinateBounds`, `CoordinateWindowReduction`,
  `CoordinateWindowAccumulator`, `exact_coordinate_window`, and
  `conservative_coordinate_window`, `ReadGeometryRequest`, `ReadGeometry` and
  `normalize_read_geometry`. The read normalizer validates semantic binary64
  footprints, clips bounded requests, derives output H/W, and records coverage
  and the destination-to-source map. Empty geometry has no sampling map;
  integer storage APIs retain checked integer arithmetic.

Canonical discovery does not change type identity or execution. `io` owns the
dataset, metadata, and batch-read vocabulary; `memory` additionally indexes
the compatibility raster descriptors and explicit host layout-copy operation;
and `warp` indexes affine/window helpers plus shared cugeo-proj
reprojection. The old root exports and `window` module remain compatibility
paths.

The public methods and variants of those items are part of the same
`SF` contract. In particular:

- `Residency` is `Host`, `PinnedHost`, or `CudaDevice`; `LayoutClass` is
  `Bip`, `Bil`, `Bsq`, or `GeneralStrided`; and `Layout` supplies the eight
  exact layout names in the recognized-layout table above. Layout is always
  derived from validated strides.
- Both raster-view types provide explicit-stride `new`/unsafe `from_raw`,
  slice-backed `from_slice`, BIP/BIL/BSQ packed and pitched constructors,
  pointer/extent/shape/stride/dtype/residency/layout accessors, and conversions
  to the compatibility `Raster`/`RasterMut` views. The mutable type additionally
  provides `as_mut_ptr`, `as_view`, and `reborrow`; all mutable constructors
  require callers to guarantee disjoint writable samples.
- `Window` provides checked `new`, coordinate/extent accessors, and
  `as_array`. Metadata enums preserve unsupported or raw TIFF values where
  applicable. `MetadataValue<T>` has `Absent`, `Present(T)`, and `Unsupported`
  variants plus `value`/`is_present`.
- `ImageInfo::metadata`, `Jpeg2000Source::metadata`,
  `Sentinel2Product::metadata` and `Sentinel2Subdataset::metadata` expose owned
  embedded or source metadata catalogs. `Sentinel2Product::subdatasets`
  returns owned `Sentinel2SubdatasetId` values containing a product XML path,
  processing level, `Sentinel2SubdatasetSelector` and EPSG code.
  `Sentinel2Subdataset::open` opens a group from its identifier.
  Domains carry optional zero-based band scope, name, kind, origin,
  availability, listing visibility and ordered items. Catalog discovery
  distinguishes established absence from uninspected sources. `BandText`
  retains description/unit presence and unsupported status. The C snapshot
  and C++/Python copies own their variable-length values independently of
  source lifetime. Metadata inspection requires no pixel decode or CUDA work.
- `Dataset` provides `open`, `open_with_cache_capacity`, typed dataset/image/
  georeference access, destination-aware `plan_read`, `plan_read_default`,
  `plan_read_native_into`, `read_into`, the compatibility `read_host` and
  `read_native_host`, diagnostic JSON calls, and explicit conversion back to
  `RasterSource`. `ReadPlan` exposes every selected backend, residency, status,
  source window/sample/storage property, I/O strategy, exact and broad
  destination layout, conversion, transient-byte, and cache-byte decision.
  `ReadPlan::working_memory_high_water_bytes` is the exact maximum concurrent
  transient-plus-retained-cache payload during execution, excluding the
  caller-owned destination.
- `Dataset::plan_reads` creates a pointer-free immutable `ReadBatchPlan` from
  ordered `ReadRequestSpec` values and a `ReadPolicy`.
  `Dataset::read_many_into` executes it synchronously into ordered borrowing
  `ReadRequest` values and fills caller-provided `ReadResult` storage. The
  equivalent `RasterSource` methods are compatibility access paths. A plan's
  workspace mutex serializes same-plan calls; distinct plans permit
  concurrency. `ReadCancellation` is checked only at atomic sub-batch
  boundaries. `ReadPolicy::new` uses the native default worker selection;
  `ReadPolicy::with_max_workers` accepts the explicit zero-or-`1..=8` ceiling.
  `ReadBatchPlan` exposes resolved worker/resource estimates and
  `ReadBatchReceipt` exposes actual workers and stage timings.

The executable Rust golden workflow is `examples/native.rs`. It exercises the
typed metadata owner, one whole-array native-TIFF `read_many_into` execution
into caller-owned UInt16 views, the exact Sentinel-2 fixture oracle, canonical
`cugeo_raster::warp` host affine names, and synchronous RAII teardown. Run it with:

```console
cargo run --locked --example native -- \
  tests/data/sentinel2_bgr_10m_1001x1001.tif
```

The example performs no GDAL call, backend fallback, allocation-producing
read, dtype conversion, band reorder, or output-layout coercion. The packaged
source consumption check is `tools/test-rust-package.sh`.

### Advanced surface (`A`)

- Atmospheric operations: `surface_reflectance::Sen2CorLut` decodes external
  XDR tables on the host. Its CUDA operations cover upload, interpolation,
  normalization, DDV visibility, device quality masks, L1B calibration,
  terrain/adjacency correction, inversion and UInt16 encoding.
  See [surface reflectance](#surface-reflectance) for ownership and units.
- Canonical advanced modules: `warp`, `composite`, `pipeline`, `diagnostics`,
  feature-gated `cuda`, and feature-gated `ortho`. Compatibility modules
  `composite_pipeline`, `reducer`, `scheduler`, and `window` remain public;
  with `orthorect`, so does `ortho_pipeline`.
- Explicit layout conversion: `copy_layout_host`, `LayoutCopyBackend`,
  `LayoutCopyPath`, `LayoutCopyReceipt`, `PreparedLayoutCopyHost`,
  `PreparedLayoutCopyMemoryInfo`, `PreparedLayoutCopyOptions`,
  `PreparedLayoutCopyPolicy`, `PreparedLayoutCopyReceipt`, and
  `PreparedLayoutCopyRoute`.
- CRS reprojection (default): `GeoGrid`, `ReprojectPlan`,
  `ReprojectHostScratchLayout`, `ReprojectHostCoordinates`.
- Borrowed geolocation metadata (`geolocation`): `CoordinateType`,
  `CoordinateSample`, `CoordinateView`, `Coordinates`, `RegistrationConvention`,
  `Registration`, `GeolocationGrid`, `InversePlan`, `HostInverseWorkspace`,
  `CudaPlan`, `CudaPrepared`, `CudaExecution`, `CudaIo`, `CudaMemory`, and
  `CudaReceipt`.
  Their admission, execution and lifetime rules are in
  [geolocation descriptors](#geolocation-descriptors).
- Sensor/RPC/terrain: `GEOTIFF_RPC_VALUE_COUNT`, `RpcFootprint`, `RpcModel`, `RpcImageCorrection`,
  `RpcUncertaintyOptions`, `RpcUncertaintyRow`, `RpcUncertaintyStatus`,
  `RpcUncertaintyCause`, `RpcUncertaintyExecution` (`cuda`),
  `SensorModel`, `SensorKind`, `SensorResult`, `SensorReceipt`,
  `SensorModelHandle`, `TerrainDataType`, `TerrainUnit`,
  `TerrainVerticalReference`, `TerrainGrid`, `TerrainOptions`, `TerrainPlan`,
  `TerrainView`, `TerrainFailure`, `TerrainSampleResult`,
  `TerrainCoordinateResult`, `TerrainScratchLayout`.
- Orthorectification (`orthorect`): `OrthorectifyGrid`,
  `OrthorectifyOptions`, `OrthorectifyTile`, `OrthorectifyDetailedStatus`,
  `OrthorectifyFailureCounts`, `OrthorectifyGeometryReceipt`,
  `OrthorectifyReceipt`, `OrthorectifyHostScratchLayout`,
  `OrthorectifyGeometry`, `OrthorectifyGeometryView`, `OrthorectifyPlan`.
- CUDA orthorectification (`cuda,orthorect`):
  `OrthorectifyCudaScratchLayout`, `OrthorectifyCudaTerrain`,
  `OrthorectifyCudaSampleIo`, `OrthorectifyCudaGeometryResult`,
  `OrthorectifyPrepared`, `OrthorectifyCudaGeometry`,
  `OrthorectifyCudaExecution`.
- File orthorectification (`orthorect`): `FileDecoderBackend`,
  `FileOpenReceipt`, `FileWindowReceipt`, `OrthorectifyAllocatorPolicy`,
  `OrthorectifyBackendPolicy`, `OrthorectifyBufferPolicy`,
  `OrthorectifyCancellation`, `OrthorectifyComputeBackend`,
  `OrthorectifyDeviceFileError`, `OrthorectifyDeviceFileErrorV2`,
  `OrthorectifyDeviceFileReceipt`, `OrthorectifyDeviceFileReceiptV2`,
  `OrthorectifyDeviceFileResult`, `OrthorectifyDeviceFileResultV2`,
  `OrthorectifyDeviceFileTileReceipt`,
  `OrthorectifyDeviceFileTileReceiptV2`,
  `OrthorectifyDevicePrepareReceipt`, `OrthorectifyFileCompletion`,
  `OrthorectifyFileError`, `OrthorectifyFileOptions`, `OrthorectifyFilePlan`,
  `OrthorectifyFileReceipt`, `OrthorectifyFileResult`,
  `OrthorectifyFileTileReceipt`, `OrthorectifyHostBuffers`,
  `OrthorectifyPlanningProbeReceipt`, `OrthorectifyTileTimings`, and
  `TileAllocationReceipt`. `OrthorectifyPreparedFileExecutor`,
  `OrthorectifyCudaFileArena`, and `OrthorectifyCudaFileOutput` additionally
  require `cuda,orthorect`. The native staged route accepts a tightly packed
  UInt16 C1 image arena; `OrthorectifyCudaFileArena::with_image_strides` opts
  into the narrower authoritative pitched-BIP nvTIFF ROI destination when
  `nvtiff` is also enabled. The original
  `execute` method and unversioned public receipt structs retain their original
  source-compatible field sets. The additive `execute_detailed` method returns
  V2 receipts whose completed tiles retain the exact sampler `ComputeReceipt`
  and whose execution receipt aggregates conversion, copy, and
  device-to-device counters.
- Temporal reducer: module-only constants `REDUCER_STATE_ALIGNMENT`,
  `NO_SCENE_ID`, `NO_TIMESTAMP`, `NO_SCENE_ORDINAL`; and root/module exports
  `AccumulationPrecision`, `BestPixelSpec`, `GapFillSpec`, `KeyDirection`,
  `OrdinalPreference`, `OutputPrecision`, `Provenance`, `QuantileSpec`,
  `Reducer`, `ReducerCandidate`, `ReducerCandidateValues`,
  `ReducerHostSession`, `ReducerKind`, `ReducerOutput`, `ReducerOutputMut`,
  `ReducerRasterOutputMut`, `ReducerSpec`, `ReducerStateLayout`,
  `ReducerStatus`, `ReducerStatusOutputMut`, `StateRegion`, `StateRegionKind`,
  `TiePolicy`, `TimePreference`, `VarianceMode`.
- Temporal composite: `CandidateStatus`, `CompositeCandidate`,
  `CompositeCandidateValues`, `CompositeHostSession`, `CompositeOutputMut`,
  `CompositePixelStatus`, `CompositePlan`, `CompositePolicy`,
  `CompositeDispatchReceipt`, `CompositeDispatchRoute`,
  `CompositeRasterLayoutReceipt`, `CompositeRasterOutputMut`,
  `CompositeReceipt`, `CompositeStateLayout`,
  `CompositeStatusOutputMut`, `CompositeTile`, `DuplicateScenePolicy`,
  `GridSchema`, `HostSessionState`, `OutputProducts`, `RasterSchema`,
  `RejectionCounts`, `SceneOrderPolicy`, `UpstreamFailurePolicy`.
- CUDA temporal composite (`cuda`): `CompositeCudaSession`,
  `CompositeExecution`, `CompositePrepared`, `CompositeCudaCandidate`,
  `CompositeCudaOutput`, `CudaScratchLayout`,
  `CompositeCudaSessionState`.
- CUDA layout conversion (`cuda`): `CudaBipAllocation`,
  `CudaBipAllocationPlan`, `CudaLayoutCopyExecution`, `CudaLayoutCopyPath`,
  `CudaLayoutCopyPrepared`, `CudaLayoutCopyReceipt`, and
  `CudaLayoutMemoryResource`.
- Scene registry/pipeline: `CandidateRasterSchema`, `FootprintPrecision`,
  `GeometryKind`, `PixelBounds`, `RegisteredScene`, `SceneCandidateSources`,
  `SceneFootprint`, `SceneGeometry`, `SceneId`, `SceneImagerySource`,
  `SceneOrdinal`, `SceneRasterFieldSource`, `SceneRegistration`,
  `SceneRegistry`, `SceneRegistryBuilder`, `SceneSource`, `SceneTimestamp`,
  `SceneValidityRule`, `SceneValiditySource`, `SourceKind`.
- The `composite_pipeline` module additionally exports
  `CompositePipelineCapabilities`, `CompositePipelineOptions`,
  `CompositePipelineBuilder`, `CompositePipeline`,
  `CompositePipelineHostBuffers`, `PipelineCancellationToken`,
  `PipelineExecutionState`, `PipelineHostOutcome`, `PipelineStageReceipt`,
  `PipelineStagesReceipt`, `GeometryBackendReceipt`, `SourceWindowReceipt`,
  `BackpressureReceipt`, `CandidateFieldReceipt`, `PipelineMemoryReceipt`, and
  `PipelineReceipt`.
- Byte-bounded scheduling: `AllocationBreakdown`, `ByteBoundedSchedule`,
  `ByteBoundedScheduler`, `ByteBreakdown`, `LiveAllocation`, `ScheduleError`,
  `ScheduleResult`, `ScheduledTile`, `TileRegion`, `TileShape`.
- Optional codec APIs: `NvTiffDecode`, `NvTiffPrepared`, `NvTiffPool` (`nvtiff`), and
  `NvImageCodecDecode`, `NvImageCodecInfo` (`nvimagecodec`). The former
  metadata-free nvImageCodec TIFF encoder is not public.
- Compute dispatch observability: `ComputeBackend`, `ComputeReceipt`, and
  `ComputeRoute`. `ComputeBackend::CudaBipSpecialized` is an additive backend
  value for the distinct tight/pitched-BIP CUDA sampling kernel. Existing enum
  values keep their numeric meaning. `ComputeBackend` is non-exhaustive;
  downstream Rust matches must keep a wildcard arm. Composite single-band/BSQ
  specialized route values exist but are not emitted; those layouts report their
  generic routes.

### Compatibility aliases (`CA`)

- Existing aliases: `TerrainUnits` -> `TerrainUnit`;
  `OrthorectifyPixelStatus` -> `PixelStatus`; `CompositeCudaSession` -> the
  CUDA `CudaSession`; `CompositeExecution` -> the CUDA `Execution`;
  `CompositeCudaCandidate`, `CompositeCudaOutput`, and
  `CompositeCudaSessionState` are root renames of their CUDA module types;
  the two `write_nvimagecodec_*` names are root renames of codec functions.
- Native-dataset compatibility surface: root `RasterSource`, `SourceInfo`, and
  the legacy root `ImageInfo` remain supported. `RasterSource` also exposes
  `dataset_info`, `plan_read`, `plan_read_into`, `plan_read_native_into`,
  `plan_read_default`, `plan_read_json_into`, and `read_into`.
  `Dataset::{as_raster_source, into_raster_source}` makes the identical owner
  relationship explicit.
- Root re-exports: every root item outside the six-name ordinary
  discovery set (`Dataset`, `Window`, `RasterView`, `RasterViewMut`, `Error`,
  `Result`) remains available alongside its canonical `io`, `memory`, `warp`,
  `ortho`, `composite`, `cuda`, `pipeline`, or `diagnostics` path.
  The implemented `Dataset` owns the same native raster-source concept; it does
  not rename or reinterpret the compatibility type in place.
- `composite::TemporalComposite` is a friendly type alias for the immutable
  `CompositePlan`. With `orthorect`, `ortho::OrthorectificationPlan` aliases
  `OrthorectifyPlan`. Both names are public.

### Implementation details (`ID`)

The private Rust modules `ffi`, `composite_cuda_ffi`, `cugeo_proj`, `nvtiff`,
`nvimagecodec`, `ortho_cuda`, `raster`, `rpc`, `rpc_metadata`, `scene`, `sensor`, `terrain`,
and `tiff` are not importable modules even though selected items are
re-exported through canonical namespaces. Their non-re-exported `pub` FFI
mirrors, foreign declarations, raw owners, validation helpers, internal codec
batches/allocators, and kernel parameter records are implementation details.
Only client-addressable paths in the Rust API snapshot are supported.

## C ABI inventory

`include/cugeo/raster/raster.h` is the sole general public C header. Every
function it declares is an unmangled exported symbol, including the unsupported
stubs of optional features that were not built. The generated
[function-signature](../tests/abi/snapshots/function-signatures.txt),
[exported-symbol](../tests/abi/snapshots/exported-symbols.txt),
[constant/enum](../tests/abi/snapshots/constants-enums.txt), and
[LP64 record-layout](../tests/abi/snapshots/layout-lp64.txt) snapshots are the
exhaustive inventories. The lists below classify the client-facing families
and state their contracts; they do not repeat every declaration.

Every additive synchronous `*_close_v1` owner-slot function rejects a null
slot, treats a non-null slot containing null as an idempotent success, and
nulls the slot in the same native call that consumes the handle. If an
optional feature needed to interpret a non-null handle is unavailable, the
function reports that feature error and preserves the exact handle. Legacy
void releases remain; Python uses the owner-slot
forms so interruption cannot leave a stale pointer after native destruction.

### Stable-floor symbols and records (`SF`)

`cugeo_raster_normalize_read_geometry` takes
`cugeo_raster_read_geometry_request` and writes `cugeo_raster_read_geometry`.
The pure operation retains no pointers and allocates no pixel storage. Both
records require exact `abi_size` and zero flags/reserved fields. C++ exposes
`read_geometry_request`, `read_geometry` and `normalize_read_geometry` through
`read.hpp` and the `io` namespace.

- Masks and source snapshots: `cugeo_raster_mask_source_kind`,
  `cugeo_raster_mask_source`, `cugeo_raster_dataset_mask_source`,
  `cugeo_raster_dataset_read_masks_host`, `cugeo_raster_dataset_reopen`, and
  `cugeo_raster_normalize_nodata`; JPEG2000 source inspection uses
  `cugeo_raster_jpeg2000_mask_source`.
- CUDA mask record cost queries:
  `cugeo_raster_mask_cuda_primitive_host_bytes` and
  `cugeo_raster_mask_cuda_finish_host_bytes`. They return known requested C
  execution records and separate dynamic payloads, counting embedded Rust
  bodies once. Finishing shares its actual typed constructor and parameter
  reservation with enqueue. Queries initialize/submit no CUDA work and treat
  device addresses as opaque; finishing may allocate bounded host records.
  Callers preflight the actual live jobs and aggregate full backing/record
  costs before output writes. A disposable query grants no future execution
  permission. Missing CUDA support returns Unsupported (2) and clears byte output;
  invalid (1) and budget/overflow (3) are separate. Opaque Arc/allocator/foreign
  controls and RSS are excluded, not zero.
- CUDA mask records: `cugeo_raster_mask_grid`, `cugeo_raster_mask_sampling_grid`,
  `cugeo_raster_mask_sample_spec`,
  `cugeo_raster_mask_cuda_options`, `cugeo_raster_mask_cuda_receipt`, and opaque
  `cugeo_raster_mask_cuda_execution`. The native source adapter obtains its
  retained native plan with `cugeo_raster_dataset_prepare_mask_plan` and its
  selected-position descriptor with `cugeo_raster_mask_plan_sample_spec`.
  `cugeo_raster_mask_plan_info_get` reports native selection, geometry and known
  plan bytes. Source admission and storage requirements queries use the existing
  native classifier and storage parameter constructors without CUDA or decoding;
  `cugeo_raster_mask_plan_enqueue_storage` retains that same plan/source through
  the existing completion owner. `cugeo_raster_mask_plan_close` releases a plan
  handle independently of its live storage executions.
  `cugeo_raster_mask_cuda_sample`, `cugeo_raster_mask_cuda_any_valid` and
  `cugeo_raster_mask_cuda_unpack` enqueue compute over caller-owned storage;
  `cugeo_raster_mask_cuda_query`, `cugeo_raster_mask_cuda_wait`,
  `cugeo_raster_mask_cuda_get_receipt`, `cugeo_raster_mask_cuda_close` and
  `cugeo_raster_mask_cuda_release` own completion. The ordinary all-valid
  boundary uses `cugeo_raster_dataset_masks_cuda_admit` and
  `cugeo_raster_dataset_read_masks_cuda`. C++ `mask_cuda_execution` and
  `dataset::{prepare_mask_plan,read_masks_cuda}` forward those operations.
- Identity/diagnostics: `cugeo_raster_abi_version`, `cugeo_raster_version`,
  `cugeo_raster_capabilities`.
- Affine plan/host execution: `cugeo_raster_plan_create`,
  `cugeo_raster_plan_release`, `cugeo_raster_plan_close_v1`, `cugeo_raster_plan_explain`,
  `cugeo_raster_plan_tiles`,
  `cugeo_raster_warp_host`.
- Typed dataset ownership/read: `cugeo_raster_dataset_open_v1`,
  `cugeo_raster_dataset_open_cached_v1`, `cugeo_raster_dataset_release_v1`,
  `cugeo_raster_dataset_get_info_v1`, `cugeo_raster_dataset_get_image_info_v1`,
  `cugeo_raster_dataset_get_georeference_v1`, `cugeo_raster_dataset_plan_read_v1`, and
  `cugeo_raster_dataset_read_host_v1`.
- Typed dataset copy-out: `cugeo_raster_dataset_get_path_v1`,
  `cugeo_raster_dataset_get_crs_text_v1` (raw citation sized by `crs_text_bytes`),
  `cugeo_raster_dataset_get_crs_definition_v1` (complete WKT2_2019, query required),
  `cugeo_raster_dataset_get_geo_ascii_v1` (raw GeoASCII parameters),
  `cugeo_raster_dataset_get_geo_keys_v1`,
  `cugeo_raster_dataset_get_geo_doubles_v1`,
  `cugeo_raster_dataset_get_rpc_coefficients_v1`,
  `cugeo_raster_dataset_get_band_info_v1`,
  `cugeo_raster_dataset_get_overview_indices_v1`,
  `cugeo_raster_dataset_get_sub_ifd_offsets_v1`,
  `cugeo_raster_dataset_get_read_unsupported_reason_v1`.
- Optional direct-cuFile tile read: `cugeo_raster_dataset_read_gds_tile_v1`. The
  function is always declared; builds without the Linux `gds` feature return
  `CUGEO_RASTER_UNSUPPORTED` and never fall back to another transport. Proven
  preflight failures leave the destination unchanged; after submission, any
  error invalidates the possibly partially or completely modified destination,
  publishes no success receipt, and means the caller must discard or
  reinitialize it. Failure to prove buffer deregistration or restoration of
  the caller's prior CUDA context is terminal and aborts instead of returning
  ownership or control under the wrong context.
- Same-dataset batch planning/execution:
  `cugeo_raster_dataset_plan_reads_v1`,
  `cugeo_raster_read_batch_plan_get_info_v1`,
  `cugeo_raster_read_batch_plan_close_v1`,
  `cugeo_raster_read_batch_plan_release_v1`,
  `cugeo_raster_read_batch_cancellation_create_v1`,
  `cugeo_raster_read_batch_cancellation_cancel_v1`,
  `cugeo_raster_read_batch_cancellation_release_v1`,
  `cugeo_raster_read_batch_cancellation_close_v1`, and
  `cugeo_raster_dataset_read_many_v1`.
- Bounded native memory and admission:
  `cugeo_raster_memory_resource_create_cuda_async_pool_v1`,
  `cugeo_raster_memory_resource_create_preallocated_v1`,
  `cugeo_raster_memory_resource_create_callbacks_v1`, resource info/close/release,
  admission create/info/try/`cugeo_raster_memory_admission_close_v1`/release, and
  lease info/close/release.
- Records: `cugeo_raster_error`, `cugeo_raster_warp_options`, `cugeo_raster_raster`,
  `cugeo_raster_metadata_domain_v1`,
  `cugeo_raster_warp_io`, `cugeo_raster_window`, `cugeo_raster_grid`, and the
  `cugeo_raster_native_raster_v1`, `cugeo_raster_dataset_info_v1`,
  `cugeo_raster_image_info_v1`, `cugeo_raster_band_info_v1`,
  `cugeo_raster_georeference_v1`, `cugeo_raster_gds_read_receipt_v1`, and
  `cugeo_raster_read_plan_v1`; plus `cugeo_raster_read_policy_v1`,
  `cugeo_raster_read_request_spec_v1`, `cugeo_raster_read_request_v1`,
  `cugeo_raster_read_batch_plan_info_v1`, `cugeo_raster_read_result_v1`, and
  `cugeo_raster_read_batch_receipt_v1`; plus the memory-resource, callback,
  preallocated-memory, admission, and lease v1 records.
- Opaque handles: `cugeo_raster_plan`, canonical alias `cugeo_raster_dataset`,
  `cugeo_raster_metadata`,
  `cugeo_raster_read_batch_plan`, `cugeo_raster_read_batch_cancellation`,
  `cugeo_raster_memory_resource`, `cugeo_raster_memory_admission`, and
  `cugeo_raster_memory_lease`.
- Enums/constants: `CUGEO_RASTER_ABI_VERSION`,
  `CUGEO_RASTER_ERROR_MESSAGE_CAPACITY`, `cugeo_raster_error_code`, `cugeo_raster_dtype`,
  `cugeo_raster_interpolation`, `cugeo_raster_pixel_status`, and the
  enum/flag vocabulary listed below. `CUGEO_RASTER_API`, `CUGEO_RASTER_CALL`, and
  `CUGEO_RASTER_DEPRECATED(message)` are also stable header portability macros.

The typed `dataset` and batch records/functions are the
programmatic authority. Dataset and raster-source handles are ABI-identical
owner typedefs, not independently allocated or releasable object kinds.

`cugeo_raster_dataset_get_metadata_v1`,
`cugeo_raster_jpeg2000_source_get_metadata_v1`, and
`cugeo_raster_sentinel2_product_get_metadata_v1` create detached immutable
`cugeo_raster_metadata` snapshots. `cugeo_raster_metadata_release_v1` releases
them. The `cugeo_raster_metadata_get_counts_v1`, `get_domain_v1`,
`get_domain_name_v1`, `get_item_v1` and `get_band_text_v1` queries copy facts
into caller-owned buffers. String counts include the terminating NUL;
absent text needs zero bytes, while a present empty domain name needs one.
Short buffers return `BUFFER_ERROR` and the full size. Item access to an
unsupported domain returns `UNSUPPORTED`; band text exposes status without
substituting a value. Malformed admitted structured GDAL/GML XML fails during
source inspection with `IO_ERROR`; XML resource limits return `UNSUPPORTED`.
Raw XML/XMP strings are copied up to their first NUL without parsing. Non-UTF-8
raw XML or TIFF text marks the affected domain unsupported. Domain identity
is ASCII-case-insensitive and preserves the first spelling. The
[metadata compatibility scope](dataset-metadata-contract.md#reference-and-delivery-boundary)
defines the canonical producer target, deliberate XML admission/serialization
differences and additional raw association domains beyond GDAL's catalog,
shared by these snapshots.
These entry points and the domain kind, item field, band
field and origin enums are stable floor (`SF`).

`cugeo_raster_jpeg2000_source_get_block_shape` copies the ordinary metadata
block height and width into two `uint64_t` outputs without decoding pixels.
Available outputs are zeroed before failure; null source/output pointers and
an inherited source return `INVALID_ARGUMENT`. The Rust `Jpeg2000Source::block_shape`,
C++ `jpeg2000::source::block_shape()` and Python `Jpeg2000Source.block_shape`
present `(height, width)`. Physical tile dimensions remain in `Jpeg2000Info`.

`cugeo_raster_jpeg2000_source_get_band_extra_sample` queries a zero-based
component's optional owned ExtraSamples declaration. Status distinguishes
absence from an explicitly declared zero; physical JP2 components imply no
TIFF ExtraSamples. Both outputs are cleared before failure, and invalid
source/index/output pointers or an inherited source return `INVALID_ARGUMENT`.
The query does not initialize a decoder or CUDA.

`cugeo_raster_jpeg2000_prepared_mask_sample_spec` projects an actual validated
decoder selection into the common mask descriptor;
`cugeo_raster_jpeg2000_affine_mask_sample_spec` projects its actual nearest
affine plan. Both require the source's identical retained snapshot, rather
than matching paths or dimensions. Coverage-only queries describe physical
bounds without admitting source validity. These queries neither decode nor
initialize CUDA, access device storage or synchronize the GPU.

`cugeo_raster_jpeg2000_source_record_cost` reports the optional retained
compressed snapshot's identity and vector body/capacity without reading the
file, preparing a codec or initializing CUDA. An absent cache has zero source
identity/payload; all plan/prepared/execution fields are zero. This query is
available without CUDA/codec build features. C++ exposes `source::record_cost`;
Rust exposes `Jpeg2000Source::retained_snapshot_record_cost`. Source metadata,
reader, allocator and shared-pointer controls remain unexposed.

`cugeo_raster_jpeg2000_prepared_record_cost` and
`cugeo_raster_jpeg2000_affine_record_cost` report known native record payloads
for an actual preparation and one requested live execution. The
`cugeo_raster_jpeg2000_record_cost` separates shared source/plan identities from
per-preparation/execution bytes. Source payload includes its vector body and
actual compressed capacity; opaque identity keys remain valid while their
owners remain retained. Allocator/shared-pointer bookkeeping, source metadata,
SDK internals and shared pool/resource controls are outside this count.

### Compatibility symbols and typedefs (`CA`)

- Native TIFF symbols with no dataset counterpart take a dataset
  handle: `cugeo_raster_raster_source_close_v1`,
  `cugeo_raster_raster_source_explain`,
  `cugeo_raster_raster_source_plan_read`, and
  `cugeo_raster_raster_source_read_host`. A dataset opens with
  `cugeo_raster_dataset_open_v1` or `cugeo_raster_dataset_open_cached_v1`.
- `cugeo_raster_raster_source` is the compatibility handle spelling for
  `cugeo_raster_dataset`. `cugeo_raster_native_sample_type` is the compatibility
  typedef spelling for canonical `cugeo_raster_sample_type_v1`.
  `cugeo_raster_raster_v1` and `cugeo_raster_window_v1` are source-clarity typedef
  aliases of the identical unsuffixed ABI-v1 layouts; no field or validation
  rule is added by either suffix.

The dataset `SF` enum types are `cugeo_raster_container_format`,
`cugeo_raster_byte_order`, `cugeo_raster_image_role`, `cugeo_raster_sample_type_v1`
(typedef of the tagged `cugeo_raster_native_sample_type` enum),
`cugeo_raster_planar_configuration`, `cugeo_raster_compression`,
`cugeo_raster_photometric`, `cugeo_raster_block_layout`,
`cugeo_raster_pixel_interpretation`, `cugeo_raster_crs_kind`, `cugeo_raster_io_backend`,
`cugeo_raster_residency`, `cugeo_raster_layout_class`, `cugeo_raster_layout_detail`,
`cugeo_raster_io_strategy`, `cugeo_raster_color_interpretation`, and
`cugeo_raster_metadata_value_status`. The image-property and conversion flag
groups are `SF` as well.

The batch `SF` enum types are `cugeo_raster_read_backend_policy`,
`cugeo_raster_read_request_status`, `cugeo_raster_read_batch_completion`, and
`cugeo_raster_read_batch_memory_resource`.
`CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES` is the stable 64 MiB default.

The native geolocation `A` records have the following complete field inventory.
Reserved input fields must be zero.

| Record | Fields in declaration order |
| --- | --- |
| `cugeo_raster_geolocation_field` | `abi_size`, `dtype`, `residency`, `reserved`, `data`, `extent_bytes`, `width`, `height`, `row_stride_bytes`, `column_stride_bytes` |
| `cugeo_raster_geolocation_options` | `abi_size`, `form`, `source_width`, `source_height`, `x`, `y`, `crs`, `offsets[2]`, `steps[2]`, `convention`, `has_x_nodata`, `x_nodata` |
| `cugeo_raster_geolocation_plan_options` | `abi_size`, `dtype`, `bands`, `destination`, `destination_crs`, `interpolation`, `nodata_policy`, `invalid_output_policy`, `has_source_nodata`, `source_nodata`, `output_fill` |
| `cugeo_raster_geolocation_planning_receipt` | `abi_size`, `reserved`, `allocation_count`, `allocated_bytes`, `host_to_device_bytes`, `device_to_host_bytes`, `wait_count`, `kernel_launches`, `forward_rows`, `inverse_rows`, `host_coordinate_rows`, `host_coordinate_calls`, `workspace_bytes`, `workers`, `host_report_bytes`, `retained_coordinate_bytes`, `borrowed_coordinate_span_bytes`, `metadata_reduction_bytes`, `query_capacity`, `seed_bytes`, `seed_construction_peak_bytes`, `peak_allocated_bytes`, `seed_sort_calls`, `seed_wave_samples`, `seed_resource_failures`, `compiled_seed_local_bytes_for_wave`, `compiled_inverse_local_bytes_for_wave` |

The dataset `SF` records have the following complete field inventory.
Every `reserved` element and every flag bit not defined by the header must be
zero on input:

| Record | Fields in declaration order |
| --- | --- |
| `cugeo_raster_native_raster_v1` | `abi_size`, `flags`, `sample_type`, `residency`, `data`, `extent_bytes`, `width`, `height`, `bands`, `row_stride_bytes`, `pixel_stride_bytes`, `band_stride_bytes`, `reserved[4]` |
| `cugeo_raster_dataset_info_v1` | `abi_size`, `flags`, `container`, `byte_order`, `file_size_bytes`, `image_count`, `path_bytes`, `geo_key_count`, `geo_double_count`, `geo_ascii_bytes`, `reserved[4]` |
| `cugeo_raster_image_info_v1` | `abi_size`, `flags`, `image_index`, `role`, `sample_type`, `width`, `height`, `bands`, `ifd_offset`, `compression`, `tiff_compression`, `photometric`, `tiff_photometric`, `planar_configuration`, `tiff_planar_configuration`, `orientation`, `predictor`, `properties`, `block_layout`, `block_width`, `block_height`, `rows_per_strip`, `chunk_count`, `sub_ifd_count`, `overview_count`, `band_metadata_count`, `extra_sample_count`, `reserved[4]` |
| `cugeo_raster_band_info_v1` | `abi_size`, `flags`, `band_index`, `sample_type`, `bits_per_sample`, `tiff_sample_format`, `color_interpretation`, `tiff_extra_sample`, `has_nodata`, `scale_status`, `offset_status`, `nodata`, `scale`, `offset`, `reserved[4]` |
| `cugeo_raster_georeference_v1` | `abi_size`, `flags`, `has_transform`, `crs_kind`, `pixel_interpretation`, `geotiff_raster_type`, `has_epsg`, `epsg`, `has_nodata`, `has_rpc`, `transform[6]`, `nodata`, `crs_text_bytes`, `geo_key_count`, `geo_double_count`, `rpc_coefficient_count`, `reserved[4]` |
| `cugeo_raster_gds_read_receipt_v1` | `abi_size`, `flags`, `backend`, `dtype`, `image_index`, `chunk_index`, `block_x`, `block_y`, `file_offset`, `storage_read_bytes`, `logical_output_bytes`, `caller_output_capacity_bytes`, `width`, `height`, `bands`, `cufile_driver_major`, `cufile_driver_minor`, `cufile_driver_control_flags`, `device_complete`, `host_blocking_waits`, `fallback`, `source_open_flags`, `reserved0`, `source_device`, `source_inode`, `cufile_allow_compat_mode`, `cufile_force_compat_mode`, `cufile_prefer_io_uring`, `destination_buffer_registered`, `cufile_driver_shared`, `destination_device`, `context_switched`, `reserved1`, `destination_context`, `route_total_reads_delta`, `route_read_bytes_delta`, `route_nvfs_reads_delta`, `route_p2p_reads_delta`, `route_posix_reads_delta`, `route_error_reads_delta`, `route_unaligned_reads_delta`, `route_dynamic_reads_delta`, `route_sparse_regions_delta`, `route_inline_regions_delta`, `global_read_ok_delta`, `global_read_error_delta`, `global_read_bytes_delta`, `destination_gpu_uuid[16]`, `reserved[4]` |
| `cugeo_raster_read_plan_v1` | `abi_size`, `flags`, `executable`, `backend`, `output_residency`, `storage_layout`, `compression`, `io_strategy`, `destination_layout`, `conversions`, `image_index`, `window`, `sample_type`, `has_decoded_bytes`, `has_read_amplification`, `destination_layout_detail`, `block_width`, `block_height`, `selected_chunks`, `selected_bytes`, `decoded_bytes`, `temporary_bytes`, `cached_selected_chunks`, `chunk_cache_capacity_bytes`, `chunk_cache_resident_bytes`, `chunk_cache_high_water_bytes`, `working_memory_high_water_bytes`, `read_amplification`, `unsupported_reason_bytes`, `reserved[4]` |

The six batch `SF` records have the following complete field inventory:

| Record | Fields in declaration order |
| --- | --- |
| `cugeo_raster_read_policy_v1` | `abi_size`, `flags`, `backend`, `allow_sub_batches`, `max_workers`, `reserved0`, `memory_budget_bytes`, `reserved[4]` |
| `cugeo_raster_read_request_spec_v1` | `abi_size`, `flags`, `request_id`, `image_index`, `window`, `destination_sample_type`, `destination_residency`, `destination_width`, `destination_height`, `destination_bands`, `destination_row_stride_bytes`, `destination_pixel_stride_bytes`, `destination_band_stride_bytes`, `minimum_extent_bytes`, `reserved[4]` |
| `cugeo_raster_read_request_v1` | `abi_size`, `flags`, `request_id`, `image_index`, `window`, `destination`, `reserved[4]` |
| `cugeo_raster_read_batch_plan_info_v1` | `abi_size`, `flags`, `plan_id`, `request_count`, `backend_policy`, `planned_backend`, `planned_io_strategy`, `allow_sub_batches`, `max_workers`, `worker_count`, `memory_budget_bytes`, `payload_arena_required_bytes`, `payload_arena_alignment_bytes`, `peak_encoded_staging_bytes`, `peak_endian_conversion_scratch_bytes`, `schedule_bytes`, `workspace_io_scratch_bytes`, `worker_stack_count`, `worker_stack_bytes`, `worker_queue_requested_bytes`, `worker_queue_capacity`, `total_retained_host_requested_bytes`, `retained_allocation_count`, `retained_heap_memory_resource`, `worker_stack_memory_resource`, `requested_byte_accounting_is_exact`, `allocator_bytes_are_exact`, `allocator_bytes_are_measured`, `reserved_memory0`, `chunk_cache_capacity_bytes`, `chunk_cache_resident_bytes`, `chunk_cache_high_water_bytes`, `device_bytes`, `pinned_host_bytes`, `host_to_device_transfer_bytes`, `device_to_host_transfer_bytes`, `codec_scratch_bytes`, `planned_subbatch_count`, `unique_blocks`, `duplicate_blocks`, `requested_bytes`, `stored_bytes`, `decoded_bytes`, `output_bytes`, `conversion_bytes`, `minimum_required_bytes`, `peak_planned_live_bytes`, `has_read_amplification`, `reserved1`, `read_amplification`, `reserved[4]` |
| `cugeo_raster_read_worker_decision_v1` | `abi_size`, `flags`, `selection`, `worker_count`, `output_bytes`, `automatic_threshold_bytes`, `candidate_jobs`, `reserved[4]` |
| `cugeo_raster_read_result_v1` | `abi_size`, `flags`, `request_id`, `status`, `actual_backend`, `actual_io_strategy`, `reserved0`, `selected_blocks`, `requested_bytes`, `stored_bytes`, `decoded_bytes`, `output_bytes`, `conversion_bytes`, `reserved[4]` |
| `cugeo_raster_read_batch_receipt_v1` | `abi_size`, `flags`, `plan_id`, `completion`, `actual_backend`, `actual_io_strategy`, `worker_count`, `request_count`, `completed_requests`, `completed_prefix`, `cancelled_requests`, `failed_requests`, `system_calls`, `storage_read_time_ns`, `decode_endian_predictor_time_ns`, `scatter_conversion_time_ns`, `unique_blocks`, `duplicate_blocks`, `requested_bytes`, `stored_bytes`, `decoded_bytes`, `output_bytes`, `conversion_bytes`, `cache_hits`, `subbatch_count`, `peak_planned_live_bytes`, `active_payload_high_water_bytes`, `transient_host_high_water_bytes`, `retained_plan_requested_bytes`, `execution_allocation_count`, `execution_allocation_bytes`, `execution_memory_resource`, `execution_requested_byte_accounting_is_exact`, `execution_allocator_bytes_are_exact`, `execution_allocator_bytes_are_measured`, `physical_storage_range_count`, `device_bytes`, `pinned_host_bytes`, `host_to_device_transfer_bytes`, `device_to_host_transfer_bytes`, `codec_scratch_bytes`, `has_read_amplification`, `reserved1`, `read_amplification`, `reserved[4]` |

The exact four-scene CUDA sample-to-minimum leaf adds three versioned records:

| Record | Fields in declaration order |
| --- | --- |
| `cugeo_raster_sample_minimum_spec_v1` | `abi_size`, `flags`, `destination_width`, `destination_height`, `interpolation`, `reserved0`, four `destination_to_source` affine transforms, `reserved[4]` |
| `cugeo_raster_sample_minimum_io_v1` | `abi_size`, `flags`, four CUDA source rasters/owners, destination raster/owner, status pointer/extent/owner, `reserved[4]` |
| `cugeo_raster_sample_minimum_receipt_v1` | `abi_size`, `flags`, `backend`, `scene_count`, `kernel_launches`, `device_complete`, `fallback`, `reserved0`, source/output/status/intermediate/scratch/known-peak/foreign-device/foreign-pinned bytes, H2D/D2H/D2D bytes, operation allocation count, host submission time, `reserved[4]` |

The generic bounded-memory records have the following complete field
inventory. `cugeo_raster_memory_resource_kind` distinguishes preallocated, private
CUDA async-pool, and C/C++ callback resources;
`cugeo_raster_memory_admission_status` distinguishes acquired from would-block.

| Record | Fields in declaration order |
| --- | --- |
| `cugeo_raster_memory_resource_options_v1` | `abi_size`, `flags`, `kind`, `residency`, `cuda_context`, `device_ordinal`, `reserved0`, `guaranteed_alignment_bytes`, `hard_capacity_bytes`, `record_capacity`, `reserved[4]` |
| `cugeo_raster_memory_callbacks_v1` | `abi_size`, `flags`, `owner`, `retain`, `release`, `allocate`, `free`, `reserved[4]` |
| `cugeo_raster_preallocated_memory_v1` | `abi_size`, `flags`, `data`, `extent_bytes`, `allocation_alignment_bytes`, `owner`, `retain`, `release`, `reserved[4]` |
| `cugeo_raster_memory_resource_info_v1` | `abi_size`, `flags`, `kind`, `residency`, `cuda_context`, `device_ordinal`, `closed`, `creator_pid`, `guaranteed_alignment_bytes`, `hard_capacity_bytes`, `record_capacity`, `allocation_requests`, `successful_allocations`, `allocation_failures`, `requested_bytes`, `current_bytes`, `peak_bytes`, `largest_request_bytes`, `free_requests`, `successful_frees`, `free_failures`, `freed_bytes`, `capacity_failures`, `tracker_failures`, `invalid_free_count`, `pending_free_count`, `live_allocation_count`, `requested_byte_accounting_is_exact`, `reserved0`, `reserved[4]` |
| `cugeo_raster_memory_admission_options_v1` | `abi_size`, `flags`, `capacity_bytes`, `record_capacity`, `reserved[4]` |
| `cugeo_raster_memory_admission_info_v1` | `abi_size`, `flags`, `capacity_bytes`, `record_capacity`, `requested_bytes`, `current_bytes`, `peak_bytes`, `requests`, `acquired`, `would_block`, `tracker_failures`, `live_leases`, `requested_byte_accounting_is_exact`, `reserved0`, `reserved[4]` |
| `cugeo_raster_memory_lease_info_v1` | `abi_size`, `flags`, `bytes`, `alignment_bytes`, `reserved[4]` |

Resource `close` and lease `close` consume and null their handle only on
success. A would-block admission returns `CUGEO_RASTER_SUCCESS`, status
`CUGEO_RASTER_MEMORY_ADMISSION_WOULD_BLOCK`, and a null lease. Resource constructors
remain present without the CUDA feature and return `CUGEO_RASTER_UNSUPPORTED` after
validating and zeroing outputs; the dependency-light admission family remains
available. See [bounded memory resources](memory-resources.md).

Typed metadata output uses three states: `CUGEO_RASTER_METADATA_ABSENT` means the
metadata is not present; `CUGEO_RASTER_METADATA_PRESENT` means the numeric field is
meaningful; `CUGEO_RASTER_METADATA_UNSUPPORTED` means metadata exists but its
representation cannot be associated safely. The last state must not be
collapsed into absence. The Rust `BandInfo::scale`/`offset` compatibility
accessors return `None` for both absent and unsupported, while
`scale_metadata`/`offset_metadata` preserve the distinction. Per-band nodata
comes only from that image's IFD, and a present NaN remains present rather than
becoming absent. Unknown TIFF/GeoTIFF enums retain their raw numeric value in
the corresponding `tiff_*` or raw field while the semantic field reports
`OTHER`/`UNSUPPORTED`; callers must not infer an unsupported meaning.

All typed output records require exact `abi_size`. Once exact size is known,
failure initializes semantic fields and restores `abi_size`; a bad size leaves
the record untouched because writable extent is unknown. Band/chunk arrays
preflight every element and remain wholly untouched on validation failure.
String `required` sizes include the NUL terminator; array capacities and
`required` sizes count elements. Copy-out never returns dataset-owned pointers.
Native band indexes are zero-based and remain in source order.

`cugeo_raster_dataset_get_overview_indices_v1` returns the dataset image indexes
of an image's overviews in GDAL's GTiff order. Image 0, the image GDAL opens
by default, has its SubIFD children and then the images of the first-IFD chain
that carry no SubIFDs tag, so a COG's next-IFD pyramid belongs to it. Any other
image has only its SubIFD children. An overview is reduced-resolution, is not a
mask and has its owner's band count. Raw
`cugeo_raster_dataset_get_sub_ifd_offsets_v1` results retain every referenced
SubIFD offset. A mask therefore remains present in the raw SubIFD list but is
not counted or returned as an overview. `cugeo_raster_image_info_v1.overview_count`
uses the same definition, and Rust `ImageInfo::overview_image_indices` returns
the same list; `DatasetInfo::overview_image_indices` is image 0's.

`cugeo_raster_dataset_plan_read_v1` is destination-aware: validated destination
shape, positive aligned strides with caller-guaranteed disjoint samples, exact layout, sample type, and
residency determine plan executability and conversions. Its native
executor accepts host residency. `destination_layout` is the broad
BIP/BIL/BSQ/strided class, `destination_layout_detail` is the exact packed,
pitched, single-band, or general-strided form, and `conversions` is the explicit
bitmask of endian, predictor, layout, dtype, color, and radiometric work. Row
padding alone is not a layout conversion. `temporary_bytes` excludes retained
cache memory; `chunk_cache_high_water_bytes` is the exact maximum retained
cache size projected during the read. `working_memory_high_water_bytes` is the
exact peak of transient and retained-cache payloads that coexist in execution,
excluding caller-owned output. It is not necessarily the arithmetic sum of
the separate transient-only and cache-only maxima.

The batch plan is immutable, pointer-free, and bound to the exact
`cugeo_raster_dataset` instance and image-family fingerprint used at planning.
Each specification fixes a unique caller-selected request ID, image/window,
native host sample schema, positive aligned strides with caller-guaranteed disjoint samples, and exact
minimum addressed extent. Execution may substitute a different destination
address and a larger allocation extent, but every fixed field must match.
Duplicate windows are valid and share physical chunk work; request and result
arrays preserve caller order.

Planning owns and fallibly allocates the reusable bounded chunk-staging arena.
Request/chunk connected components remain atomic, are ordered
deterministically, and may be packed into sub-batches only when policy permits.
`minimum_required_bytes` is the smallest total plan-retained requested-capacity
budget that includes every fixed retained resource plus the largest indivisible component. Same-plan
execution serializes on its workspace; callers use distinct plans for
concurrency. The plan handle remains valid until
`cugeo_raster_read_batch_plan_release_v1`, which is null-safe. It is not a
portable serialization format.

`max_workers` selects the plan-owned native I/O worker ceiling. Zero resolves
to one below 32 MiB of aggregate logical output and to
`min(8, available_parallelism)` at or above 32 MiB, with a minimum of one;
both cases are capped by independent candidate jobs. Explicit values must be in
`1..=8`, bypass the threshold, and retain the other caps. Plan information
reports both the requested `max_workers` and resolved `worker_count`.
`cugeo_raster_read_batch_plan_worker_decision_v1` additionally reports the typed
selection reason, output bytes, frozen threshold, and candidate-job count. The
receipt's `worker_count` is the peak actually
assigned to storage or scatter in an executed sub-batch and can be smaller.
Any started sub-batch includes the controller lane and reports at least one;
zero means cancellation prevented all work. Worker threads and bounded control
queues are native plan resources, not a Python/language-runtime pool, and are
joined when the plan is released.
`memory_budget_bytes` covers the total requested capacity retained by the plan:
payload arena, immutable schedule, reusable workspace/I/O scratch, worker-stack
requests, and queue element storage. `worker_stack_count`/`worker_stack_bytes`
and `worker_queue_requested_bytes`/`worker_queue_capacity` expose the worker
charges and item limits. The dataset-owned encoded cache is reported
separately by capacity/resident/high-water and excluded because plans may share
it. Resource and boolean exactness fields distinguish deterministic requested
bytes from unavailable allocator size-class/metadata, thread guard-page, and
measured RSS bytes; ABI boolean values are restricted to zero or one.

`cugeo_raster_dataset_read_many_v1` is synchronous and preflights the entire
request array, exact versioned records, result capacity, plan identity/schema,
destination extents before modifying destination pixels. Writable samples and
forbidden input/output overlaps are caller preconditions without runtime alias
validation. Result capacity may exceed request count; only the exact
request-count prefix is used and the tail is untouched. Preflight failure
returns a non-success code without pixel mutation. Exact-size result/receipt
records follow the normal versioned-output initialization rule described
above.

The C receipt includes deterministic requested storage for its successful
preflight/marshalling path: one checked, aligned allocation containing the
request-count-scaled Rust-request and Rust-result regions.
This execution-call allocation is attributed to the Rust global allocator and
is outside the reusable native plan budget. Its requested size is exact;
allocator size classes/metadata are neither exact nor measured. The Python
facade's ctypes request/result/receipt arrays are instead retained by its
reusable `ReadBatchPlan` wrapper and are reported separately by benchmark
evidence.

`cugeo_raster_read_batch_cancellation` is a thread-safe, one-way flag created,
signalled, and null-safely released by its three named functions. It is checked
before and between atomic sub-batches, never inside one. Cancellation returns
success with a `CANCELLED` receipt. Ordered request statuses identify every
completed/cancelled request; `completed_prefix` is only the longest leading
run of `COMPLETED` values because a deduplicating component may contain
noncontiguous positions. A runtime I/O failure does not scatter its atomic
component: its requests are `FAILED`, earlier committed work remains
`COMPLETED`, unstarted work remains `PENDING`, and the populated partial
results/`FAILED` receipt accompany a non-success return and `cugeo_raster_error`
diagnostic. The complete scheduling and metric definitions are in
[Same-dataset native batch reads](read-many.md).

Batch `read_amplification` is deduplicated `stored_bytes / requested_bytes`.
Plan information describes the complete batch. A receipt describes committed
completed sub-batches and has no amplification value exactly when its
`requested_bytes` is zero; Rust/Python use `None`, while C uses
`has_read_amplification == 0`.
Receipt stage timings are saturating nanosecond wall-clock observations summed
over synchronous sub-batches: `storage_read_time_ns` covers encoded-cache
lookup/copy and positional storage reads (including native parallel waits),
`decode_endian_predictor_time_ns` covers the decode/endian/predictor stage
(native materialization and applicable endian work; unsupported predictor
lanes fail), and `scatter_conversion_time_ns` covers writes
and reported layout conversion into caller destinations. They are diagnostics,
not a promise that their sum equals end-to-end call latency.

### Advanced symbols (`A`)

- Retained TIFF codec preparation: `cugeo_raster_dataset_prepare_nvtiff`
  consumes an open dataset, selected image and optional zero-based external
  mask band. It returns the existing prepared owner and source-dtype packed
  metadata with a null data pointer. Native source facts select the original
  retained file and physical IFD; optional resource pairs use the existing
  nvTIFF pool. Rust exposes `NvTiffPrepared::from_dataset` and C++ exposes
  `io::nvtiff::prepared::from_dataset`. Missing nvTIFF or an unqualified source
  returns Unsupported (2); malformed selection and resource exhaustion remain
  InvalidArgument (1) and Buffer (3). See [TIFF codec sources](cuda-masks.md#retained-tiff-codec-sources).
- TIFF known native payload queries: `cugeo_raster_nvtiff_prepared_record_cost`
  and `cugeo_raster_nvtiff_window_record_cost` return
  `cugeo_raster_nvtiff_record_cost`. Rust prepared owners return
  `NvTiffRecordCost`; C++ prepared owners expose `record_cost()`. These
  queries use captured descriptors without CUDA/SDK work or slot acquisition.
  See [TIFF codec sources](cuda-masks.md#retained-tiff-codec-sources) for charge
  scope, shared identities and exclusions.
- Atmospheric operations: `cugeo_raster_sen2cor_lut_decode`,
  `cugeo_raster_sen2cor_lut_upload`, `cugeo_raster_sen2cor_lut_sample_cuda`,
  `cugeo_raster_radiative_terms_normalize_cuda`, `cugeo_raster_ddv_workspace_bytes`,
  `cugeo_raster_ddv_retrieve_cuda`, `cugeo_raster_l1b_to_reflectance_cuda`,
  `cugeo_raster_toa_to_surface_cuda`, and `cugeo_raster_encode_l2a_cuda`.
  Decode and workspace query work on the host; CUDA operations export
  unsupported stubs in builds without CUDA.
- Normalized atmospheric tables: `cugeo_raster_atmospheric_lut_create`,
  `cugeo_raster_atmospheric_lut_release`, `cugeo_raster_atmospheric_lut_staging_bytes`,
  `cugeo_raster_atmospheric_lut_prepare_cuda`,
  `cugeo_raster_atmospheric_lut_prepare_device_cuda`,
  `cugeo_raster_atmospheric_lut_prepared_release`,
  `cugeo_raster_atmospheric_lut_prepared_staging_bytes`,
  `cugeo_raster_atmospheric_lut_sample_cuda`, and
  `cugeo_raster_toa_to_surface_native_cuda`.
- Terrain correction and validity: `cugeo_raster_surface_correction_workspace_bytes`,
  `cugeo_raster_surface_correction_cuda`, `cugeo_raster_terrain_coefficients_cuda`,
  `cugeo_raster_terrain_illumination_cuda`, and `cugeo_raster_quality_validity_cuda`.
- Spatial geometry: `cugeo_raster_surface_geometry_plan_create`,
  `cugeo_raster_surface_geometry_plan_info`, `cugeo_raster_surface_geometry_plan_release`,
  `cugeo_raster_surface_geometry_prepare_cuda`,
  `cugeo_raster_surface_geometry_prepared_release`,
  `cugeo_raster_surface_geometry_execute_cuda`,
  `cugeo_raster_surface_geometry_workspace_bytes`, and
  `cugeo_raster_surface_geometry_resource_path`.
- Source geometry and coefficient sampling: `cugeo_raster_source_illumination_workspace_bytes`,
  `cugeo_raster_source_illumination_cuda`, `cugeo_raster_surface_field_sampler_create`,
  `cugeo_raster_surface_field_sampler_release`,
  `cugeo_raster_surface_field_sampler_workspace_bytes`, and
  `cugeo_raster_surface_field_sampler_sample_cuda`.
- Host layout copy: `cugeo_raster_layout_copy_host_v1` and the five-function
  `cugeo_raster_prepared_layout_copy_host_*_v1` owner family.
- CUDA layout copy: `cugeo_raster_layout_cuda_prepare_v1`,
  `cugeo_raster_layout_cuda_prepared_destroy_v1`,
  `cugeo_raster_layout_cuda_enqueue_v1`,
  `cugeo_raster_layout_cuda_execution_query_v1`,
  `cugeo_raster_layout_cuda_execution_wait_v1`,
  `cugeo_raster_layout_cuda_execution_receipt_v1`,
  `cugeo_raster_layout_cuda_execution_destroy_v1`, and the
  `cugeo_raster_cuda_bip_allocation_*_v1` owner family.
- Experimental RMM resource adapter:
  `cugeo_raster_memory_resource_create_rmm_v1` and
  `cugeo_raster_memory_resource_get_rmm_info_v1`. These are additive helpers over
  the public bounded-resource owner; they do not install a process-global or
  default RMM resource.
- Generic nvTIFF device reads: `cugeo_raster_dataset_plan_device_reads_v1`;
  `cugeo_raster_device_read_plan_get_info_v1`,
  `cugeo_raster_device_read_plan_explain_v1`,
  `cugeo_raster_device_read_plan_close_v1`,
  `cugeo_raster_device_read_plan_prepare_v1`,
  `cugeo_raster_device_read_plan_prepare_pool_v1`, and
  `cugeo_raster_device_read_plan_release`;
  `cugeo_raster_device_read_prepared_enqueue_v1`,
  `cugeo_raster_device_read_prepared_close_v1`, and
  `cugeo_raster_device_read_prepared_release`;
  `cugeo_raster_device_read_pool_get_info_v1`,
  `cugeo_raster_device_read_pool_configure_default_v1`,
  `cugeo_raster_device_read_pool_explain_v1`,
  `cugeo_raster_device_read_pool_enqueue_v1`,
  `cugeo_raster_device_read_pool_close_v1`, and
  `cugeo_raster_device_read_pool_release`; and
  `cugeo_raster_device_read_execution_query_v1`,
  `cugeo_raster_device_read_execution_wait_v1`,
  `cugeo_raster_device_read_execution_explain_v1`,
  `cugeo_raster_device_read_execution_pool_receipt_v1`,
  `cugeo_raster_device_read_execution_close_v1`, and
  `cugeo_raster_device_read_execution_release`. This is a public experimental
  advanced family; no automatic default selects it, and it does not attribute
  total foreign memory.
- Affine CUDA: `cugeo_raster_prepare_cuda`, `cugeo_raster_prepared_release`,
  `cugeo_raster_prepared_close_v1`,
  `cugeo_raster_warp_cuda_enqueue`, `cugeo_raster_execution_query`,
  `cugeo_raster_execution_wait`, `cugeo_raster_execution_close_v1`,
  `cugeo_raster_execution_release`.
- CRS reprojection: `cugeo_raster_reproject_plan_create`,
  `cugeo_raster_reproject_plan_release`, `cugeo_raster_reproject_plan_close_v1`,
  `cugeo_raster_reproject_plan_explain`,
  `cugeo_raster_reproject_host`, `cugeo_raster_reproject_plan_cuda_scratch_bytes`,
  `cugeo_raster_reproject_prepare_cuda`, `cugeo_raster_reproject_prepared_release`,
  `cugeo_raster_reproject_prepared_close_v1`,
  `cugeo_raster_reproject_cuda_enqueue`, `cugeo_raster_reproject_execution_query`,
  `cugeo_raster_reproject_execution_wait`,
  `cugeo_raster_reproject_execution_close_v1`,
  `cugeo_raster_reproject_execution_release`.
  `cugeo_raster_reproject_prepare_cuda` requires a nonzero `maximum_pixels` no
  larger than the destination grid. It reserves the reusable cugeo-proj workspace
  for that active-tile capacity; enqueue rejects a larger destination tile
  before submitting any CUDA work.
- Sensor and terrain: `cugeo_raster_rpc_parse_gdal_field`, `cugeo_raster_rpc_metadata_from_gdal`,
  `cugeo_raster_sensor_model_create_rpc`,
  `cugeo_raster_sensor_model_rpc_values`,
  `cugeo_raster_sensor_model_release`, `cugeo_raster_sensor_model_close_v1`,
  `cugeo_raster_sensor_model_explain`,
  `cugeo_raster_sensor_model_ground_to_pixel`,
  `cugeo_raster_terrain_plan_create_raster`, `cugeo_raster_terrain_plan_release`,
  `cugeo_raster_terrain_plan_close_v1`,
  `cugeo_raster_terrain_plan_explain`.
- Host/CUDA orthorectification: `cugeo_raster_orthorect_plan_create`,
  `cugeo_raster_orthorect_plan_release`, `cugeo_raster_orthorect_plan_close_v1`,
  `cugeo_raster_orthorect_plan_explain`,
  `cugeo_raster_orthorect_plan_scratch_bytes`,
  `cugeo_raster_orthorect_geometry_host`, `cugeo_raster_orthorect_sample_host`,
  `cugeo_raster_orthorect_host`, `cugeo_raster_orthorect_prepare_cuda`,
  `cugeo_raster_orthorect_prepared_release`, `cugeo_raster_orthorect_prepared_close_v1`,
  `cugeo_raster_orthorect_cuda_scratch_bytes`,
  `cugeo_raster_orthorect_geometry_cuda_enqueue`,
  `cugeo_raster_orthorect_geometry_query`, `cugeo_raster_orthorect_geometry_wait`,
  `cugeo_raster_orthorect_geometry_result`,
  `cugeo_raster_orthorect_geometry_close_v1`,
  `cugeo_raster_orthorect_geometry_release`,
  `cugeo_raster_orthorect_sample_cuda_enqueue`,
  `cugeo_raster_orthorect_execution_query`,
  `cugeo_raster_orthorect_execution_close_v1`,
  `cugeo_raster_orthorect_execution_wait`,
  `cugeo_raster_orthorect_execution_result`,
  `cugeo_raster_orthorect_cuda_result_transfer_bytes`,
  `cugeo_raster_orthorect_execution_release`.
- File orthorectification: `cugeo_raster_orthorect_file_plan_open`,
  `cugeo_raster_orthorect_file_plan_release`, `cugeo_raster_orthorect_file_plan_close_v1`,
  `cugeo_raster_orthorect_file_plan_explain`,
  `cugeo_raster_orthorect_host_buffers_create`,
  `cugeo_raster_orthorect_host_buffers_release`,
  `cugeo_raster_orthorect_host_buffers_close_v1`,
  `cugeo_raster_orthorect_host_buffers_retained_bytes`,
  `cugeo_raster_orthorect_cancellation_create`,
  `cugeo_raster_orthorect_cancellation_cancel`,
  `cugeo_raster_orthorect_cancellation_release`,
  `cugeo_raster_orthorect_cancellation_close_v1`,
  `cugeo_raster_orthorect_file_execute_host`,
  `cugeo_raster_orthorect_file_execute_cuda`,
  `cugeo_raster_orthorect_file_execution_receipt`,
  `cugeo_raster_orthorect_file_execution_close_v1` or the legacy
  `cugeo_raster_orthorect_file_execution_release`. The execute call initializes its
  output handle to null for pre-execution validation failures, but can return a
  non-null partial receipt on success or on execution/runtime/cancellation
  failure. C callers inspect and close a non-null execution handle on every
  return, including error returns.
- Host temporal reduction/composition: `cugeo_raster_reducer_create`,
  `cugeo_raster_reducer_release`, `cugeo_raster_reducer_close_v1`,
  `cugeo_raster_reducer_explain`, `cugeo_raster_composite_plan_create`,
  `cugeo_raster_composite_plan_release`, `cugeo_raster_composite_plan_close_v1`,
  `cugeo_raster_composite_plan_explain`, `cugeo_raster_composite_plan_state_bytes`,
  `cugeo_raster_composite_plan_tiles`, `cugeo_raster_composite_host_begin`,
  `cugeo_raster_composite_host_accumulate`, `cugeo_raster_composite_host_next_pass`,
  `cugeo_raster_composite_host_finalize`, `cugeo_raster_composite_host_receipt`,
  `cugeo_raster_composite_host_session_release`,
  `cugeo_raster_composite_host_session_close_v1`.
- CUDA temporal composition: `cugeo_raster_composite_prepare_cuda`,
  `cugeo_raster_composite_prepared_close_v1`,
  `cugeo_raster_composite_prepared_release`,
  `cugeo_raster_composite_cuda_state_layout`, `cugeo_raster_composite_cuda_begin`,
  `cugeo_raster_composite_cuda_session_accumulate`,
  `cugeo_raster_composite_cuda_next_pass`,
  `cugeo_raster_composite_cuda_session_finalize`,
  `cugeo_raster_composite_cuda_session_status`,
  `cugeo_raster_composite_cuda_cancel`,
  `cugeo_raster_composite_cuda_session_close_v1`,
  `cugeo_raster_composite_cuda_session_release`,
  `cugeo_raster_composite_execution_query`,
  `cugeo_raster_composite_execution_wait`,
  `cugeo_raster_composite_execution_close_v1`,
  `cugeo_raster_composite_execution_release`.
- nvImageCodec: `cugeo_raster_decode_nvimagecodec`,
  `cugeo_raster_decode_nvimagecodec_window`,
  `cugeo_raster_nvimagecodec_decode_explain`,
  `cugeo_raster_nvimagecodec_decode_query`,
  `cugeo_raster_nvimagecodec_decode_wait`,
  `cugeo_raster_nvimagecodec_decode_close_v1`,
  `cugeo_raster_nvimagecodec_decode_release`.
- JPEG2000 source: `cugeo_raster_jpeg2000_source_open_v1`,
  `cugeo_raster_jpeg2000_source_info_v1`,
  `cugeo_raster_jpeg2000_source_georeference_v1`,
  `cugeo_raster_jpeg2000_source_read_device_v1`,
  `cugeo_raster_jpeg2000_source_read_many_device_v1`,
  `cugeo_raster_jpeg2000_source_close_v1`, and
  `cugeo_raster_jpeg2000_source_release`. Source inspection is feature-independent.
  Scalar comparator reads return the existing
  `cugeo_raster_nvimagecodec_decode` execution handle. A null window means the
  full image; a supplied window must be nonempty and in bounds. Builds without
  `nvimagecodec` retain only the scalar decode call as an unsupported stub.
  The batch call is a synchronous advanced (`A`) entry point with versioned
  options, stacked-output, and receipt records. It preflights every window and
  the complete caller-owned CUDA span, then either deduplicates native codec
  tiles and gathers their chips or decodes crossing windows as independent
  direct-nvJPEG2000 ROIs. Its receipt makes lane count, arena reuse, blocking
  wave waits, transfers, scratch high-water marks, and lack of fallback
  explicit. Feature-absent builds retain it as an unsupported stub.
  The receipt reports logical `requested_bytes` and `output_bytes` in the
  destination dtype. `decoded_bytes` counts each actual tile or ROI decode in
  the source dtype. `known_flags` uses
  `cugeo_raster_jpeg2000_batch_known_v1` to identify available optional facts.
  `native_capacity_bytes` in its options bounds retained/requested arena,
  mapping and callback-observed codec device allocations across both banks,
  including replacement overlap. Omission inherits immutable Pool N; an explicit
  different value is InvalidArgument.
  Caller output, compressed/pinned host storage and unknown foreign/runtime
  memory are excluded. Capacity exhaustion returns `CUGEO_RASTER_RESOURCE_LIMIT` (8).
  Receipt native retained bytes cover this aggregate at completion; native
  peak bytes cover the pool's lifetime. Mapping bytes cover both banks at completion.

Prepared direct JPEG2000 owners retain the shared Pool and an immutable bounded
compressed snapshot, without reserving a Slot. Each enqueue takes a caller
stream and claims one Slot. Scalar and affine options select a Pool explicitly
or resolve the native context default. Optional resource overrides validate the
actual configured pair. Omitted scratch limits inherit immutable Pool policy;
conflicting limits are code 1. Provider failures preserve typed errors and never
select standalone allocation. Execution receipts report effective capacities
and cumulative aggregate resource facts. No source-private decoder cache runs.
A preparation's own live execution is code 1; shared contention is successful
no-submit with owned availability. Python returns None or waits for admission
outside lifecycle locks with `wait_for_slot=True`. Query/wait retain the claim;
successful execution close observes the SDK reuse boundary before releasing it.
Initial configured N admission has the same successful no-submit meaning for
asynchronous source operations. Synchronous default lookup and preparation wait
on the actual admission's change generation, then retry the normal factory.
Configuration replacement and terminal shutdown wake waiters on the old owner.
No registry or lifecycle lock spans that wait, and no additional N is reserved.
The backend-neutral Rust records remain available without a codec feature, and
feature-absent C symbols return safe unsupported errors.
See [prepared JPEG2000 lifecycle](jpeg2000-prepared-lifecycle.md) and the
executable `config/jpeg2000-prepared-contract-v1.json` contract.
The additive composed family is
`cugeo_raster_jpeg2000_affine_prepare_device_v1`,
`cugeo_raster_jpeg2000_affine_prepared_receipt_v1`,
`cugeo_raster_jpeg2000_affine_prepared_enqueue_v1`,
`cugeo_raster_jpeg2000_affine_execution_query_v1`,
`cugeo_raster_jpeg2000_affine_execution_wait_v1`,
`cugeo_raster_jpeg2000_affine_execution_get_receipt_v1`, and paired fallible-close
and void-release functions. Its opaque prepared/execution handles and four
versioned records are `A`; feature-absent builds export safe unsupported
stubs. The outer options copy optional ordered one-based output band indexes.
Decode and affine sampling use all source bands. A nonidentity selection
requires caller-owned full-band sampled scratch and gathers the requested
bands on the same stream. One downstream completion covers decode, sampling
and any gather.
`cugeo_raster_jpeg2000_window_prepare_device` consumes an ordinary read
request, interpolation, selected discard level and an optional
`const cugeo_raster_window*` destination rectangle. NULL selects the whole
normalized output. A supplied rectangle is copied and must be nonempty,
contained in that output and within the exact half-center range. The native
plan preserves the global map and uses the rectangle's integer origin when
sampling. It returns these same prepared/execution owners, admitting ordinary
default stream sentinels as well as explicit streams. Preparation and execution
receipts report the actual `destination_window` separately and carry
`cugeo_raster_read_sampling_grid`: optional original read geometry, selected
source dimensions, the selected-grid destination-to-source map and executed
interpolation. The native sample-value normalizer owns source-dtype nodata/fill
conversion; the native automatic discard selector consumes finite effective
spans before selected-grid sampling admission. Their feature-independent C
entry points are `cugeo_raster_normalize_read_sample_values` and
`cugeo_raster_jpeg2000_auto_discard_level`.
- nvTIFF: `cugeo_raster_nvtiff_pool_configure_v1`,
  `cugeo_raster_nvtiff_pool_trim_v1`, `cugeo_raster_nvtiff_pool_shutdown_v1`,
  `cugeo_raster_prepare_nvtiff`, `cugeo_raster_nvtiff_prepared_close_v1`,
  `cugeo_raster_nvtiff_prepared_release`,
  `cugeo_raster_decode_nvtiff_prepared`,
  `cugeo_raster_decode_nvtiff_prepared_window`, `cugeo_raster_decode_nvtiff`,
  `cugeo_raster_decode_nvtiff_window`, `cugeo_raster_nvtiff_decode_explain`,
  `cugeo_raster_nvtiff_decode_query`, `cugeo_raster_nvtiff_decode_wait`,
  `cugeo_raster_nvtiff_decode_close_v1`,
  `cugeo_raster_nvtiff_decode_release`, `cugeo_raster_nvtiff_window_prepare`,
  `cugeo_raster_nvtiff_window_enqueue`, `cugeo_raster_nvtiff_window_query`,
  `cugeo_raster_nvtiff_window_wait`, `cugeo_raster_nvtiff_window_prepared_close`,
  `cugeo_raster_nvtiff_window_close`.

The TIFF scalar sampling owner takes an already-open ordinary raster-source
handle and retains that native dataset through preparation and each returned
execution. Closing or refreshing the ordinary source and replacing or unlinking
its pathname does not change those retained pixels or source facts. Wholly
outside executions retain the source without acquiring a decoder. The source
handle owns one shared dataset; retained references do not copy metadata or
sidecars. The boxed handle stores an Arc value and its shared allocation stores
the dataset. Arc control and allocator overhead are outside byte receipts.

The owner consumes the same native read geometry and
`cugeo_raster_decode_sampling_io` as JPEG2000. Its
`cugeo_raster_nvtiff_window_receipt` contains the actual map, decoded ROI,
scratch descriptor, stream/context, compute completion and caller capacities.
Foreign codec transfers and allocations are unknown. Pointer-to-pointer close
consumes its owner only after successful cleanup; failed close retains every
lease for retry. A wholly outside request uses zero decode scratch and no codec
submission. The C++ `nvtiff_window_prepared` and `nvtiff_window_execution` facade
in `read.hpp` exposes these owners and receipts.

Advanced layout, allocation, and compute records are
`cugeo_raster_layout_copy_io_v1`, `cugeo_raster_layout_copy_receipt_v1`,
`cugeo_raster_cuda_owner_v1`, `cugeo_raster_layout_cuda_options_v1`,
`cugeo_raster_layout_cuda_io_v1`, `cugeo_raster_layout_cuda_receipt_v1`,
`cugeo_raster_cuda_bip_allocation_options_v1`,
`cugeo_raster_cuda_bip_allocation_info_v1`,
`cugeo_raster_prepared_layout_copy_options_v1`,
`cugeo_raster_prepared_layout_copy_memory_v1`,
`cugeo_raster_prepared_layout_copy_receipt_v1`, and
`cugeo_raster_compute_receipt_v1`.

CUDA layout-copy preparation borrows one-based band indexes for the prepare
call. A null map with count zero selects every source band. A mapped copy
retains one uploaded UInt32 index per output band and orders subsequent
streams on its upload event. The first successful mapped submission reports
the map's allocation and host transfer bytes.

The experimental RMM records are
`cugeo_raster_rmm_resource_options_v1` and `cugeo_raster_rmm_resource_info_v1`.
The public experimental device-read records are
`cugeo_raster_device_read_backend_policy_v1`,
`cugeo_raster_device_read_destination_spec_v1`,
`cugeo_raster_device_read_request_spec_v1`, `cugeo_raster_device_read_request_v1`,
`cugeo_raster_device_read_result_v1`, `cugeo_raster_device_read_plan_info_v1`,
`cugeo_raster_device_read_prepare_options_v1`,
`cugeo_raster_device_read_prepare_receipt_v1`,
`cugeo_raster_device_read_pool_member_v1`,
`cugeo_raster_device_read_pool_options_v1`,
`cugeo_raster_device_read_pool_info_v1`,
`cugeo_raster_device_read_pool_receipt_v1`, and
`cugeo_raster_device_read_receipt_v1`. Other advanced concrete records are
`cugeo_raster_reproject_options`,
`cugeo_raster_rpc_model_v1`, `cugeo_raster_terrain_options_v1`,
`cugeo_raster_orthorect_options_v1`, `cugeo_raster_terrain_io_v1`,
`cugeo_raster_orthorect_tile_v1`, `cugeo_raster_geometry_result_v1`,
`cugeo_raster_orthorect_result_v1`, `cugeo_raster_orthorect_io_v1`,
`cugeo_raster_orthorect_file_options_v1`,
`cugeo_raster_orthorect_file_output_v1`, `cugeo_raster_reducer_options_v1`,
`cugeo_raster_composite_options_v1`, `cugeo_raster_composite_tile_v1`,
`cugeo_raster_candidate_v1`, `cugeo_raster_composite_output_v1`,
`cugeo_raster_composite_cuda_tile_v1`,
`cugeo_raster_composite_cuda_layout_v1`,
`cugeo_raster_composite_cuda_begin_v1`,
`cugeo_raster_composite_cuda_candidate_v1`,
`cugeo_raster_composite_cuda_output_v1`, `cugeo_raster_composite_cuda_status_v1`, and
`cugeo_raster_composite_compute_receipt_v2`.

Advanced opaque handles are `cugeo_raster_prepared_layout_copy_host`,
`cugeo_raster_layout_cuda_prepared`, `cugeo_raster_layout_cuda_execution`,
`cugeo_raster_cuda_bip_allocation`, `cugeo_raster_prepared`, `cugeo_raster_execution`,
`cugeo_raster_nvimagecodec_decode`, `cugeo_raster_nvtiff_decode`,
`cugeo_raster_nvtiff_prepared`, `cugeo_raster_reproject_plan`,
`cugeo_raster_reproject_prepared`, `cugeo_raster_reproject_execution`,
`cugeo_raster_sensor_model`, `cugeo_raster_terrain_plan`, `cugeo_raster_orthorect_plan`,
`cugeo_raster_orthorect_prepared`, `cugeo_raster_orthorect_geometry`,
`cugeo_raster_orthorect_execution`, `cugeo_raster_orthorect_file_plan`,
`cugeo_raster_orthorect_file_execution`, `cugeo_raster_orthorect_cancellation`,
`cugeo_raster_orthorect_host_buffers`, `cugeo_raster_reducer`,
`cugeo_raster_composite_plan`, `cugeo_raster_composite_host_session`,
`cugeo_raster_composite_prepared`, `cugeo_raster_composite_cuda_session`,
`cugeo_raster_composite_execution`, and the public experimental
`cugeo_raster_device_read_plan`, `cugeo_raster_device_read_prepared`,
`cugeo_raster_device_read_pool`, and `cugeo_raster_device_read_execution`.

Advanced enum types are `cugeo_raster_reducer_kind`, `cugeo_raster_key_direction`,
`cugeo_raster_time_preference`, `cugeo_raster_ordinal_preference`,
`cugeo_raster_accumulation_precision`, `cugeo_raster_output_precision`,
`cugeo_raster_variance_mode`, `cugeo_raster_scene_order_policy`,
`cugeo_raster_duplicate_scene_policy`, `cugeo_raster_upstream_failure_policy`,
`cugeo_raster_candidate_status`, `cugeo_raster_composite_pixel_status`,
`cugeo_raster_terrain_dtype`,
`cugeo_raster_terrain_unit`, `cugeo_raster_terrain_vertical_reference`,
`cugeo_raster_file_decoder_backend`, `cugeo_raster_orthorect_compute_backend`,
`cugeo_raster_orthorect_allocator`, `cugeo_raster_orthorect_buffer_policy`, and
`cugeo_raster_sensor_result`. The public experimental device-read enums are
`cugeo_raster_device_read_backend`, `cugeo_raster_device_read_status`, and
`cugeo_raster_device_read_pool_policy`; the `NVIMAGECODEC` backend enumerator is
reserved for additive ABI growth and is rejected as unsupported by the
planner. Their declared enumerator values, plus the
`CUGEO_RASTER_COMPOSITE_PRODUCT_*` bit values, are frozen as part of ABI v1.

The table below is a selected semantic guide to public enumerators and flag
constants. The generated
[constant/enum snapshot](../tests/abi/snapshots/constants-enums.txt) is the
exhaustive numeric inventory.

| Type/group | Public values |
| --- | --- |
| `cugeo_raster_error_code` | `CUGEO_RASTER_SUCCESS`, `CUGEO_RASTER_INVALID_ARGUMENT`, `CUGEO_RASTER_UNSUPPORTED`, `CUGEO_RASTER_BUFFER_ERROR`, `CUGEO_RASTER_IO_ERROR`, `CUGEO_RASTER_CUDA_UNAVAILABLE`, `CUGEO_RASTER_CUDA_ERROR`, `CUGEO_RASTER_WOULD_BLOCK`, `CUGEO_RASTER_RESOURCE_LIMIT`, `CUGEO_RASTER_INTERNAL_ERROR` |
| `cugeo_raster_dtype` | `CUGEO_RASTER_UINT8`, `CUGEO_RASTER_UINT16`, `CUGEO_RASTER_FLOAT32`, `CUGEO_RASTER_FLOAT64` |
| `cugeo_raster_interpolation` | `CUGEO_RASTER_NEAREST`, `CUGEO_RASTER_BILINEAR` |
| `cugeo_raster_pixel_status` | `CUGEO_RASTER_PIXEL_VALID`, `CUGEO_RASTER_PIXEL_OUTSIDE_SOURCE`, `CUGEO_RASTER_PIXEL_SOURCE_NODATA`, `CUGEO_RASTER_PIXEL_COORDINATE_FAILURE`, `CUGEO_RASTER_PIXEL_TERRAIN_FAILURE`, `CUGEO_RASTER_PIXEL_SENSOR_FAILURE` |
| `cugeo_raster_container_format` | `CUGEO_RASTER_CONTAINER_UNKNOWN`, `CUGEO_RASTER_CONTAINER_CLASSIC_TIFF`, `CUGEO_RASTER_CONTAINER_BIG_TIFF` |
| `cugeo_raster_byte_order` | `CUGEO_RASTER_BYTE_ORDER_UNKNOWN`, `CUGEO_RASTER_BYTE_ORDER_LITTLE`, `CUGEO_RASTER_BYTE_ORDER_BIG` |
| `cugeo_raster_image_role` | `CUGEO_RASTER_IMAGE_ROLE_UNKNOWN`, `CUGEO_RASTER_IMAGE_ROLE_BASE`, `CUGEO_RASTER_IMAGE_ROLE_OVERVIEW`, `CUGEO_RASTER_IMAGE_ROLE_MASK`, `CUGEO_RASTER_IMAGE_ROLE_IMAGE` |
| `cugeo_raster_sample_type_v1` / tagged `cugeo_raster_native_sample_type` | `CUGEO_RASTER_SAMPLE_UNKNOWN`, `CUGEO_RASTER_SAMPLE_UINT8`, `CUGEO_RASTER_SAMPLE_UINT16`, `CUGEO_RASTER_SAMPLE_INT16`, `CUGEO_RASTER_SAMPLE_INT32`, `CUGEO_RASTER_SAMPLE_FLOAT32`, `CUGEO_RASTER_SAMPLE_FLOAT64`, `CUGEO_RASTER_SAMPLE_UNSUPPORTED` |
| `cugeo_raster_planar_configuration` | `CUGEO_RASTER_PLANAR_UNKNOWN`, `CUGEO_RASTER_PLANAR_CONTIGUOUS`, `CUGEO_RASTER_PLANAR_SEPARATE`, `CUGEO_RASTER_PLANAR_OTHER` |
| `cugeo_raster_compression` | `CUGEO_RASTER_COMPRESSION_UNKNOWN`, `CUGEO_RASTER_COMPRESSION_NONE`, `CUGEO_RASTER_COMPRESSION_LZW`, `CUGEO_RASTER_COMPRESSION_JPEG`, `CUGEO_RASTER_COMPRESSION_DEFLATE`, `CUGEO_RASTER_COMPRESSION_JPEG2000`, `CUGEO_RASTER_COMPRESSION_ZSTD`, `CUGEO_RASTER_COMPRESSION_OTHER` |
| `cugeo_raster_photometric` | `CUGEO_RASTER_PHOTOMETRIC_UNKNOWN`, `CUGEO_RASTER_PHOTOMETRIC_WHITE_IS_ZERO`, `CUGEO_RASTER_PHOTOMETRIC_BLACK_IS_ZERO`, `CUGEO_RASTER_PHOTOMETRIC_RGB`, `CUGEO_RASTER_PHOTOMETRIC_PALETTE`, `CUGEO_RASTER_PHOTOMETRIC_MASK`, `CUGEO_RASTER_PHOTOMETRIC_SEPARATED`, `CUGEO_RASTER_PHOTOMETRIC_YCBCR`, `CUGEO_RASTER_PHOTOMETRIC_CIELAB`, `CUGEO_RASTER_PHOTOMETRIC_ICCLAB`, `CUGEO_RASTER_PHOTOMETRIC_ITULAB`, `CUGEO_RASTER_PHOTOMETRIC_CFA`, `CUGEO_RASTER_PHOTOMETRIC_LOGL`, `CUGEO_RASTER_PHOTOMETRIC_LOGLUV`, `CUGEO_RASTER_PHOTOMETRIC_OTHER` |
| `cugeo_raster_block_layout` | `CUGEO_RASTER_BLOCK_LAYOUT_UNKNOWN`, `CUGEO_RASTER_BLOCK_LAYOUT_STRIPS`, `CUGEO_RASTER_BLOCK_LAYOUT_TILES` |
| `cugeo_raster_pixel_interpretation` | `CUGEO_RASTER_PIXEL_INTERPRETATION_ABSENT`, `CUGEO_RASTER_PIXEL_INTERPRETATION_AREA`, `CUGEO_RASTER_PIXEL_INTERPRETATION_POINT`, `CUGEO_RASTER_PIXEL_INTERPRETATION_UNSUPPORTED` |
| `cugeo_raster_crs_kind` | `CUGEO_RASTER_CRS_NONE`, `CUGEO_RASTER_CRS_GEOGRAPHIC_EPSG`, `CUGEO_RASTER_CRS_PROJECTED_EPSG`, `CUGEO_RASTER_CRS_USER_DEFINED`, `CUGEO_RASTER_CRS_UNSUPPORTED` |
| `cugeo_raster_io_backend` | `CUGEO_RASTER_IO_BACKEND_UNAVAILABLE`, `CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF`, `CUGEO_RASTER_IO_BACKEND_NVTIFF`, `CUGEO_RASTER_IO_BACKEND_NVIMAGECODEC` |
| `cugeo_raster_residency` | `CUGEO_RASTER_RESIDENCY_UNKNOWN`, `CUGEO_RASTER_RESIDENCY_HOST`, `CUGEO_RASTER_RESIDENCY_PINNED_HOST`, `CUGEO_RASTER_RESIDENCY_CUDA_DEVICE` |
| `cugeo_raster_layout_class` | `CUGEO_RASTER_LAYOUT_UNKNOWN`, `CUGEO_RASTER_LAYOUT_BIP`, `CUGEO_RASTER_LAYOUT_BIL`, `CUGEO_RASTER_LAYOUT_BSQ`, `CUGEO_RASTER_LAYOUT_STRIDED` |
| `cugeo_raster_layout_detail` | `CUGEO_RASTER_LAYOUT_DETAIL_UNKNOWN`, `CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIP`, `CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BIP`, `CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIL`, `CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BIL`, `CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BSQ`, `CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BSQ`, `CUGEO_RASTER_LAYOUT_DETAIL_SINGLE_BAND_PACKED`, `CUGEO_RASTER_LAYOUT_DETAIL_GENERAL_STRIDED` |
| `cugeo_raster_io_strategy` | `CUGEO_RASTER_IO_STRATEGY_UNKNOWN`, `CUGEO_RASTER_IO_STRATEGY_UNAVAILABLE`, `CUGEO_RASTER_IO_STRATEGY_DIRECT_PREAD`, `CUGEO_RASTER_IO_STRATEGY_DIRECT_PREADV_SCATTER`, `CUGEO_RASTER_IO_STRATEGY_BOUNDED_ROW_STAGING`, `CUGEO_RASTER_IO_STRATEGY_BOUNDED_CHUNK_CACHE`, `CUGEO_RASTER_IO_STRATEGY_BOUNDED_CACHE_AND_ROW_STAGING`, `CUGEO_RASTER_IO_STRATEGY_BOUNDED_CHUNK_STAGING` |
| `cugeo_raster_color_interpretation` | `CUGEO_RASTER_COLOR_UNKNOWN`, `CUGEO_RASTER_COLOR_GRAY`, `CUGEO_RASTER_COLOR_RED`, `CUGEO_RASTER_COLOR_GREEN`, `CUGEO_RASTER_COLOR_BLUE`, `CUGEO_RASTER_COLOR_ALPHA`, `CUGEO_RASTER_COLOR_PALETTE`, `CUGEO_RASTER_COLOR_UNDEFINED` |
| `cugeo_raster_metadata_value_status` | `CUGEO_RASTER_METADATA_ABSENT`, `CUGEO_RASTER_METADATA_PRESENT`, `CUGEO_RASTER_METADATA_UNSUPPORTED` |
| `cugeo_raster_read_backend_policy` | `CUGEO_RASTER_READ_BACKEND_AUTO`, `CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF` |
| `cugeo_raster_read_request_status` | `CUGEO_RASTER_READ_PENDING`, `CUGEO_RASTER_READ_COMPLETED`, `CUGEO_RASTER_READ_CANCELLED`, `CUGEO_RASTER_READ_FAILED` |
| `cugeo_raster_read_batch_completion` | `CUGEO_RASTER_READ_BATCH_COMPLETE`, `CUGEO_RASTER_READ_BATCH_CANCELLED`, `CUGEO_RASTER_READ_BATCH_FAILED` |
| `cugeo_raster_read_batch_memory_resource` | `CUGEO_RASTER_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR`, `CUGEO_RASTER_READ_BATCH_MEMORY_SYSTEM_THREAD_STACK` |
| `cugeo_raster_device_read_backend` | `CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF`, `CUGEO_RASTER_DEVICE_READ_BACKEND_NVIMAGECODEC` (ABI growth only; the planner rejects it as unsupported) |
| `cugeo_raster_device_read_status` | `CUGEO_RASTER_DEVICE_READ_PENDING`, `CUGEO_RASTER_DEVICE_READ_SUBMITTED`, `CUGEO_RASTER_DEVICE_READ_COMPLETED`, `CUGEO_RASTER_DEVICE_READ_CANCELLED_BEFORE_SUBMIT`, `CUGEO_RASTER_DEVICE_READ_UNSUPPORTED`, `CUGEO_RASTER_DEVICE_READ_BATCH_INCOMPATIBLE`, `CUGEO_RASTER_DEVICE_READ_CAPACITY_EXHAUSTED`, `CUGEO_RASTER_DEVICE_READ_WOULD_BLOCK`, `CUGEO_RASTER_DEVICE_READ_BACKEND_REJECTED`, `CUGEO_RASTER_DEVICE_READ_DECODE_FAILED` |
| `cugeo_raster_device_read_pool_policy` | `CUGEO_RASTER_DEVICE_READ_POOL_EXPLICIT_ROUND_ROBIN` |
| image property flags | `CUGEO_RASTER_IMAGE_REDUCED_RESOLUTION`, `CUGEO_RASTER_IMAGE_MASK`, `CUGEO_RASTER_IMAGE_TILED`, `CUGEO_RASTER_IMAGE_HOST_READ_SUPPORTED` |
| conversion flags | `CUGEO_RASTER_CONVERSION_ENDIAN`, `CUGEO_RASTER_CONVERSION_PREDICTOR`, `CUGEO_RASTER_CONVERSION_LAYOUT`, `CUGEO_RASTER_CONVERSION_DTYPE`, `CUGEO_RASTER_CONVERSION_COLOR`, `CUGEO_RASTER_CONVERSION_RADIOMETRIC` |
| `cugeo_raster_sensor_result` | `CUGEO_RASTER_SENSOR_RESULT_SUCCESS`, `CUGEO_RASTER_SENSOR_RESULT_OUTSIDE_FOOTPRINT`, `CUGEO_RASTER_SENSOR_RESULT_NUMERICAL_FAILURE` |
| `cugeo_raster_terrain_dtype` | `CUGEO_RASTER_TERRAIN_INT16`, `CUGEO_RASTER_TERRAIN_INT32`, `CUGEO_RASTER_TERRAIN_FLOAT32`, `CUGEO_RASTER_TERRAIN_FLOAT64` |
| `cugeo_raster_terrain_unit` | `CUGEO_RASTER_TERRAIN_UNIT_UNKNOWN`, `CUGEO_RASTER_TERRAIN_UNIT_METRE`, `CUGEO_RASTER_TERRAIN_UNIT_FOOT` |
| `cugeo_raster_terrain_vertical_reference` | `CUGEO_RASTER_TERRAIN_VERTICAL_UNKNOWN`, `CUGEO_RASTER_TERRAIN_VERTICAL_WGS84_ELLIPSOID`, `CUGEO_RASTER_TERRAIN_VERTICAL_ORTHOMETRIC` |
| `cugeo_raster_file_decoder_backend` | `CUGEO_RASTER_FILE_DECODER_NATIVE_TIFF`, `CUGEO_RASTER_FILE_DECODER_NVTIFF`, `CUGEO_RASTER_FILE_DECODER_NVIMAGECODEC` |
| `cugeo_raster_orthorect_compute_backend` | `CUGEO_RASTER_ORTHORECT_COMPUTE_HOST`, `CUGEO_RASTER_ORTHORECT_COMPUTE_CUDA` |
| `cugeo_raster_orthorect_allocator` | `CUGEO_RASTER_ORTHORECT_ALLOCATOR_RUST_GLOBAL`, `CUGEO_RASTER_ORTHORECT_ALLOCATOR_CALLER_DEVICE` |
| `cugeo_raster_orthorect_buffer_policy` | `CUGEO_RASTER_ORTHORECT_BUFFERS_LIBRARY_REUSABLE`, `CUGEO_RASTER_ORTHORECT_BUFFERS_CALLER_REUSABLE` |
| `cugeo_raster_reducer_kind` | `CUGEO_RASTER_REDUCER_FIRST_VALID`, `CUGEO_RASTER_REDUCER_LAST_VALID`, `CUGEO_RASTER_REDUCER_PER_BAND_MIN`, `CUGEO_RASTER_REDUCER_PER_BAND_MAX`, `CUGEO_RASTER_REDUCER_SUM`, `CUGEO_RASTER_REDUCER_COUNT`, `CUGEO_RASTER_REDUCER_MEAN`, `CUGEO_RASTER_REDUCER_VARIANCE`, `CUGEO_RASTER_REDUCER_STANDARD_DEVIATION`, `CUGEO_RASTER_REDUCER_ARGMIN`, `CUGEO_RASTER_REDUCER_ARGMAX`, `CUGEO_RASTER_REDUCER_BEST_PIXEL`, `CUGEO_RASTER_REDUCER_MAXIMUM_INDEX`, `CUGEO_RASTER_REDUCER_EXACT_QUANTILE`, `CUGEO_RASTER_REDUCER_MEDOID`, `CUGEO_RASTER_REDUCER_GAP_FILL` |
| reducer policy enums | `CUGEO_RASTER_KEY_MINIMIZE`, `CUGEO_RASTER_KEY_MAXIMIZE`, `CUGEO_RASTER_TIME_EARLIER`, `CUGEO_RASTER_TIME_LATER`, `CUGEO_RASTER_TIME_IGNORE`, `CUGEO_RASTER_ORDINAL_LOWER`, `CUGEO_RASTER_ORDINAL_HIGHER`, `CUGEO_RASTER_ACCUMULATION_CHECKED_U64`, `CUGEO_RASTER_ACCUMULATION_FLOAT64`, `CUGEO_RASTER_OUTPUT_NATIVE`, `CUGEO_RASTER_OUTPUT_FLOAT64`, `CUGEO_RASTER_VARIANCE_POPULATION`, `CUGEO_RASTER_VARIANCE_SAMPLE` |
| composite policy enums | `CUGEO_RASTER_SCENE_ORDER_CALLER`, `CUGEO_RASTER_SCENE_ORDER_STRICT_ORDINAL`, `CUGEO_RASTER_DUPLICATE_SCENES_ALLOW`, `CUGEO_RASTER_DUPLICATE_SCENES_REJECT`, `CUGEO_RASTER_UPSTREAM_FAILURE_COLLAPSE`, `CUGEO_RASTER_UPSTREAM_FAILURE_RETAIN` |
| `cugeo_raster_candidate_status` | `CUGEO_RASTER_CANDIDATE_VALID`, `CUGEO_RASTER_CANDIDATE_MASKED`, `CUGEO_RASTER_CANDIDATE_OUTSIDE_SOURCE`, `CUGEO_RASTER_CANDIDATE_SOURCE_NODATA`, `CUGEO_RASTER_CANDIDATE_COORDINATE_FAILURE`, `CUGEO_RASTER_CANDIDATE_TERRAIN_FAILURE`, `CUGEO_RASTER_CANDIDATE_SENSOR_FAILURE`, `CUGEO_RASTER_CANDIDATE_SOURCE_FAILURE` |
| `cugeo_raster_composite_pixel_status` | `CUGEO_RASTER_COMPOSITE_VALID`, `CUGEO_RASTER_COMPOSITE_NO_OBSERVATIONS`, `CUGEO_RASTER_COMPOSITE_NUMERICAL_FAILURE`, `CUGEO_RASTER_COMPOSITE_MASKED`, `CUGEO_RASTER_COMPOSITE_OUTSIDE_SOURCE`, `CUGEO_RASTER_COMPOSITE_SOURCE_NODATA`, `CUGEO_RASTER_COMPOSITE_COORDINATE_FAILURE`, `CUGEO_RASTER_COMPOSITE_TERRAIN_FAILURE`, `CUGEO_RASTER_COMPOSITE_SENSOR_FAILURE`, `CUGEO_RASTER_COMPOSITE_SOURCE_FAILURE` |
| composite product flags | `CUGEO_RASTER_COMPOSITE_PRODUCT_SCENE_ID`, `CUGEO_RASTER_COMPOSITE_PRODUCT_TIMESTAMP`, `CUGEO_RASTER_COMPOSITE_PRODUCT_SCENE_ORDINAL`, `CUGEO_RASTER_COMPOSITE_PRODUCT_SELECTED_KEY`, `CUGEO_RASTER_COMPOSITE_PRODUCT_UNCERTAINTY` |

### Record layouts

The LP64 size, alignment and every field offset of each public record are in
`tests/abi/snapshots/layout-lp64.txt`; `tools/test-abi.sh` checks them against
the compiled header.

### Implementation-detail C/C++ symbols (`ID`)

The following are compiled bridges, not public `libcugeo_raster` client entry
points:

- `include/cugeo/raster/cuda.h`: `cugeo_raster_cuda_generate_grid_coordinates`,
  `cugeo_raster_cuda_enqueue`, `cugeo_raster_cuda_event_query`,
  `cugeo_raster_cuda_event_wait`, `cugeo_raster_cuda_event_release`,
  `cugeo_raster_cuda_error_string`; records `CugeoRasterCudaParams` and
  `CugeoRasterGridParams`; enum `cugeo_raster_cuda_coordinate_status_mode`.
- `include/cugeo/raster/orthorect_cuda.h`:
  `cugeo_raster_ortho_cuda_abi_version`, `cugeo_raster_ortho_cuda_generate_grid`,
  `cugeo_raster_ortho_cuda_sample_dem_i16`,
  `cugeo_raster_ortho_cuda_sample_dem_i32`,
  `cugeo_raster_ortho_cuda_sample_dem_f32`,
  `cugeo_raster_ortho_cuda_sample_dem_f64`,
  `cugeo_raster_ortho_cuda_evaluate_rpc00b`,
  `cugeo_raster_ortho_cuda_adjust_roi_origin`,
  `cugeo_raster_ortho_cuda_bounds_scratch_bytes`,
  `cugeo_raster_ortho_cuda_reduce_bounds`,
  `cugeo_raster_ortho_cuda_reduce_sample_status`; records
  `cugeo_raster_ortho_grid_params_v1`, `cugeo_raster_ortho_dem_params_v1`,
  `cugeo_raster_ortho_rpc_params_v1`, `cugeo_raster_ortho_roi_adjust_params_v1`,
  `cugeo_raster_ortho_bounds_result_v1`, `cugeo_raster_ortho_bounds_result_v2`,
  `cugeo_raster_ortho_bounds_params_v1`, `cugeo_raster_ortho_bounds_params_v2`,
  `cugeo_raster_ortho_sample_status_result_v1`, and
  `cugeo_raster_ortho_sample_status_params_v1`; enums
  `cugeo_raster_ortho_dem_interpolation`, `cugeo_raster_ortho_detail_status`, and
  `cugeo_raster_ortho_public_pixel_status`; and their constants are bridge details.
- `include/cugeo/raster/composite_cuda.h`:
  `cugeo_raster_composite_cuda_initialize`,
  `cugeo_raster_composite_cuda_validate_status`,
  `cugeo_raster_composite_cuda_accumulate`,
  `cugeo_raster_composite_cuda_radix_histogram`,
  `cugeo_raster_composite_cuda_radix_select`,
  `cugeo_raster_composite_cuda_begin_medoid_selection`,
  `cugeo_raster_composite_cuda_medoid_accumulate`,
  `cugeo_raster_composite_cuda_finalize`; records `CugeoRasterCompositeCudaState`,
  `CugeoRasterCompositeCudaCandidate`, `CugeoRasterCompositeCudaInitializeParams`,
  `CugeoRasterCompositeCudaStatusValidationParams`,
  `CugeoRasterCompositeCudaAccumulateParams`, `CugeoRasterCompositeCudaRadixParams`,
  `CugeoRasterCompositeCudaMedoidParams`, `CugeoRasterCompositeCudaOutput`, and
  `CugeoRasterCompositeCudaFinalizeParams`; and all bridge constants are
  implementation details.
- Codec adapter `*_impl` functions in `kernels/io/` are implementation
  details. `cugeo_raster_npp_affine_u16` is an unmangled symbol not declared by
  `include/cugeo/raster/raster.h`; it and `cugeo_raster_npp_affine_u16_impl` belong to the
  isolated NPP comparison and are implementation details.

## C++ surface inventory

`surface_reflectance.hpp` wraps LUT upload/sampling, radiative normalization,
DDV workspace/retrieval, device quality masks, terrain illumination/correction,
L1B calibration, inversion and output encoding over
C raster descriptors and the same explicit-stream contract.

`include/cugeo/raster/raster.hpp` is the public header-only C++20 facade. Its portable
move-only RAII owners are `cugeo::raster::dataset`, `read_batch_plan`,
`read_cancellation`, and `affine_warp`; its non-owning memory vocabulary is
`raster_view<T>`/`raster_view_mut<T>`, `const_bytes`, and `mutable_bytes`.
`window`, `read_request_spec`, `read_request`, `read_policy`,
`read_batch_outcome`, `error`, and `read_batch_error` complete the portable
host dataset/read/batch/warp surface. Typed metadata, plan, result, and receipt
aliases retain the C ABI-v1 record layouts. These items are `A`.

`error_code` has a header-only `std::error_code` category and
`make_error_code` integration. `read_backend_policy` names only the qualified
automatic/native-TIFF host choices. The `cugeo::raster::io` aliases for
`backend_policy`, `read_policy`, `read_batch_plan`, and `read_cancellation`
group that already-public advanced read-many surface without adding owners or
exposing codec-specific experiments. These items are `A`.

`read_request_spec` and `read_request` are direct aliases of their C records;
their typed `make_*` factories provide checked construction. Planning and
execution pass contiguous caller arrays through without a C++ marshalling
allocation. The exception-based facade requires exceptions and does not
support `-fno-exceptions`.

The facade is not a compiled C++ ABI and adds no exported symbols. C++20/CUDA
code may continue to consume the `extern "C"` declarations from
`include/cugeo/raster/raster.h`; that use is `SF` or `A` according to the underlying C
item and is not deprecated.

The operation-specific headers under `include/cugeo/raster/` are public entry
points into the same inline facade. The other C headers directly under
`include/` are included by cugeo-raster's CUDA translation units and remain `ID`.
`kernels/cuda/npp.h` is also `ID`. Ordinary C++ callers do not need
CUDA or NVIDIA codec headers unless they explicitly include
`cugeo/raster/cuda_driver.hpp` for `CUcontext`/`CUstream` conversion helpers.

The facade also supplies dedicated move-only lifetime types for every existing
public prepared/session/CUDA-execution family. `cugeo::raster::cuda` groups layout,
allocation, affine, reprojection, orthorectification, and composite owners;
`cugeo::raster::memory`, `cugeo::raster::composite`, and `cugeo::raster::ortho` contain the
corresponding host owners. Scalar codec forcing is isolated under
`cugeo::raster::io::nvtiff` and `cugeo::raster::io::nvimagecodec`, so no foreign codec
type enters the general namespace. Query and wait remain fallible; close
maps directly to each family's C drain boundary and retains retryable C handles
on failure without materializing optional results. A `noexcept` destructor is
a last-resort drain and terminates if the C ABI can prove neither completion
nor safe release. `native_handle()` is borrowed and never transfers ownership.
Backend-private codec-allocator and nvImageCodec multi-ROI handles
remain absent. This does not exclude the public C++ bounded-memory-resource
owner or its separately gated experimental RMM construction/introspection
helpers. Typed `cuda_context_ref` and `cuda_stream_ref` prevent accidental
interchange. A context reference rejects a null context; stream requirements
belong to each operation, and file reads accept CUDA default streams. `resource_lease`
retains a bounded set of caller-supplied C++ allocation owners through
successful execution close. `cugeo::raster::io::jpeg2000` wraps source inspection,
direct decode, and decode-plus-affine prepared/execution lifecycles without
choosing a backend or allocating output.
These header-only wrappers are `A`; the support and qualification state of each
operation remains that of its underlying C symbol. See
[the C++20 facade](cpp-api.md).

The public generic device-read C handles are wrapped only as
`cugeo::raster::io::nvtiff::device_read_plan`, `device_read_prepared`,
`device_read_execution`, and `device_read_pool`. Plan construction forces
`CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF`, disables fallback and subbatch splitting,
and accepts the exact pointer-free C specification array. Preparation and
enqueue pass exact generic resource, admission, request, result, and receipt
records without a C++ destination allocation or layout conversion. Prepared,
pool, and execution close retain their pointer-to-pointer C handles on failure;
their destructors terminate if last-resort cleanup fails. These wrappers are
`A`; their C/C++ ABI/lifecycle rails and the exact two-stream
correctness/capacity/backpressure/lifetime rail are qualified. No nvTIFF
library type or private nvImageCodec multi-ROI type is exposed, and no
automatic backend, pool-size, concurrency, or performance default is implied.

## Python export inventory

The optional `cugeo.raster.extensions.sentinel2.surface_reflectance` module exposes
`AtmosphericCoefficients`, `AtmosphericLUT`, `BandCalibration`, `RadiativeTerms`, `Sen2CorLUT`,
`SurfaceGeometryPlan`, `SurfaceGeometryPrepared`, `SurfaceGeometryFields`,
`VisibilityResult`, `read_sen2cor_lut`, `visibility_workspace_bytes`,
`retrieve_visibility`, `quality_validity`, `terrain_illumination`,
`SurfaceFieldSampler`, `source_illumination`, `source_illumination_workspace_bytes`,
`terrain_coefficients`, `correction_workspace_bytes`, `correct_surface`, `l1b_to_reflectance`,
`toa_to_surface` and `encode_l2a`.
Import it explicitly; it adds no CuPy dependency and is outside the package-root
export list.

The package root has no compatibility aliases. `cugeo.raster.__version__` is
public but is not included in `__all__`.

The literal root inventory is: `Affine`, `BoundingBox`, `CRS`, `ColorInterp`,
`CugeoRasterError`, `DType`, `DatasetReadPending`, `DatasetReader`,
`DatasetWriteReceipt`, `DatasetWriter`, `Layout`, `MaskFlags`,
`OrthorectificationPlan`, `OrthorectificationReceipt`,
`OrthorectificationResult`, `OverviewPolicy`, `Profile`, `RasterWriteProfile`, `DatasetWriteBudget`, `Reducer`,
`RpcGridProposal`, `Sentinel2Band`, `Sentinel2Conversion`, `Sentinel2Product`,
`Sentinel2Radiometry`, `Sentinel2SourceOffset`, `Sentinel2SourceOffsetState`,
`TemporalComposite`, `UnsupportedError`, `cuda`, `diagnostics`, `errors`, `io`,
`lowlevel`, `open`, `orthorectify`, `plan_rpc_grid`, `rpc`, `transform`, `warp`, `warp_affine`,
and `windows`. `cugeo.raster.diagnostics` additionally re-exports
`OrthorectificationReceipt`.

`cugeo.raster.rpc.RPC` is the ordinary detached RPC00B metadata value.
`DatasetReader.rpcs`, `Georeference.rpcs` and `RasterWriteProfile.rpcs` share
its named fields and conversions. Native `RpcMetadata` owns finite tag doubles
or an embedded text domain independently of executable `RpcModel` admission.
`RpcMetadata::geotiff_tag()` returns `None` for text-only metadata; C numeric
query counts are zero for that representation even when `has_rpc` is true.
The metadata catalog carries its complete text. Frozen Python metadata stores
an immutable snapshot and creates detached mutable RPC values on access. Its C adapters
parse detached GDAL fields and extract tag metadata without creating a model.
Descriptor `cugeo_raster_rpc_model_v1.flags` bit 0 selects admission of
finite detached metadata, returning Unsupported for an executable-domain gap;
zero flags retain raw-model validation. Unknown bits remain invalid.
The [RPC contract](rpc-contract.md) defines optional error encoding and the
separate converter/extraction defaults.

The orthorectification receipt reports the exact caller device-arena capacity
and caller allocation-call count separately. cugeo-proj workspace capacity is unknown,
never zero; its conservative workspace upper bound has a separate field.
The total operation allocation count and measured device high water therefore
remain `None` for the CUDA route. `retained_host_bytes` and the total operation
allocation count also remain `None` for the host route: native peak-live bytes
include caller/transient storage, while native allocation growth counts only
the reusable staging buffers rather than all facade allocations.

`DatasetReader.submit` returns `DatasetReadPending` for full native-resolution
single-component UInt8/UInt16 JPEG2000 reads into caller-owned CUDA output, or
`None` when its bounded queue is busy. The pending owner exposes `query`,
`complete`, and `close`; consumers observe completion before accessing output.
`DatasetReadPending` is also exported from `cugeo.raster.io`. Ordinary JPEG2000
`read` waits for completion before returning.

Typed dataset metadata, batch values, policies, results, and statuses live
under `cugeo.raster.io`. `Resampling` lives under `cugeo.raster.enums`.
`DatasetReadReceipt` is defined in `cugeo.raster.io` with the owning operation
and re-exported from `cugeo.raster.diagnostics`. Its frozen
fields are `route`, `storage`, `parser`, `codec`, `image_index`,
`source_window`, `source_bands`, `output_shape`, `output_layout`,
`output_residency`, `resampling`, `fallback`, `synchronized`, `wait_count`,
`storage_read_bytes`, `decoded_bytes`, `output_bytes`, `caller_output_bytes`,
`allocated_output_bytes`, `hidden_copy_bytes`, `host_to_device_bytes`, `device_to_host_bytes`,
`device_to_device_bytes`, `transient_host_bytes`, `retained_host_bytes`,
`device_scratch_capacity_bytes`, `pinned_scratch_capacity_bytes`,
`device_scratch_high_water_bytes`, `pinned_scratch_high_water_bytes`,
`foreign_device_capacity_bytes`, `foreign_device_high_water_bytes`,
`foreign_pinned_capacity_bytes`, `foreign_pinned_high_water_bytes`,
`operation_allocation_count`, `intermediate_device_capacity_bytes`,
`intermediate_device_allocation_count`,
`decoded_pixel_host_round_trip_bytes`,
`device_allocator_calls_may_block_host`,
`device_allocator_calls_may_synchronize_device`, `host_controller_wait_ns`,
`total_time_ns`, `memory_accounting`, `decoder_partitions_requested`,
`decoder_partitions_effective`, `overview_policy`,
`source_resolution_level`, `source_resolution_shape`, `resampling_executed`,
`requested_window`, `effective_window`, `coverage_window`,
`destination_to_source`, `decode_window`, `sampling_destination_to_source`, and
`executed_sampling`;
optional byte/count facts use `None` only for unknown or unexposed facts.
Explicit host lifecycle owners and `copy_layout` live under
`cugeo.raster.lowlevel`. CUDA lifecycle and bounded-memory owners live under
`cugeo.raster.cuda`; codec-specific owners live under `cugeo.raster.io.nvtiff`,
`cugeo.raster.io.nvimagecodec`, and `cugeo.raster.io.jpeg2000`. The latter exports
`Jpeg2000AffinePrepared` and `Jpeg2000AffineExecution` as its advanced composed
ownership path. Receipts and observable result/status records live
under `cugeo.raster.diagnostics`, including `CandidateStatus`,
`CompositePixelStatus`, `CompositeResult`, `DatasetReadReceipt`,
`OrthorectifyResult`,
`SensorEvaluation`, `SensorResult`, `LayoutCopyResult`,
`PreparedLayoutCopyResult`, and `PreparedLayoutCopyRoute`.
`PreparedLayoutCopyPolicy` lives with its owning operation under
`cugeo.raster.lowlevel`. These namespace exports are the implementation objects,
not duplicate wrappers.

`DatasetReader.iter_chips` accepts keyword-only `indexes=None` and `out_dtype=None`.
It yields NCHW views, retaining C=1 for integer selection.
Packing is derived from strides; axis-presentation keywords are absent.

Underscore-prefixed ctypes records/helpers remain internal details even where
tests compare them with C record sizes. The namespace contract test freezes
the literal root and canonical inventories, verifies removed advanced roots are
absent, and runs plain and star imports with warnings treated as errors.

## Surface reflectance

Use `cugeo.raster.extensions.sentinel2.surface_reflectance.toa_to_surface` when an external provider
has supplied atmospheric transfer coefficients for a Sentinel-2 band. The
operation inverts the homogeneous Lambertian relation
`toa = p + t * surface / (1 - s * surface)`, where `p` is path reflectance,
`t` is total transmission and `s` is spherical albedo. Coefficients and TOA must
share gas-absorption and Earth–Sun normalization conventions.

Pass rank-two Float32 or Float64 CUDA inputs with positive strides; input
precisions may differ. Each coefficient axis must match the TOA grid or have
length one. The writable Float32 output must match the TOA shape and overlap
none of the inputs. The Python coefficient record requires a
surface-band label and nonempty provenance; B10 is excluded. The native
operation evaluates the supplied fields without interpreting band labels.

```python
from cugeo.raster.extensions.sentinel2.surface_reflectance import AtmosphericCoefficients, toa_to_surface

coefficients = AtmosphericCoefficients(
    band="B04",
    path_reflectance=path,
    transmission=transmission,
    spherical_albedo=albedo,
    provenance="caller-supplied atmospheric state and coefficient provider",
)
toa_to_surface(toa, coefficients, out=surface, stream=stream.ptr)
```

Here `toa`, `path`, `transmission`, `albedo` and `surface` are caller-owned
device arrays. Create a CUDA stream and establish input readiness
on it before calling. The Python adapter rejects arrays advertising a different
producer stream. The call waits for the supplied stream and returns `surface`.
It allocates no device memory and transfers no pixels.

Represent nodata and masked input pixels as NaN. Nonfinite inputs, negative
path reflectance, nonpositive transmission, albedo outside `[0, 1)`, and
nonfinite or nonpositive inversion denominators produce NaN. Finite negative
and above-one results remain unclipped. Empty grids and overlapping output
ranges are invalid arguments. Float64 outputs and multiband arrays are capability gaps.
A build without `cuda` returns unsupported.

### External LUTs and normalization

`read_sen2cor_lut(path, band=..., resolution=...)` validates external XDR bytes
in Rust and returns a NumPy Float32 lattice with shape `(7168, 6)`. The layout
is `[visibility, solar zenith, height, view zenith, azimuth, term]` with extents
`[8, 8, 8, 2, 7, 6]`. The six terms are path radiance, diffuse flux, beam flux,
direct transmittance, diffuse transmittance and spherical albedo. Radiance and
flux use SI spectral units at 1 AU; fluxes include upward total transmission.
Height nodes above 2.5 km extend linearly to 3.5 km.

Construct `Sen2CorLUT` with a path, band, resolution, spacecraft, caller-owned
packed Float32 CUDA `out` of that shape, and a `stream`. Construction
parses the file and uploads 172032 bytes. Its provenance records the exact source
SHA-256. Spacecraft and atmospheric selection are caller responsibilities;
files carry no embedded spacecraft identity. No tables are shipped or downloaded.

Construction waits for the supplied stream. Capture on that stream fails before
copying with `CUGEO_RASTER_CUDA_ERROR` (Python `CugeoRasterError`, code 6).
Other streams may be captured concurrently: upload temporarily relaxes only the
calling thread's capture interaction mode and restores it before returning.
A failed mode exchange aborts if the original or restored thread mode is
unestablished, including before copying. If a copy was attempted, errors return
only after stream completion is established; otherwise the process aborts before
temporary host storage can be released.

`lut.sample(..., out=fields, stream=...)` writes six disjoint caller-owned
Float32 device fields. Coordinate domains are visibility `[5,120]` km, solar
zenith `[0,70]` degrees, elevation >=0 km above sea level, view zenith `[0,10]`
degrees and relative azimuth `[0,180]` degrees, with 180 denoting backscatter.
Elevation above 3.5 km uses 3.5; invalid coordinates produce NaN in every term.
Coordinates broadcast to the output grid. Interpolation is multilinear, with
nonuniform visibility nodes. Sampling allocates and transfers no device data.

`terms.coefficients(irradiance, solar_zenith_deg, out=fields, stream=...)` writes
three disjoint dimensionless coefficient fields. Irradiance is finite positive
W m^-2 um^-1 at 1 AU. Solar zenith outside `[0,70]` produces NaN path and
transmission. No additional Earth–Sun distance factor is applied.

### DDV visibility

`retrieve_visibility` implements a bounded dark dense vegetation (DDV)
retrieval. Supply co-registered Float32 B04/B8A/B12 TOA, matching B04/B12
20/60 m LUTs, geometry, irradiances, initial/fallback visibility and pixel size.
The red/SWIR relationship is 0.5. SWIR upper thresholds progress through
0.05, 0.10 and 0.12 to seek 2% dark support. Eleven bisections over `[5,120]`
km generate bounded candidates. At least 1% bounded support is required before
applying the estimate. A separable reflect-boundary Gaussian smooths candidate
visibility with scene-mean filling, sigma `1000/pixel_size_m/6` and truncate 3.

Query `visibility_workspace_bytes(shape, pixel_size_m)` and supply a packed,
eight-byte-aligned UInt8 device array with shape `(1, bytes)`. Also supply
Float32 VIS `out` and UInt8 `support` arrays on the image grid. All writable
ranges must be disjoint. The operation allocates no device memory, uploads
Gaussian weights, and downloads 192 bytes of diagnostics. Image data stays
on the device; the call waits for the supplied stream.

| Support | Meaning |
| --- | --- |
| 0 | Invalid imagery or geometry |
| 1 | Bounded DDV candidate before smoothing |
| 2 | Scene-mean fill before smoothing |
| 3 | Explicit initial visibility used as fallback |

The returned `VisibilityResult.provenance` distinguishes applied DDV from
fallback and records the support counts, retrieved mean and applied statistics.
Its `used_ddv` flag and method report the native decision that selects the
field and support codes. Rust exposes this decision as
`VisibilityStatistics::used_ddv`; C and C++ return it as the fourth UInt64
counter, with value zero or one.
An empty valid domain reports `no_valid_pixels`; insufficient bounded support
reports `insufficient_bounded_ddv`. It supplies no CAMS fallback or automatic
water-vapour, ozone, profile or aerosol-type selection.

### Calibration and encoding

`quality_validity(planes, out=..., stream=...)` converts nine co-registered
UInt8 quality components into UInt8 validity. Components one through eight
must all be zero; component nine's cloud flag is retained. Positive strides
permit views into a BIP decode. The output is disjoint from all inputs.

`l1b_to_reflectance` consumes UInt16 corrected DN, `BandCalibration`, Float32
illumination `U*cos(solar_zenith)` and an explicit UInt8 quality-validity field.
The metadata's gain, radiometric offset and special codes are supplied by the
caller, together with the irradiance convention and provenance. Zero quality
validity, nodata/saturation codes and invalid illumination produce NaN. Quality
and illumination axes can broadcast. The native operation writes caller-owned
Float32 TOA without clipping and waits for the supplied stream.

Calibrate and correct physical reflectance before resampling. Use the existing
CUDA warp/reprojection or orthorectification operations to change the grid.
`encode_l2a` then quantizes Float32 surface reflectance into caller-owned UInt16
`out`: `round_ties_even(surface*quantification-offset)`, clamped to `[1,65535]`.
Nonfinite input becomes nodata zero. Quantification defaults to 10000 and offset
to -1000; callers matching a reference product must use its actual metadata.
No TOA-specific cap is applied and no SAFE container is generated.

### Terrain and adjacency correction

`terrain_illumination` consumes Float32 elevation in metres, solar zenith in
degrees and grid-relative solar azimuth in degrees. Supply positive column/row
spacing in metres and two disjoint Float32 outputs: illumination cosine and
sky factor. Angles broadcast to the elevation grid. Central differences use
one-sided boundaries and require both extents at least two; `gradient="horn"`
uses Horn derivatives with nearest boundary extension and accepts singleton
axes. Nonfinite gradient contributors or invalid angles produce NaN. Convert
true azimuth to grid azimuth before this call.

`correct_surface` consumes TOA, sampled `RadiativeTerms`, solar zenith, terrain
cosine and sky factor. Supply positive 1-AU irradiance, square pixel size in
metres, a correction mode and caller-owned Float32 output. Query
`correction_workspace_bytes(shape)` for packed UInt8 scratch `(1, bytes)`,
aligned to eight bytes: the requirement is 32 bytes per pixel. Every writable
range is disjoint from the others and all inputs. Geometry and radiative
fields broadcast; TOA matches the output grid. Positive strides are supported.

| Mode | Computation |
| --- | --- |
| `terrain` | Three terrain iterations with simultaneous spherical-albedo inversion |
| `adjacency` | Terrain correction followed by diffuse/direct adjacency correction |
| `sequential` | Three linear terrain iterations, adjacency, then spherical-albedo inversion |
| `weak-brdf` | Adjacency followed by an unclassified BRDF diagnostic |

Terrain iterations use finite normalized 500-metre box means; adjacency uses
a 2000-metre mean. Widths round ties to even, with a minimum of one pixel.
Filters use constant boundaries and Float32 axis passes. Processing a crop
truncates support; provide a halo when matching an interior of a larger image.
The three terrain iterations and adjacency can propagate neighborhood effects
through their combined footprints. The BRDF diagnostic uses exponent 1/3 for
B8A and 0.75 otherwise, clipped to `[0.22,1]`; it performs no classification.
Finite negative reflectance is retained and nonfinite results become NaN.
Both operations allocate and copy no device data and wait for the supplied
stream.

These operations do not implement operational Sen2Cor scene classification, water-vapour retrieval,
CAMS fallback or automatic atmospheric selection and scene processing.

## Raster write contract

[Metadata-complete raster writing](raster-writing.md) owns the write
contract: profile, validation, lifecycle and synchronization, backends,
metadata by format and receipt. The C and C++ calling rules are:

- The C ABI admits primitive keyed values with `cugeo_raster_writer_option`
  and `cugeo_raster_writer_value`, or a typed
  `cugeo_raster_raster_write_profile_v1`. A
  `cugeo_raster_writer_session_options` record selects host admission and
  reusable staging capacity. Creation copies borrowed profile arrays and text.
- `cugeo_raster_writer_session` owns completed mutations, close, abort/release
  and the retained final `cugeo_raster_raster_write_receipt_v1`. Release aborts;
  only successful close publishes. Mutation has no publication receipt.
- Host mutation passes stream zero; CUDA mutation passes an explicit
  `uintptr_t` stream. Every mutation supplies actual whole backing
  bytes separately from the native view's forward extent.
  Complete-image CUDA input admits positive sample-aligned strides. The native
  session uses encoder pitches/component pointers directly when possible and
  otherwise packs through the shared CUDA layout owner. Creation settings
  determine file storage independently of source strides.
- `cugeo_raster_writer_session_preflight_device` checks immutable CUDA
  capability and open-session state before a caller inspects its source
  descriptor. It leaves residency and staged pixels unchanged and performs
  no CUDA queries. Rust `preflight_device` and the C++ facade expose the same
  check; mutation still validates the actual source layout and backing.
- Fixed profile and budget getters copy native facts to caller-owned records.
  Band, overview and RPC query arrays follow the immutable specification;
  `cugeo_raster_writer_profile_info` and `cugeo_raster_writer_budget` carry no
  borrowed output pointers. Final receipts retain their close-time budget.
  `admission_control_known_bytes` is the shared gate's known control/table
  storage outside its working-byte capacity, excluding private standard-library
  allocation headers. `cugeo_raster_writer_device_facts` reports the native
  mapped allocation base/capacity, device and available device bytes under the
  current context; unknown extents are typed refusals.
  Host JPEG 2000 and CUDA writer packing `backend_resource_control_peak_bytes` report known native
  resource/record and Rust-inner storage admitted before construction.
  `backend_device_capacity_bytes` and `backend_device_peak_bytes` report its
  managed device limit and high water; CUDA pool/event internals and private
  allocation headers are excluded opaque costs.
- `cugeo_raster_writer_session_write_mask` takes one HW U8/byte-Boolean native
  source and an optional `cugeo_raster_read_geometry_request` window. It uses
  the session dimensions; boundless, resizing and fill modes are unsupported.
  Full and integral-window calls replace dataset validity synchronously.
  The final receipt separates mask encoded bytes/chunks and shared completion
  and resource waits. Mask budget fields distinguish disk use, known resource
  controls, managed device capacity and original registered pinned extent.
- The C++20 `raster_writer` is move-only and aborts on destruction. The existing
  `raster_write_plan` one-shot host and `cuda_stream_ref` overloads also use the
  session, require whole backing bytes and return its final receipt.
- Advanced Rust exposes `RasterWriteSession`, `RasterWriteBudget`,
  `RasterWriteOption` and `RasterWriteValue`. Its borrowed close result refers
  to the retained receipt or terminal structured error; drop aborts unpublished
  work. `Sentinel2Product::metadata()` and `Sentinel2Subdataset::metadata()`
  are fallible when owned catalog allocation fails. Image and JPEG 2000
  metadata getters borrow their results.

## Diagnostic JSON inventory

Every native JSON-returning API is an advanced diagnostic surface (`A`). The
field `schema_version` is the stable-floor discriminator (`SF`). Nested object
and array element fields are included below. Values such as timings, counters,
selected strategy, availability, and backend are observations, not promises
that a particular route will always be selected.

| Producer/schema | Fields (including nested fields) |
| --- | --- |
| capabilities | `schema_version`, `extensions`, `extensions.sentinel2`, `sentinel2_physical`, `sentinel2_physical.explicit_optional_preparation`, `sentinel2_physical.core_cuda`, `sentinel2_physical.qualified`, `host_core`, `pixel_contract`, `native_tiff`, `native_tiff_uncompressed_read`, `cuda`, `cuda_layout_copy`, `cuda_bip_allocation`, `sample_minimum_cuda`, `npp`, `nvimagecodec`, `nvjpeg2k`, `nvcomp`, `nvtiff`, `gds`, `rmm`, `device_read`, `cugeo_proj`, `cuda_reproject`, `native_geolocation_cuda`, `rpc00b`, `orthorect_host`, `orthorect_cuda`, `orthorect_file_host`, `temporal_composite_host`, `temporal_composite_cuda`, `dtypes`, `interpolation` |
| sensor model explain | `schema_version`, `kind`, `coefficient_count`, `has_explicit_footprint`, `input_order`, `output_coordinates` |
| affine plan explain | `schema_version`, `mapping`, `pixel_evaluation`, `boundary`, `nodata_policy`, `integer_rounding`, `source_shape`, `destination_shape`, `dtype`, `interpolation`, `source_nodata`, `output_fill`, `destination_to_source` |
| affine tile schedule | `schema_version`, `memory_model`, `tile_size`, `peak_estimated_bytes`, `tiles`; tile fields `destination`, `source`, `estimated_bytes` |
| reprojection plan explain (schema 2) | `schema_version`, `coordinate_backend`, `coordinate_modes`, `source_crs`, `destination_crs`, `source_shape`, `destination_shape`, `pixel_contract` |
| terrain plan explain (schema 2) | `schema_version`, `kind`, `grid_convention`, `shape`, `crs`, `dtype`, `interpolation`, `boundary`, `scale`, `offset`, `nodata`, `units`, `vertical_reference` |
| orthorectification plan explain (schema 2) | `schema_version`, `kind`, `source`, `destination`, `image`, `sensor`, `terrain`, `vertical_datum` (null, or `source_crs`, `target_crs`, `epoch`, `grid_directory`, and cugeo-proj's `operation` explanation), `host_geometry`, `cuda_geometry`; nested `shape`, `dtype`, `crs`, `transform`, `grid_convention`, `interpolation`, `source_nodata`, `output_fill`, `kind`, `coefficient_count`, `has_explicit_footprint`, plus all terrain fields above |
| raster-source metadata | `schema_version`, `backend`, `path`, `byte_order`, `bigtiff`, `width`, `height`, `bands`, `dtype`, `sample_type`, `transform`, `area_or_point`, `epsg`, `nodata`, `rpc`, `image_count`, `chunk_cache`, `images`; cache fields `capacity_bytes`, `resident_bytes`, `entries`, `hits`, `misses`, `evictions`; image fields `index`, `role`, `ifd_offset`, `width`, `height`, `bands`, `dtype`, `sample_type`, `bits_per_sample`, `sample_format`, `compression`, `compression_name`, `photometric`, `planar_configuration`, `orientation`, `predictor`, `tiled`, `host_read_supported`, `tile_width`, `tile_height`, `rows_per_strip`, `chunk_count`, `sub_ifd_count`; RPC fields (stored tag) `convention`, `pixel_reference`, `err_bias`, `err_random`, `line_offset`, `sample_offset`, `latitude_offset`, `longitude_offset`, `height_offset`, `line_scale`, `sample_scale`, `latitude_scale`, `longitude_scale`, `height_scale`, `line_numerator`, `line_denominator`, `sample_numerator`, `sample_denominator`; text-only RPC is `domain` containing the embedded key/string pairs |
| native TIFF read plan | `schema_version`, `operation`, `parser`, `backend`, `output_residency`, `executable`, `unsupported_reason`, `image_index`, `window`, `sample_type`, `storage_layout`, `compression`, `block_width`, `block_height`, `selected_chunks`, `selected_bytes`, `decoded_bytes`, `read_amplification`, `io_strategy`, `destination_layout`, `destination_layout_assumption`, `conversions`, `temporary_bytes`, `cached_selected_chunks`, `chunk_cache_capacity_bytes`, `chunk_cache_resident_bytes`, `chunk_cache_high_water_bytes`, `working_memory_high_water_bytes` |
| nvTIFF decode explain | `schema_version`, `storage`, `container_parser`, `codec_selection`, `output_residency`, `layout`, `source_window`, `setup_reused`, `allocator`, `host_submission_complete`, `device_complete` |
| generic device-read plan explain | `schema_version`, `backend`, `request_count`, `image_index`, `output_residency`, `output_layout_detail`, `sample_type`, `bands`, `allow_subbatches`, `conversion_bytes`, `fallback`, `logical_output_bytes`, `addressed_output_bytes`, `caller_output_capacity_bytes`, `planning_time_ns` |
| generic nvTIFF device-read execution explain | backend/resource/allocation diagnostics, support/decode/subbatch counts, logical/addressed/caller-capacity bytes, known/unknown transfer and storage values, plan/prepare/submission/completion timings, context, stream, and completion state; ordered request results remain available through `wait` |
| generic nvTIFF device-read chronology | `schema_version`, `operation_id`, six ordered phase records (`plan`, `codec-prepare`, `submit`, `decode`, `conversion-layout`, `completion`), authoritative execution receipt, and ordered request results; produced on demand without querying or synchronizing CUDA |
| four-scene sample-minimum receipt | `schema_version`, `backend`, `scene_count`, `kernel_launches`, active source/output/status bytes, zero intermediate/scratch/foreign/transfer/allocation facts, `fallback`, host submission time, and device completion |
| nvImageCodec decode explain | `schema_version`, `storage`, `container_parser`, `container`, `metadata_authority`, `codec`, `backend`, `codec_selection`, `output_residency`, `layout`, `conversion`, `fallback`, `source_window`, `processing_status`, `host_submission_complete`, `device_complete`; JPEG2000 reports `file`, `jp2|j2k`, `gmljp2|geojp2|none`, `jpeg2000`, `nvimagecodec/nvjpeg2000`, `device`, `pitched-bip`, `none`, and `false` respectively |
| reducer explain | `schema_version`, `kind`, `bands`, `dtype`, `fill`, `passes`, `candidate_order`, `invalid_policy`, `nonfinite_policy`, `signed_zero`, `integer_rounding`, `count_storage`, `replay_validation` |
| composite state layout | `schema_version`, `storage`, `tile`, `pixel_count`, `alignment`, `bytes`, `reducer_core_bytes`, `reducer_bytes`, `retained_upstream_status`, `effective_validity`, `workspace_hidden_bytes`; nested `offset`, `bytes` |
| composite plan explain | `schema_version`, `execution`, `scene_cube`, `output_shape`, `candidate_dtype`, `passes`, `scene_order`, `duplicate_scenes`, `upstream_failures`, `workspace_limit_bytes`, `pixel_contract` |
| composite tile plan | `schema_version`, `tile_width`, `tile_height`, `columns`, `rows`, `tile_count`, `workspace_bytes`, `workspace_alignment`, `memory_budget_bytes` |
| composite receipt | `schema_version`, `lifecycle`, `tile`, `required_passes`, `current_pass`, `passes_completed`, `candidate_submissions`, `primary_candidates`, `replay_candidates`, `candidate_pixel_submissions`, `accepted_candidate_pixels`, `output_valid_pixels`, `output_no_observations`, `output_numerical_failures`, `workspace_required_bytes`, `workspace_extent_bytes`, `rejections`; rejection fields `validity_mask`, `masked_status`, `outside_source`, `source_nodata`, `coordinate_failure`, `terrain_failure`, `sensor_failure`, `source_failure`, `collapsed_upstream_failure` |
| file orthorectification plan | `schema_version`, `kind`, `image_index`, `dem_image_index`, `preferred_tile`, `minimum_tile`, `budget_bytes`, `controller_creation`, `backends`, `allocator`, `buffer_policy`, `fallback`; backend fields `dem_decoder`, `image_decoder`, `geometry`, `sampler` |
| file orthorectification receipt | `schema_version`, `completion`, `budget_bytes`, `preferred_tile`, `minimum_tile`, `backends`, `allocator`, `buffer_policy`, `image_open`, `dem_open`, `completed_pixels`, `controller_creation`, `peak_live_bytes`, `allocation_growths`, `capacity_releases`, `host_to_device_bytes`, `device_to_host_bytes`, `fallback`, `tiles`, `planning_probe_count`; open fields `path`, `parser`, `elapsed_ns`; tile fields `tile`, `source_window`, `valid_pixels`, `failures`, `geometry`, `sampler`, `memory`, `allocation`, `synchronization`, `fallback`, `timings_ns`; failure fields `horizontal_coordinate`, `terrain_coordinate`, `terrain_coverage`, `terrain_nodata`, `terrain_vertical`, `sensor_footprint`, `sensor_numerical`, `source_coverage`, `source_nodata`; memory fields `payload_bytes`, `padding_bytes`, `peak_live_bytes`, `base_alignment`; allocation fields `source`, `growths`, `capacity_releases`, `retained_bytes`; timing fields `terrain_window`, `geometry`, `sampling` |
| composite file-pipeline explain | `schema_version`, `state`, `orchestration_role`, `execution`, `scene_cube`, `spill`, `fallback`, `gpu`, `gds`, `storage`, `container`, `decode`, `scene_count`, `passes`, `tile_size`, `tile_count`, `memory_budget_scope`, `memory_budget_bytes`, `peak_live_bytes`, `source_cache_capacity_bytes`, `aligned_candidate_scalar_sources`, `affine_candidate_scalar_sources`, `reprojected_candidate_scalar_sources`, `orthorectified_candidate_scalar_sources`, `aligned_device_file_executor`, `aligned_device_file_executor_reason`, `affine_device_file_executor_reason`, `reprojected_device_file_executor_reason`, `orthorectified_device_file_executor_reason`, `orthorect_adapter` |

For bounded file orthorectification, `OrthorectifyFilePlan::memory_info()`
returns the shared file controller's `io::HostMemoryInfo`. The plan's `explain()`
and host/device execution receipts expose those same typed facts as
`controller_creation`: the cap, retained input, overlap, retained requests,
construction peak, controls and admission counters. Opaque foreign storage
remains unknown. A receipt produced before successful execution preflight may
have no construction facts.

`source_memory_info()` and `source_creation` expose the internally opened
image and DEM source owners in that order. Each opens under the same cap
before allocating native metadata. DEM construction includes the retained
image, and controller construction includes both retained sources once.
Their individual transient peaks combine by maximum; their retained requests
overlap controller construction and execution.
The plan's DEM peak includes semantic and CRS validation, so it can differ
from a standalone bounded open of the same DEM.

Construction and execution use one cap. `peak_live_bytes` retains the shared
owner's known phase peaks and completed tile bounds, including admitted work
before failure and zero-work cancellation. Retained controller requests and the
bounded pending-wave queue remain charged during execution, in addition to the
active wave. Returned tile and probe records, their paths, conversion strings
and allocation breakdowns also remain charged while later waves execute.
`diagnostics` reports their retained requests and peak, including record-vector
replacement overlap and simultaneous execution storage. Each tile's
`diagnostic_retained_bytes` is the diagnostic storage retained before its wave.
Record storage is admitted before the corresponding output write. A refusal
returns the owning resource-limit error with completed tiles and probes intact;
unsubmitted output pixels and auxiliary values remain untouched.
`incomplete_dem_read` retains any attempted DEM read not attached to those
completed records; it does not claim that the read or its output tile completed.
Construction's transient peak is disjoint from execution and is
combined with its complete peak using a maximum. `FileWarpOptions::wave_queue_bytes`
reports the queue request for a nonempty destination grid without allocating it.
Detailed-to-basic device receipt conversion preserves
the construction facts. These are requested-storage facts, not process RSS or
a portable minimum cap.

Basic and detailed device execution allocate their selected record type
directly. Explicit conversion of an already returned detailed receipt is a
separately requested caller allocation, as is diagnostic JSON serialization.

For native nearest UInt8 imagery with a Float32 DEM, tile requests include the
public geometry scratch layout, a reusable decoded DEM/image buffer, native
row staging, status, validity and the addressed output span. DEM and imagery
reuse the decoded buffer across phases; their payloads are not summed as if
both remained live. Positive strides affect the output span even when only a
few pixels are written. A cap below construction demand refuses plan creation;
an otherwise valid plan whose minimum complete output tile's span exceeds the
cap returns the shared owner's resource-limit error before output mutation.

No JSON schema is the authority for typed metadata, plans, or receipts. The
dataset and read-plan serializers derive from the typed Rust model;
the C typed records are the programmatic ABI. In native read-plan JSON,
`destination_layout` is the broad stride-derived class,
`destination_layout_assumption` is the exact layout detail retained under its
compatibility key, `conversions` is an array of explicit conversion names, and
`temporary_bytes` is the transient-only peak while
`chunk_cache_high_water_bytes` is the retained-cache-only peak.
`working_memory_high_water_bytes` is their exact concurrent execution peak,
not necessarily their sum, and excludes caller-owned output.

## Golden naming examples

These examples show canonical names and ownership; they do not broaden format
or backend support. All four represent: open one dataset, read the same window
into caller-owned host memory, then close/release. The executable C and C++
golden programs additionally use the existing same-dataset native batch and
host affine-warp surfaces.

| Language | Compatibility spelling (`CA`) | Canonical spelling |
| --- | --- | --- |
| Rust | `let src = RasterSource::open(path)?; src.read_host(0, [x, y, w, h], &mut out)?;` | `Dataset::open`; `Dataset::plan_read`/`read_into` with `Window` and `RasterViewMut` under `cugeo_raster::io`/`cugeo_raster::memory` and the limited root |
| C | `cugeo_raster_dataset_open_v1`; `cugeo_raster_raster_source_read_host`; `cugeo_raster_dataset_release_v1` | typed `cugeo_raster_dataset_open_v1`; `cugeo_raster_dataset_plan_reads_v1`/`cugeo_raster_dataset_read_many_v1`; independent `cugeo_raster_plan_create`/`cugeo_raster_warp_host`; null-safe release functions |
| C++20 | the same C calls through `cugeo/raster/raster.h` | `cugeo::raster::dataset`, `cugeo::raster::window`, and non-owning `cugeo::raster::raster_view_mut<T>` in `cugeo/raster/raster.hpp` |
| Python | `with cugeo.raster.lowlevel.RasterSource(path) as src: src.read_into(out, cugeo.raster.windows.Window(x, y, w, h))` | `with cugeo.raster.open(path) as src: src.read(window=cugeo.raster.windows.Window(x, y, w, h), out=out)` |

The native same-dataset batch extension uses `Dataset`, `Window`,
`ReadRequestSpec`, `ReadRequest`, `ReadBatchPlan`, and `ReadResult` in Rust;
`cugeo_raster_dataset_plan_reads_v1`, `cugeo_raster_dataset_read_many_v1`, and the
versioned request/result/receipt records in C; and `RasterSource.plan_reads`,
`read_many`, and `read_many_into` in Python. The pointer-free plan is bound to
one open dataset instance and owns a bounded reusable workspace. Its complete
ordering, destination, cancellation, failure, and metric contract is specified
in [Same-dataset native batch reads](read-many.md).

The checked strict-C11 workflow is `examples/native.c`. It performs one native
batch execution into padded caller-owned BIP and BSQ buffers, checks exact
fixture pixels, ordered result IDs/statuses, untouched padding/result tail,
and identity-warp pixel statuses, then explicitly and null-safely releases all
three owners. `tools/test-c.sh` compiles it from the source tree and from a
staged installed header/shared library with strict warnings under each
available GCC/Clang family; `tools/test-wheel.sh` repeats the installed
consumer against wheel contents. The default-library checks reject a GDAL
runtime dependency. The workflow uses no internal codec batch or allocator.

## Shared JPEG2000 pools

The advanced Rust CUDA API exposes `Jpeg2000PoolConfig`, `Jpeg2000Pool`,
`Jpeg2000PoolAcquisition`, and `Jpeg2000PoolInfo`. The C ABI uses
`cugeo_raster_jpeg2000_pool_options_v1`, `cugeo_raster_jpeg2000_pool_info_v1`
and the opaque `cugeo_raster_jpeg2000_pool` handle. The C++ facade provides
`io::jpeg2000::pool`; Python provides `cugeo.raster.cuda.Jpeg2000Pool`.

Supply existing device and pinned `MemoryResource` owners with explicit positive
byte and allocation-record capacities. Creation captures the current context,
device, resource owners and lane policy without requiring a source or caller
stream. Decoder states, scratch, arena and mapping storage initialize on use.
An associated `MemoryAdmission` reserves the device capacity once for the
shared owner. Creation and first default lookup return an acquired owner or
successful would-block control result; clones do not reserve again.

`close` releases one handle. It does not stop other handles or retained pending
work. `shutdown` stops new acquisitions across the shared pool and wakes waiters;
retained work completes normally. `trim` retires idle storage, retaining the
configuration and admission reservation. Pending work through any alias makes
`trim` return InvalidArgument (code 1). Info reports resource-wide requested
bytes and record counts, independently of per-operation output facts.
`lane_ceiling` and `warmed_lanes` describe the scheduling population per bank.
`state_capacity` is twice the lane ceiling; `warmed_states` counts allocated
native decode states and `leased_states` counts current slot reservations.
Trimming bank storage preserves the native decoder owner and retained source
bindings. Only idle slots can retire.

`Jpeg2000Pool::resolve_output_admission` and
`cugeo_raster_jpeg2000_pool_resolve_output_admission_v1` resolve an output
admission gate without reserving native capacity again. A configured admission
is retained for the pool lifetime. Omitted numeric B inherits its capacity;
an explicit B must equal it. An optional requested owner must be that actual
admission owner, rather than another owner with the same capacity.
Pool info reports that immutable capacity as `admission_capacity_bytes`, or
zero in C and `None` in Rust/Python when no admission is configured.
Without a configured admission, omitted B means 1 GiB and explicit positive B
applies locally. The returned gate subtracts native capacity from B for a
finite device resource. An unbounded device resource makes no deduction. An
empty output envelope is a resource refusal. Conflicting B or ownership is invalid.
Pass the maximum simultaneous whole-output-backing count as `output_records`.
The returned C handle owns an independent reference and uses the memory
admission close/release functions. Closing it leaves the configured handle and
other references valid.

First default lookup atomically constructs one concrete pool for the process and
CUDA context lifetime. Device scratch grows on demand without a byte ceiling.
Pool info reports this capacity as `SIZE_MAX`. The device record limit is 256.
Pinned host limits are 64 MiB and 128 records.
Native record tables and completion events initialize eagerly; decoder states,
arena/maps, scratch and byte backing grow on demand under the eight-lane ceiling
per bank and sixteen shared native slots under the same aggregate byte/record
limits. Info lane ceilings and committed warmed capacity are per bank; actual
initialized and leased slot counts are reported separately.
Device allocations can fail when available CUDA memory is exhausted.

Configure explicit finite resources before successful publication to override
these defaults, including callback or RMM owners. Configuration retains the
supplied owners. Failed construction publishes no owner and permits retry;
successful admission would-block also leaves publication retryable. Concurrent
lookup and configuration share one registry authority. Later lookups return
references to the published owner; they do not construct another resource pair.
Default shutdown is terminal for that identity, including before
first lookup. No reset or recreation is supported. Keep the borrowed context
alive through all retained users and shut down its default before destroying it.
Python wrapper finalization releases only its native resource reference. Native
configuration and pending owners retain the actual allocator owners. Explicit
resource close refuses while any native consumer or lease retains it. Static
registry state performs no implicit default shutdown at interpreter exit.

Pool-bound batch read and submit accept a source, windows, destination and each
operation's explicit caller stream. Python accepts `pool=` on
`Jpeg2000Source.read_many_device_into` and `submit_many_device_into`; separate
resource overrides cannot be combined with a pool. C uses the
`cugeo_raster_jpeg2000_pool_read_many_device_v1` and
`cugeo_raster_jpeg2000_pool_submit_many_device_v1` entry points. A pending query
observes gather readiness while retaining its bank and native state; completion
or close performs the existing completion observation before releasing them.
Source, prepared and reader close release references and never invoke shared
pool shutdown. Compatible source batch, scalar and affine decode entry points
resolve omission through the same native current-context default. Metadata
inspection and the explicitly selected nvImageCodec comparator are separate.

### Spatial solar and terrain preparation

Use `SurfaceGeometryPlan` to prepare geometry from an open selected L1C
`Sentinel2Product`, a destination grid and declared DEM resources. The grid uses
a WGS84 UTM EPSG code, positive square pixels, a north-up GDAL-order corner
affine and a nonempty `(height, width)` shape. Coordinate transformations use
cugeo-proj. Preparation requires the `cuda` native feature;
metadata parsing and workspace queries also work in host builds.

Pass an HGT directory with explicit integer `(west, south)` cells, or one
GeoTIFF path or a sequence of GeoTIFF paths. HGT supports 1201 or 3601 nodes
per degree; all declared cells use the same spacing. GeoTIFF resources must
have one native supported band, a north-up affine, a declared EPSG CRS and
common spacing and nodal alignment. Declare GeoTIFF height units through
`metres_per_unit` and `height_datum="egm96"`. A conflicting embedded vertical
CRS fails. Native band scale and offset are applied before `metres_per_unit`;
unsupported scale/offset metadata returns Unsupported. Raw Float32 nodata is
rounded to Float32 before comparison. Heights remain EGM96 orthometric metres; the geoid correction used
by physical orthorectification is a separate operation.

The plan assembles neighboring coverage before sampling. HGT void `-32768`,
GeoTIFF nodata and missing coverage become NaN. HGT and PixelIsPoint registration
are preserved. `interpolation="bilinear"` is the default; `"cubic_bspline"`
uses the cubic B-spline without prefiltering. Both reject query coordinates
outside the nodal extent. Cubic footprints inside that extent use whole-sample
mirror extension, matching ndimage constant mode. Earlier declared GeoTIFFs
own overlaps; HGT overlaps use coordinate-sorted ownership. HGT inventory
validates only declared cells; unrelated files and duplicates are ignored.
Malformed, missing or ambiguous declared cells return InvalidArgument.

Solar grids retain the SAFE `ULX`, `ULY`, `COL_STEP` and `ROW_STEP` nodal
registration. Solar interpolation is bilinear, including direct interpolation
of azimuth degrees across 360°. `viewing="mean"` (default) uses each band's L1C
means and requires no detector. It does not inspect detector grids.
`viewing="nodal", detector=N` selects physical detector `N` in `1..12`, for every
requested band. XML order and overlap with other detectors do not affect that
choice. Each selected zenith/azimuth component retains its own dimensions,
tile origin and metre steps. Zenith uses strict bilinear degrees. Viewing
azimuth uses bilinearly weighted sine/cosine unit vectors followed by `atan2`;
a vector length at most `1e-12` is undefined. Only nonzero-weight contributors
participate. No extrapolation, detector blending or mean fallback occurs.
An absent selected band/detector pair has no coverage (NaN); malformed present
selected grids fail with InvalidArgument. Invalid strategy/detector combinations
also fail. Solar metadata remains required in both modes. Invalid samples
propagate as NaN. `mean_solar_angles=(zenith, azimuth)` explicitly replaces solar
nodes for comparisons. It does not supply missing metadata or disable grid
convergence.

`SurfaceGeometryFields` holds six caller-owned positive-stride Float32 CUDA
arrays with matching shapes:

| Field | Meaning |
| --- | --- |
| `solar_zenith` | Degrees from local vertical |
| `relative_azimuth` | Degrees in `[0,180]`, with 180 backscatter |
| `grid_solar_azimuth` | True solar azimuth minus PROJ-defined UTM convergence, modulo 360° |
| `elevation_m` | EGM96 orthometric metres |
| `elevation_km` | The sampled height in kilometres |
| `illumination` | Earth–Sun factor `U * cos(solar_zenith)` for calibration |

Call `plan.prepare(maximum_rows=..., stream=...)` with the CUDA context current.
It uploads the declared angle/terrain buffers and prepares coordinate
workspaces bounded by `maximum_rows`. It waits only on that stream
for staging. `plan.resources`, `plan.staging_bytes`, `plan.metres_per_unit`,
`plan.interpolation` and the mean viewing-angle tuples expose the selected
resources and policies. Prepared objects retain their native resources after
the plan closes.

Allocate packed UInt8 scratch of shape `(1, bytes)`, aligned to eight bytes,
using `SurfaceGeometryPlan.workspace_bytes(shape)`. The caller-owned scratch
requirement is seven FP64 coordinate planes and three byte status planes:
`round_up(59 * height * width, 8)`. `execute(out=fields, workspace=scratch,
band="B04", origin=(x,y), stream=...)` writes a destination window. Outputs
and scratch overlap no input or other output. Execution allocates no device
memory, transfers no pixels to or from the host, and waits only on the supplied
stream. Coordinate and DEM calculations stay on the GPU.

Share the solar and elevation arrays across bands. Call
`prepared.relative_azimuth(out=..., workspace=..., band=..., origin=...,
stream=...)` for each additional band's relative azimuth without resampling
terrain. Broadcast `plan.viewing_zenith[band_id]` as the viewing zenith for LUT
sampling in mean mode. For nodal mode, call `prepared.viewing(out=(zenith,
relative_azimuth), workspace=..., band=..., origin=..., stream=...)`. It writes two
positive-stride Float32 fields on the destination window, using the same scratch
and blocking stream contract. Missing either viewing component invalidates
both paired values; missing solar azimuth additionally invalidates relative
azimuth. Full six-field and relative-only operations use the same nodal pair.
Compare computed angles with `rtol=0, atol=5e-5` degrees and exact finite masks.
Shared DDV retrieval uses B04 geometry on the common retrieval grid.

`compose_surface_geometry` selects complete CUDA tuples in caller-declared
product order. Mode 0 accepts one illumination field or seven geometry fields
(the six above, followed by viewing zenith); mode 1 copies two band-dependent
fields using a proven Int32 selection map. Calls start at product index zero,
which initializes
outputs to NaN and a mode-0 selection map to -1. Subsequent nonnegative indexes
fill only uncovered complete tuples. Inputs broadcast; writable outputs and
selection match the output shape and have disjoint positive strides. The Python
call requires an uncaptured stream, retains borrowed arrays and completes on
its supplied stream.
The C, C++ and unsafe Rust composition entries enqueue without a completion
wait. Their caller retains all backing allocations and the stream through
completion/error draining, and observes execution errors at that boundary;
validation and launch errors are reported by the enqueue itself. Composition
allocates no device memory and transfers no pixels. A nodal band's coverage
must be selected independently; a selection
from another band can only be reused after proving identical demanded validity.

`sample_solar(longitude, latitude, ...)` accepts matching positive-stride
Float64 WGS84 degree fields. `sample_registered_solar` first interpolates a
WGS84 coordinate lattice at source pixel centers. Its `(offset, step)` tuples
are source X/Y pixels; `pixel_corner` places the first node at the offset and
`pixel_center` adds half a lattice step. Source queries leave elevation fields
NaN and express grid azimuth in the matching L1C UTM CRS. Use their
`illumination` output when the other solar fields are also needed.

For calibration alone, call `prepared.sample_registered_illumination(longitude,
latitude, offset=..., step=..., convention=..., origin=(x,y), out=...,
workspace=..., stream=...)`. It writes one positive-stride Float32 field,
`U*cos(SZA)`, and evaluates neither azimuth, viewing, elevation nor convergence.
Coordinate-lattice and solar interpolation use the same registrations and NaN
rules as `sample_registered_solar`. A solar-valid coordinate outside the UTM
convergence domain remains valid for illumination.

Query `SurfaceGeometryPlan.illumination_workspace_bytes(shape)` for packed,
eight-byte-aligned UInt8 scratch: two Float64 coordinate planes and one byte
projection-status plane, `round_up(17 * height * width, 8)`. Each source window
must fit `maximum_rows`; its origin addresses source pixels independently of
the destination extent. Inputs, output and scratch are disjoint and remain
ready/live in the bound current context through return. The call allocates no
device memory, transfers no pixels to the host and waits only on its supplied
stream, including partial submission failures. Invalid arguments,
short buffers/capacity and missing features retain the ordinary status codes.
The C functions are `cugeo_raster_surface_geometry_sample_illumination_cuda`
and `cugeo_raster_surface_geometry_illumination_workspace_bytes`; Rust and C++
expose the corresponding prepared method and plan scratch query.

For terrain incidence and sky view, call `terrain_illumination` with the
sampled elevation, solar zenith and grid solar azimuth. Include one additional
destination pixel around each processing window for central or Horn gradients,
then crop that halo. DEM interpolation footprints are already included in the
assembled terrain resources. L1C solar-grid queries require matching angle metadata. Acquisition-derived
source illumination uses the separate physical-node interface below. Other
vertical datums are unsupported.

The Rust interfaces live in `cugeo_raster::extensions::sentinel2::surface_reflectance`; `HgtIndex` and
`HgtTile` provide the shared raw HGT reader. The C ABI uses the
`cugeo_raster_surface_geometry_*` owner/query/execution functions; the C++ facade
provides `SurfaceGeometryPlan` and `SurfaceGeometryPrepared`. UTM convergence
belongs to cugeo-proj's `cugeo/proj/convergence.h`, with strided FP64 host and
CUDA operations and a maximum absolute tolerance of `1e-7` degrees against
runtime PROJ factors.


### Acquisition-derived source illumination

Call `source_illumination` with Float64 CUDA longitude/latitude degrees,
WGS84 ellipsoidal height metres and three broadcast ITRS Sun-vector fields in
metres. The operation calculates `U*cos(SZA)` at physical lattice nodes,
including solar parallax, then bilinearly samples those factors at source pixel
centres. The output is caller-owned Float32. Invalid contributing nodes or
outside coverage produce NaN. Registration and window origins use the same
source-pixel conventions as `sample_registered_solar`.

Allocate packed UInt8 scratch using `source_illumination_workspace_bytes` with
the physical lattice shape. It holds eight bytes per node, aligned to eight
bytes. Execution supports positive strides, requires caller-guaranteed disjoint writable samples, performs
no pixel transfers or device allocations, and waits only on the supplied
stream. Orthometric DEM heights must first be converted to
ellipsoidal heights for this observer geometry.

The experimental native physical model's `PhysicalModel.sun_vectors(band,
detector)` produces the small host table of row-wise ITRS vectors from L1B
acquisition timing. It uses ERFA `epv00`, TT in place of TDB, `c2t06a` and the
embedded IERS bulletin. It requires no L1C metadata. Upload this bounded table
explicitly, then pass its three column views to `source_illumination` with the
matching physical lattice. This Sun-vector provider remains part of the
[source-only physical experiment](../experiments/native_ortho/README.md).

### Source-first atmospheric correction

Use `terrain_coefficients` to prepare path reflectance, transmission and
spherical albedo on provisional common-grid TOA. Three terrain iterations use
the same 500-m finite means and scratch as terrain-only `correct_surface`.
The three caller-owned Float32 output maps contain no adjacency or BRDF
correction.

Construct `SurfaceFieldSampler(shape=..., transform=..., epsg=...,
maximum_rows=...)` with the common-grid shape and corner affine. It prepares
bounded coordinate resources in the current context. Its grid is north-up,
square-pixel WGS84 UTM. Call `sample(longitude, latitude, fields, offset=...,
step=..., convention=..., out=..., workspace=..., stream=...)` with the two
Float64 WGS84 source lattices and the three common-grid coefficient maps.
The operation interpolates source coordinates, projects them with cugeo-proj,
and strictly bilinearly samples each coefficient map at common-grid pixel
centres. Outside coverage and invalid contributors produce NaN.

The three outputs are caller-owned Float32 source fields. Allocate scratch
with `SurfaceFieldSampler.workspace_bytes(source_shape)`:
`round_up(17 * height * width, 8)` bytes. Outputs and aligned packed UInt8
scratch overlap no input or other output. Sampling allocates no device memory,
transfers no pixels, and waits only on the explicit stream in the
preparation context. Calls serialize on one sampler; distinct samplers own
independent coordinate resources.

Invert calibrated source TOA with the sampled coefficients, warp the resulting
Float32 surface reflectance, then encode L2A counts once. Provide coefficient
coverage around the output window for every interpolation footprint; a cropped
map invalidates source queries beyond its nodal extent. The experimental
pipeline exposes this ordering for flat or terrain coefficients. Adjacency and
BRDF in source-first processing are unsupported.

### Generic normalized atmospheric tables

`AtmosphericLUT` accepts caller-provided normalized coefficient tables with one
to six named, potentially nonuniform axes. Axis names carry their units; each
axis has at least two finite, strictly increasing nodes. The values have shape
`(*axis_lengths, 3)`, ordered path reflectance, transmission and spherical
albedo. Band, atmospheric profile and aerosol type are discrete selections
represented by separate tables. Provenance is required; no coefficient
provider or atmospheric selection is implicit.

`AtmosphericLUT.from_host(..., stream=...)` copies and uploads a bounded NumPy
Float32 or Float64 table. `from_device` owns a device copy and uploads only
axis metadata. Multidimensional device tables must be C-contiguous; a
single-axis two-dimensional table can use positive strides. Preparation waits
only on the caller's stream, with its context current. Native
prepared tables remain usable after releasing their host plans or original
value arrays. `staging_bytes` reports explicit host-to-device bytes, excluding
device-value copies.

`sample(coordinates, out=(path, transmission, albedo), stream=...)` takes
Float32/Float64 CUDA coordinate arrays keyed by exactly the axis names.
Coordinates broadcast to the output shape. The three caller-owned outputs
match the table's value dtype and permit positive strides. Multilinear
interpolation ignores zero-weight corners. Nonfinite or out-of-axis-range
coordinates produce NaN; endpoints are not silently clipped. Outputs overlap
no other buffer. Sampling allocates no device memory, transfers no pixels, and
waits only on the supplied stream in the preparation context.

`toa_to_surface` accepts mixed Float32/Float64 TOA and atmospheric coefficients.
Each expression follows C++ floating promotion; its output remains Float32,
including when all inputs are Float64. Invalid inputs and nonphysical
coefficients retain the existing NaN rules. Rust exposes generic device arrays
through `NativeDeviceRaster` and `NativeDeviceRasterMut`; the C ABI uses the
existing native raster descriptor. This does not add Float64 imagery support
to the warp ABI.

### Immutable writer metadata

`WriteBandMetadata::with_description`, `with_unit`, `description` and `unit`,
and `RasterWriteProfile::with_metadata` and `metadata`, extend the existing
advanced native writer API. `with_metadata` moves catalog band text into the
profile's source-order band records; its domain catalog keeps absent band-text
slots. Conflicting band text is invalid. No metadata setter is admitted.

The writer band record borrows UTF-8 `description` and `unit`
pointers during creation; null or empty strings mean absent. The writer profile
borrows an optional `cugeo_raster_metadata` snapshot in `metadata`. All nested
values are copied before acceptance. Band-query output leaves the borrowed
input pointers null. `cugeo_raster_writer_session_get_metadata` returns an owned
snapshot of accepted domains and band text; use `metadata_release_v1` to release
it. The C++ `raster_writer::metadata()` copies that snapshot into owned values.
Native metadata rows use dataset `None` and zero-based band indexes. Python's
`metadata` mapping and tag queries use dataset scope 0 and one-based bands.

## Source metadata admission

`io::Dataset::open_with_memory_budget` and the advanced C/C++
`dataset_open_bounded`/`dataset::open_bounded` open uncached TIFF metadata
through native host admission. Retained caller input is charged during opening
and typed metadata queries. `io::HostMemoryInfo`, C
`dataset_memory_info` and C++ `dataset::memory_info_json` report requested
payload and unknown opaque costs. Reopening charges old/new snapshot overlap
during construction. These advanced interfaces do not bound process memory or
separately requested diagnostic JSON.

`file_source_get_facts`/C++ `dataset::file_facts` return demanded primary-image
facts without complete catalog copying. Flags select nodata, affine transform
and full CRS text. CRS queries carry the file cap and current retained inputs;
`crs_bytes` queries output size before caller growth, and `query_peak_bytes`
reports the native text/presentation admission bound. Ordinary file paths use
these facts on their retained `RasterSource`; caller Reader/Band catalogs remain
external immutable inputs. This adds no general bounded ordinary-reader or
catalog-materialization promise.

`geolocation::CudaPlan::new` accepts an optional host cap and simultaneous
retained-input charge. C plan options expose `host_memory_budget_bytes` and
`retained_input_bytes`; plan creation optionally reports retained native
plan/handle bytes. File output admission carries that storage through later
allocations. `FileWarpOptions::retained_creation_bytes` supplies known live
payload during shared-controller construction; admitted source and registered
plan payload are charged by their native owners. Constructor receipts use the
same host memory facts, including input and replacement overlap.

## Native point sampling

`point_sampling::{sample_tiff,sample_jpeg2000}` and C
`cugeo_raster_point_sample_enqueue_v1` borrow positive-stride float32/float64
CUDA coordinates and packed point-major output. `PointSampleExecution` and
C query/wait/close retain decode owners and bounded scratch through completion.
C++ `dataset::sample` and `io::jpeg2000::source::sample` return
`point_sample_execution`; an optional resource lease retains caller storage.
These are advanced interfaces; Python `DatasetReader.sample` is the allocating
ordinary facade. Source handles can close after submission. Coordinate/output
borrows and the captured context/stream outlive successful execution close.
The header specifies default streams, empty input, errors and failure draining.

The operation uses the shared checked affine inverse and the CUDA affine
arithmetic shared with warp coordinate maps. Per-point nonfinite values receive
outside fill, while invalid transforms retain transform-level errors. The
[dataset helper contract](dataset-metadata-contract.md#point-samples) owns its
value and selection rules. The native receipt counts operation-local planning
transfers and scratch separately from codec pools and compressed snapshots.
