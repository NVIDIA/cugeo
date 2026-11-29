<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dataset writer contract

An incremental writer stages mutations in one native session and publishes
one complete file at successful close. This contract defines required
creation, mutation, ownership and publication behavior. It does not establish
runtime support. The [writing reference](raster-writing.md) describes delivered complete
host replacement, profile ingestion and close-only publication. Selected-band
and window mutations, repeated CUDA mutations, explicit masks and metadata
setters remain capability gaps. The requirements below govern their integration
without expanding encoder capabilities merely because a profile describes them.

## Profile ingestion

The ordinary creation surface is `open(path, "w", **profile)`. A reader
`Profile` and a plain dictionary containing the same values produce the same
native creation specification. `open(path, "w", profile=typed_profile)` also
uses that authority, where `typed_profile` is `RasterWriteProfile`. Combining
that typed argument with creation keywords is invalid; neither overrides the
other. Copy profile values at creation, including nested band/RPC/overview
sequences. Later caller mutation cannot change the session.

Rust owns validation, driver capability admission and the immutable creation
specification. Python converts public values and marshals arguments; it does
not choose another serializer or infer file semantics from array strides.
The [metadata contract](dataset-metadata-contract.md#copying-metadata-to-a-writer)
owns profile-copy dispositions, color defaults and metadata meaning.

Normalize creation-key names with ASCII case folding. Thus `compress` and
`COMPRESS` name the same option. Reject duplicate normalized keys and
conflicting spellings, even when their values compare equal. There is no
last-key-wins precedence inside a creation request. A caller can update a
dictionary before passing it; only its final values enter creation.
Unknown keys are invalid, rather than driver options that can be ignored.

| Keys | Types and normalization |
| --- | --- |
| `driver` | Explicit string; canonical `GTiff`, `COG` or `nvJPEG2000`, matched ASCII-case-insensitively and reported canonically; omission is unsupported (2), with no extension-based inference |
| `width`, `height`, `count` | Required positive integers; reject booleans and fractional values |
| `dtype` | Required NumPy-compatible scalar dtype or cuGeo `DType`; normalize to `uint8`, `uint16`, `int16`, `int32`, `float32` or `float64`; other well-formed sample types are unsupported |
| `transform` | Optional shared `Affine`, in pixel-corner `(a, b, c, d, e, f)` order; six finite coefficients with a nonsingular linear part |
| `crs` | Optional shared `CRS`; admitted serialization is geographic/projected EPSG with a nonzero, non-user-defined code fitting `uint16`; other valid CRSs are unsupported |
| `nodata` | `None` or one numeric value for all bands; finite and in dtype range, including fractional integer declarations, or NaN for floating types; infinite declarations are unsupported (2); no per-band sequence |
| `tiled` | Boolean, default false for GTiff; COG requires true; selects tiles versus strips |
| `blockxsize`, `blockysize` | Positive integers; tiles require both and multiples of 16; strips require full raster width and clamp positive row counts to height; other strip widths are unsupported (2) |
| `compress` | String or public compression enum; `none`, `lzw`, `deflate` for TIFF; `jpeg2000` for nvJPEG2000; default none for TIFF and lossless JPEG 2000 for nvJPEG2000 |
| `interleave` | String `pixel` or `band`; default `pixel`; `band` is admitted for count one, where the encoding is identical; multiband band storage is unsupported (2) |
| `photometric` | String or public enum naming source color space; gray (`minisblack`) or RGB admitted when consistent with band metadata; other valid meanings are unsupported |
| `bigtiff` | Case-insensitive string `auto`, `yes` or `no`; default auto; TIFF only |
| `pixel_interpretation` | String `area` or `point`; default area for an admitted grid; absent for ungeoreferenced output |
| `colorinterp`, `extra_samples`, `scales`, `offsets` | Explicit metadata sequences with the typed profile's meanings and lengths; no extraction of public enum `.value` is required |
| `rpcs` | Detached `rpc.RPC` or GDAL-domain string mapping; native tag serialization and error-estimate encoding follow the [RPC contract](rpc-contract.md) |
| `descriptions`, `units` | Source-order text/None sequences; empty text normalizes to absence; GTiff/COG; JP2 band text is unsupported (2) |
| `metadata` | Scope/domain mapping: dataset scope 0 or one-based bands, key/value string mappings or one raw XML string for an `xml:` domain; GTiff/COG dataset and band scopes, JP2 dataset scope |
| `overview_factors`, `overview_resampling` | Explicit COG-only increasing integer factors greater than one and `nearest`; COG requires at least one factor and a final level fitting one tile along at least one dimension |

TIFF strip defaults are raster width and `min(height, 256)` rows. Tiled
creation requires explicit dimensions; COG adds no inferred overview pyramid.
For full-width strips, normalize positive `blockysize` or `rows_per_strip`
to `min(requested_rows, height)`. This admits a copied short full-width-tile
profile whose `tiled=False` presentation carries a block height greater than
the raster height. Nonpositive or noninteger sizes are malformed input;
valid unimplemented block encodings receive capability code 2.
`block_shape=(height, width)`, `rows_per_strip` and `compression` retain their
typed-profile spellings as explicit creation spellings. `block_shape` conflicts
with `tiled`, `blockxsize` or `blockysize`; `rows_per_strip` conflicts with
`blockysize` or tiled storage; `compression` conflicts with `compress`.
`compression="auto"` selects the defaults above and `jpeg2000-lossless`
selects the admitted lossless codec. No quality/lossy option is admitted.
Non-TIFF output refuses TIFF block, multiband band-storage and BigTIFF options
by capability code, including copied TIFF block keys. With one band,
`interleave="band"` describes the same admitted encoding as `pixel`.
No key is silently dropped.

`GEOTIFF`, `GTIF`, `JP2` and `JP2OpenJPEG` are not ordinary driver aliases.
Internal native driver/container enums retain their format meanings.
Driver naming alone does not initialize a codec or prove that one ran;
receipts identify actual execution.

A nonidentity transform without a CRS is a recognized unsupported creation
case (2), although the reference accepts it. A CRS requires an explicit
transform in this admission. Identity with `crs=None`, or omission of both, creates
ungeoreferenced output. TIFF omits georeference tags; JPEG 2000 omits GeoJP2
and GML georeferencing boxes. No CRS is invented. A plain copied profile
cannot preserve the distinction between stored identity and the ordinary
reader's identity fallback. Native operation admission still tests raw
georeference availability. Arbitrary WKT, GCP serialization and reprojection
are not admitted by this creation surface.

Without explicit `photometric` or `colorinterp`, TIFF defaults are RGB for
three-band uint8, RGBA for four-band uint8, and gray followed by undefined
bands otherwise. nvJPEG2000 defaults to gray for one band and RGB for three.
Conflicting explicit color requests are invalid. A valid resulting color
configuration outside the encoder's capabilities is unsupported. These
defaults copy no source per-band metadata.

Copied reader profiles carry no descriptions, units, arbitrary tags, explicit
masks or complete per-band color/RPC information. Explicit creation fields
carry their stated metadata only. Unavailable fields or setters refuse;
copying a profile makes no archival preservation promise.

## Pixel mutation

`DatasetWriter.write(source, indexes=None, window=None, *, stream=None)`
replaces the selected destination samples and returns `None`. It never
publishes. Band indexes are one-based, in `1..=count`.

| Selection | Source shape |
| --- | --- |
| `indexes=None` | `(count, H, W)` in source band order |
| Integer `indexes=b` | `(H, W)` |
| Ordered sequence of M indexes | `(M, H, W)`, including a singleton sequence |

Empty selections, noninteger indexes and out-of-range bands are invalid.
Out-of-range indexes return native INVALID_ARGUMENT (1) and raise Python
`IndexError`; empty selections raise `ValueError` and wrong index types
raise `TypeError`.
Preserve sequence order and repetitions: for `[3, 1, 3]`, source planes zero,
one and two replace destination bands three, one and three in that order.
The last occurrence wins. Repeated successful calls apply in call order;
each changes only its addressed region. Calls on one session are serialized,
with no concurrent mutation of the same session by callers.

`window=None` means the full raster. A window uses column/row offsets and
width/height in pixels, selecting the half-open region
`[col_off, col_off + width) × [row_off, row_off + height)`.
Admitted windows are finite, nonnegative, integral, nonempty and in bounds;
integral floating values are accepted without rounding. Use the shared
`Window` representation and normalization authority. Nonfinite values,
negative lengths, and integral negative-origin or out-of-bounds writes return
INVALID_ARGUMENT (1). This write-side bounds classification follows GDAL's
IllegalArg rejection. Valid fractional, empty and resizing write requests
are capability gaps receiving UNSUPPORTED (2). Write-side admission adds no clipping,
boundless fill or read-window rounding rule.

H and W must equal the selected window height and width. A rank or band-count
mismatch is invalid. A valid spatial shape requiring resizing is unsupported:
there is no implicit resampling, decimation or broadcasting. Complete GeoTIFF
pixel writes cast to the [creation dtype](raster-writing.md#geotiff-write-dtype).
Other drivers require the source dtype to match the creation dtype. An
unavailable cast returns UNSUPPORTED (2) before mutation.
Masked arrays and a `masked` write option are unsupported. Write validity
with a separate mask mutation.

The [array contract](array-contract.md) owns CHW axes, checked positive
sample-aligned strides, forward extents and caller non-overlap obligations.
Host mutation accepts admitted positive-stride NumPy HW/CHW, including crops,
padding and BIP/BIL/BSQ views. It uses native bounded block gathering, not a
Python whole-image copy. CUDA pixel mutation accepts complete-image positive
sample-aligned strides, including BIP, BSQ, BIL, padding, interior crops and
spatial steps, represented by HW/CHW. Native encoder pointers and pitches
address the source directly where supported; otherwise the native owner packs
one whole image on the GPU. A GeoTIFF dtype conversion casts and packs in
one pass on the supplied stream. Source strides never change file interleaving, driver defaults or explicit creation settings.
An integer selector for the only
band, or the full ordered band list, may describe that same complete image;
partial spatial/band selection and repeated/reordered CUDA bands are
unsupported. No decoded-pixel D2H fallback admits them.

The first successful pixel mutation selects host or CUDA pixel residency.
Mixing host and CUDA pixel mutations in one session is unsupported and
leaves staged state unchanged. This restriction does not prohibit a mask
with a different admitted residency. Host input to nvJPEG2000 retains its
explicit H2D encoder route and is still a host pixel mutation.

Initialize every unwritten pixel in every band uniformly to a nodata-derived
fill, independent of layout, block boundaries and which other bands were
written. Without declared nodata, initialize to zero. Apply the metadata
contract's dtype-range rule before choosing that fill. Floating NaN remains NaN.
Convert an in-range finite nodata declaration to the sample type for
initialization, rounding integer halves away from zero and floating values
to that type; retain the declared nodata as metadata.

Initialization conversion and effective nodata comparison are distinct.
For uint8 nodata 7.5 or 7.6, GDAL fills with 8 but masks the stored value 7;
for int16 nodata -7.5, it fills with -8 but masks -7. Those converted fill
samples reopen valid unless an independent explicit mask invalidates them.
Preserve these accepted fractional integer profiles. Exactly representable
nodata fills compare equal to nodata and retain ordinary invalid-fill meaning.
This writer conversion does not widen the mask contract's read-time fill
admission.

Uniform initialization is a chosen cuGeo guarantee. It differs from the tested
GDAL 3.8.4 and Rasterio 1.4.4 (linked GDAL 3.10.3) behavior: in a
pixel-interleaved block touched by another band, a never-written band contains
zero even when nodata is 7. Untouched blocks and band-interleaved storage
contain nodata-derived fill. The reference probe records those
storage-dependent results; cuGeo initializes every unwritten band consistently
across layouts. A session closed without pixel mutation publishes the
initialized raster on an admitted host encoding route.

## Masks and metadata mutations

The [mask contract](dataset-mask-contract.md#persistence-and-writer-boundary)
owns validity, precedence and representation. `write_mask(mask, window=None)`
returns `None` and stages a dataset-wide HW mask independently of pixel bands.
Boolean true and uint8 nonzero mean valid. First persistence admits one
internal full-resolution one-bit GTiff mask, reopening as bytes 0/255.
Host and CUDA full/window mask inputs use the same integral, in-bounds,
exact-shape window admission as pixels. Host masks admit checked positive
strides; CUDA masks initially require tight HW bool/uint8.

The first partial mask mutation initializes all untouched mask pixels
invalid. Subsequent mask mutations preserve unaddressed regions. Full mask
mutation replaces the entire mask. Pixel writes never change an explicit
mask; mask writes never change pixels, nodata or alpha. Masks may be written
before, between or after pixel mutations. Without a mask mutation, emit no
explicit mask storage, even when nodata or alpha defines implicit validity.

Use one native mask association authority and the shared file assembler.
CUDA masks are packed by native device work; only bounded packed payloads
cross to the host for assembly. Copying decoded byte masks to the host for
host encoding is forbidden. Per-band masks, mask overviews and JPEG 2000
mask persistence are unsupported. Explicit COG masks receive UNSUPPORTED (2)
until mask-overview generation is admitted and independently qualified.
Ordinary COG pixel writing and image overviews retain their admission.
A base-only mask can leave image overviews all-valid in independent readers;
it does not establish correct overview validity. This writer restriction
changes no read-mask support.

External mask storage is unsupported. Session-creation preflight checks both
`<dest>.msk` and `<dest>.MSK`. Either existing companion causes UNSUPPORTED (2),
even if an internal mask would override it. This deliberate conservative
first-admission restriction also applies to writes without an explicit mask.
Preserve the destination and every companion; remove no sidecar and perform
no multi-file transaction.
Concurrent external modification is outside the publication guarantee.
External byte preservation remains the mask contract's requirement whenever
that storage is admitted; single-file rename establishes no sidecar transaction.

Creation metadata is frozen. Assignment to nodata, CRS, transform, scales,
offsets, color interpretation, descriptions or units, and calls such as
`update_tags`, `set_band_description` and `set_band_unit`, are recognized
unsupported mutations in the first admission. Metadata field/domain meaning
belongs to the metadata contract. A setter cannot be implemented by changing
a Python dictionary or by quietly dropping its value at close. Any admitted
setter must join this same ordered native mutation/publication lifecycle.

## Modes, completion and publication

Only creation/replacement mode `w` is admitted. `r+`, append and `w+`, writer
reads and read-after-write are unsupported. Unknown
mode spellings are invalid. Internal spool flushes do not publish. Inspect a
writer's detached profile without reading its staged pixels; reopen the path
after successful close to read the published result.

The state transitions are:

```text
open -> finalizing -> published
  |         |
  +---------+-----> failed
  |
  +--------------> aborted
```

Mutation calls are synchronous completion boundaries. Retain source and whole
backing owners, stream dependencies, staging and codec resources until all
submitted work completes or failure draining makes release safe. After a
successful mutation return, the caller may overwrite or release its input;
close needs no borrowed source pointer. Check context, source extent,
producer dependency and stream before mutation or submission. CUDA mutations
select the calling thread's current CuPy stream for `stream=None`; an explicit
stream, including either default stream, overrides it. The shared
[stream adapter](array-contract.md#file-read-allocation-and-completion) admits
protocol, integer, `.ptr` and ctypes representations. Explicit streams with
caller-owned input require no CuPy. CAI producer dependencies join through
events before native mutation. Completion waits also complete earlier work
on the selected stream. Host mutations accept no CUDA stream and initialize
no CUDA context.

Successful explicit `close()` or successful context exit finalizes encoding,
syncs private output, reopens and validates the requested semantic profile
and mask, and atomically replaces the destination once. All disposable spools
and fallible receipt preparation precede the rename. Before publication,
observers see the old destination or no destination. After publication,
new opens see the complete replacement. Already open readers retain their
own file lifetime. This is a chosen single-file atomic visibility guarantee;
it is not a statement about Rasterio's implementation, crash durability,
multi-file atomicity or concurrent external writers.

`close()` returns `None`; `writer.receipt` is `None` until successful close,
then holds the final publication receipt. Repeated successful close is
harmless. Repeated failed close raises the stored terminal error and never
retries publication. Mutations after published, failed or aborted state are
invalid. Python exposes `abort()`, which is idempotent and releases private
state safely. `close()` after abort raises invalid state and leaves the
receipt `None`. `abort()` after successful publication is a no-op and retains
the final receipt.
Exceptional context exit aborts without publishing and preserves the original
exception. Destruction/finalization aborts; it never calls publishing close
and cannot be relied on to report errors. Callers must close explicitly or
use successful context exit to observe finalization errors.

## Failures and resource ownership

The native session owns its profile, path, private staging files, ordered
mutation state, budgets, retained inputs and terminal error. Python owns a
session handle and argument marshaling, never a whole-image accumulator.
Rust, C and C++ expose the same create, mutate, close, abort/release and final
receipt behavior. The ABI must distinguish mutation completion from final
publication. Native release aborts; bindings must not attach a finalizer that
publishes. Change callers, mirrors and generated pins together when delivering
that ABI; this contract itself adds no ABI symbols.

Preflight invalid/unsupported arguments and admission-budget refusals leave
staged state unchanged; callers may correct and retry. Failure after mutation
or submission poisons the session. Drain pending work before releasing
retained owners, preserve the existing destination, remove private files and
prohibit publication. Encoder, sync, reopen-validation and rename failures
are observable through the triggering call or explicit close. An ordinary
reported publication failure cannot follow successful destination replacement.

| Condition | Classification |
| --- | --- |
| Wrong type, malformed profile/window/descriptor, conflicting keys, invalid state | Python TypeError/ValueError; native INVALID_ARGUMENT (1) |
| Out-of-range band index | Python IndexError; native INVALID_ARGUMENT (1) |
| Integral negative-origin or out-of-bounds write window | Native INVALID_ARGUMENT (1) |
| Valid unimplemented format, option, layout, mode or mutation | UnsupportedError; native UNSUPPORTED (2), with unsupported-meaning or missing-capability refusal class |
| Budget or allocation exhaustion | Resource-limit refusal; native RESOURCE_LIMIT (8) |
| Unavailable or malformed operating-system host-memory facts | I/O failure, code 4; no allocation or budget exhaustion established |
| File/staging/publication I/O failure | Native IO_ERROR (4) |
| Missing CUDA or CUDA execution failure | Preserve CUDA_UNAVAILABLE (5) or CUDA_ERROR (6) |

Preserve a codec's owning error classification; callers never classify by
diagnostic text. Missing optional codecs cannot trigger backend substitution.
The Python exception hierarchy exposes the selected handlers in
[the exception contract](python-errors-contract.md). Warning categories are
importable; warning emission remains a gap.

Bound cuGeo-owned resident host memory by admission, including block buffers,
offset tables, metadata, retained backing allocations and codec workspace
where observable. Diagnostic error-message storage is outside the managed
working-byte capacity. Retain full error text and its structured class/code
when that capacity is exhausted. This exception covers no ordinary data,
metadata, tables or retained inputs. Account device/pinned capacity through
the shared native resource owner. A small input view retains its whole backing allocation.
Account disk staging separately: raster, optional mask and encoded spools can
scale with output size. Disk staging is not constant-space storage. Private
staging belongs beside the destination as needed for atomic rename and is
cleaned on abort/failure. Storage exhaustion is an error, never an instruction
to accumulate the raster in Python or bypass a memory budget.

Receipts retain backend, layout, transfer, synchronization, validation and
publication facts, and expose accounted staging/budget high water. Distinguish
cuGeo-owned memory from unknown codec-private allocation. In particular,
nvJPEG2000's host route retains its explicit whole-image packing/H2D cost;
admit it only when the budget fits. Repeated mutations do not retain every
input snapshot. CUDA pixel encoding retains its compressed-output D2H/file-I/O
boundary; no device-to-filesystem claim follows from CUDA input.

## Driver admission and reference boundary

This table states the first session admission required by this contract;
the staged session and mask columns are not delivered capabilities.

| Driver | Host pixels | CUDA pixels | Explicit mask |
| --- | --- | --- | --- |
| GTiff | Full, selected bands and integral windows; six native scalar dtypes; none/LZW/Deflate; strips/tiles, classic/BigTIFF | Repeated complete positive-stride images; nvTIFF feature; uint8/uint16/float32 storage, one or three through five bands; none/LZW/Deflate | Internal dataset-wide full/window host or CUDA |
| COG | Same host mutations, then tiled nearest-overview assembly with the existing pyramid limits | Unsupported | Unsupported (2) until mask-overview generation is admitted and independently qualified |
| nvJPEG2000 | Full, selected-band/window host staging followed by the existing lossless encoder; uint8/uint16 gray/RGB, both dimensions at least two; nvjpeg2k feature | Repeated complete positive-stride images through nvJPEG2000 | Unsupported |

Creation-time georeference admission follows the profile rules above;
ungeoreferenced JPEG 2000 omits georeferencing boxes.
COG device pixels and explicit COG masks remain unsupported. Codec
features and the [writing reference's format limits](raster-writing.md#backends)
remain explicit requirements, including no supplied overview pixels, no
non-nearest COG resampling and no JPEG 2000 alpha/lossy output.

GDAL 3.8.4 defines native raster/metadata interpretation. Rasterio 1.4.4
defines the familiar profile and mutation surface; its qualification build
links GDAL 3.10.3 and is a separate reference. Neither is a runtime fallback.
The reference-only [writer probe](../scripts/probe_dataset_writer.py) checks
ordered/repeated band writes, overlap, storage-dependent unwritten regions,
fractional nodata fill versus mask comparison, metadata mutation and partial
internal GTiff masks with both engines. Rasterio alone exercises dictionary
profile copying, including single-band interleave and short full-width tiles;
the GDAL branch checks the corresponding encoding/block facts directly.
Its module docstring gives version-pinned reproduction commands. It records
exact versions and contains a skipped-write negative control.
It establishes no cuGeo session,
CUDA execution, COG mask layout, failure cleanup or atomicity result.

Implementation qualification must reopen exact pixels, metadata and masks
independently, distinguish invalid input from capability refusals, and inject
staging/encoder, validation and publication failures at the real boundaries.
Real-device input retention, stream ordering, failure draining and budgets
require on-demand GPU qualification; missing hardware/codecs are skipped.

The reference surface is described by Rasterio's
[profiles](https://rasterio.readthedocs.io/en/stable/topics/profiles.html),
[windowed writing](https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html)
and [writer API](https://rasterio.readthedocs.io/en/stable/api/rasterio.io.html).
