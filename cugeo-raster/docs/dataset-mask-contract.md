<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dataset mask contract

This engineering contract defines separate pixel and validity reads for
ordinary datasets. The reader implements TIFF host masks, flags and
`masked=False` on `read()`. Allocating/device masks execute on admitted
TIFF and JPEG2000 profiles; GTiff dataset masks can be persisted through the
writer session. The [Python reference](python-api.md) describes the delivered
profiles; the CUDA rows below retain their execution requirements.

## Public interface and representation

Pixels and masks are separate arrays on both host and device. `read()` accepts keyword-only `masked=False`.
An explicit `masked=True` raises `UnsupportedError` with native `UNSUPPORTED` code 2,
before output mutation or device submission, for every residency and format.
Non-boolean values raise `TypeError`. No masked result object, NumPy
`MaskedArray` return, device tuple return or third-party masked-array
dependency is part of the interface. This is an intentional difference from
Rasterio. Supplying a NumPy `MaskedArray` as `out` is unsupported; its mask
must not be silently discarded.

The required ordinary reader interface includes:

| Interface | Result |
| --- | --- |
| `read_masks(indexes=None, out=None, out_shape=None, window=None, boundless=False, resampling=Resampling.nearest)` | Per-band valid-data masks, dtype `uint8` |
| `dataset_mask(out=None, out_shape=None, window=None, boundless=False, resampling=Resampling.nearest)` | One dataset valid-data mask, shape `(height, width)`, dtype `uint8` |
| `mask_flag_enums` | Tuple of lists of `MaskFlags`, one list per source band |

Mask read methods also accept the cuGeo keyword-only image, overview-policy,
stream, context, resource-budget and completed-receipt controls that apply
to the corresponding scalar pixel route. Their defaults and validation use
the same native owners as pixel reads. These controls admit no additional
codec path. A requested receipt follows the existing `(array, receipt)`
convention. `dataset_mask()` has no band-selection argument: its combination
uses all bands of the selected native image, independently of earlier reads.
`mask_flag_enums` describes default-image bands, as ordinary metadata does.

Zero means invalid; every nonzero byte means valid. Alpha-derived masks
retain intermediate coverage bytes. Boolean invalidity is `mask == 0`, not
`255 - mask` or `mask != 255`. There is no public packed bitmap result.

`MaskFlags` is a cuGeo-owned `IntEnum`, with Rasterio spellings and values:
`all_valid=1`, `per_dataset=2`, `alpha=4`, `nodata=8`. Flags are returned in
that numeric order. An explicit per-band mask can have an empty flag list;
that does not mean an absent or all-valid mask. Flags identify the selected
source, not whether a particular read happened to contain invalid pixels.
Unknown source flags are a capability refusal, not an empty list.

The [array contract](array-contract.md) owns band order, repetitions, scalar
HW versus sequence CHW rank, positive strides, alias obligations, allocation,
residency and output identity. Masks follow exactly the same selection and
shape rules as their pixels. A supplied output must have dtype `uint8`;
mask methods have no `out_dtype` conversion. Spatial sizing and
`out`/`out_shape` conflicts follow the rules below. A successful
mask read returns the exact supplied output object, including the dataset
combination path. This strengthens Rasterio's allowance for a replacement
or view without introducing a masked-array wrapper.

Allocating mask reads return CuPy arrays on the current device. A NumPy
`out` selects an admitted host path without importing CuPy or initializing
CUDA. Device work follows the calling thread's current CuPy stream unless
overridden. Results retain their backing owners; execution retains every
source and output through completion and failure draining. Reader closure
does not invalidate returned arrays. No decoded-mask host staging or
host-array fallback satisfies a CUDA mask request.

Separate data and mask calls must use the same image, indexes, window,
output spatial size, overview policy and admitted resampling to describe
corresponding samples. Dataset masks are unsuitable substitutes for
per-band masks. Ordinary nearest pixel reads must preserve each selected
band's sample independently of nodata or masks in other bands. This includes
resized, fractional, clipped and boundless nearest reads. Host TIFF implements
this preservation rule, as do direct CUDA TIFF and JPEG2000 ordinary nearest reads.
Pixel and mask implementations must qualify the pair together;
an unimplemented composition is a capability refusal, not a valid mask
over a pixel another band's invalidity replaced with fill.
The interface adds no combined-read transaction, cross-call
file-mutation isolation, shared-decode cache guarantee or mask-aware CuPy
arithmetic. Callers establish dependencies when consuming either output on
another stream.

## Source discovery and precedence

Rust owns discovery, source association, source flags and mask computation.
Python presents native facts and validates array arguments; it neither opens
sidecars nor derives masks by inspecting pixel arrays. C and C++ expose the
same native source selection through typed records and caller-owned mask
destinations. Update every mirror and generated ABI/API pin with the
implementation; a second Python precedence engine is not admitted.

On admitted RGBA TIFF mask reads, Python presents `NodataShadowWarning` from
native color interpretation and resolved flags, after argument/source/route
admission and before output writes or submission. Four nodata flags produce
four emissions per invocation under `always`, regardless of band selection.
Explicit masks suppress them through their resolved flags. Standard filtering,
caller location and promoted-warning cleanup follow the
[exception contract](python-errors-contract.md#warning-conditions-and-filters).
Unmasked reads, metadata access and `masked=True` refusal do not emit them.

For the admitted TIFF sources, the per-band authority selects in this order:

1. An associated internal TIFF mask.
2. An associated external `<dataset-path>.msk` TIFF mask with valid
   `INTERNAL_MASK_FLAGS_n` metadata and a matching band mapping.
3. The band's effective nodata mask.
4. An eligible alpha band for gray-plus-alpha or RGBA color bands.
5. A proven all-valid mask.

An internal mask takes precedence over a conflicting external mask in the
pinned GTiff reference. Explicit masks override nodata and alpha. Nodata
shadows alpha for per-band reads; the alpha band itself has its own mask,
which is all-valid without nodata or an explicit mask. Byte alpha is returned
unchanged. UInt16 alpha is converted using GDAL 3.8.4's mask rule: zero stays
zero and a positive value becomes `max(1, floor(value * 255 / 65535))`.
Other alpha types and color arrangements receive a capability refusal.
Associated and unassociated alpha retain their metadata meanings; masks do
not unpremultiply or color-convert pixels.

Finite nodata is tested in the native stored sample domain using the pinned
GDAL band's effective nodata interpretation. Floating NaN nodata matches
NaNs. Undeclared zero and undeclared NaN are valid. An out-of-range nodata
declaration, including NaN on an integer band, selects no nodata mask.
Precedence continues to eligible alpha, then all-valid, with those sources'
flags. Stored nodata presence alone does not select the nodata step. The
native metadata authority owns dtype-range normalization, consistently with the
[metadata contract](dataset-metadata-contract.md#per-band-values).
Scale/offset metadata does not calibrate either a raw read or mask
construction. Dtype conversion occurs after source validity is determined;
a converted sample colliding with nodata does not become invalid.

Dataset `NODATA_VALUES` tuples, PAM-sourced validity, remote sidecar discovery
and JPEG 2000 alpha masks are outside the admitted source set. Discovery
must identify these sources and refuse when a requested mask would depend
on them. They must not fall through to ordinary per-band nodata or
all-valid. No attempt is made to interpret unrelated QA bands, saturation
values, Sentinel-2 quality assets or arbitrary tags as validity.

For `dataset_mask()`, mirror the reference algorithm over the resolved
per-band masks:

1. If band one's flags contain `per_dataset`, read that mask once. Preserve
   its bytes, including intermediate alpha values.
2. Otherwise, for a four-band image whose first band is red, return band
   four's resolved mask. This is the reference's RGBA/nodata-shadow branch;
   it does not simply return raw band-four pixels.
3. Otherwise compute logical OR over every band's resolved mask and return
   255 for any-valid, zero for all-invalid.

The last rule also covers separate per-band explicit masks, absent nodata
and all-valid bands. It is not the shared sampler's any-band-invalid rule.
Combination follows mask windowing/resampling, as in the reference; it is
not an OR of source bands followed by an independently chosen sampler.

## TIFF association and source lifetime

Keep full-resolution images, overviews, mask images and mask overviews as
distinct native records. An image's nodata and band roles never propagate
to a mask, overview or unrelated IFD by directory position alone.
Association uses the TIFF directory graph, mask/reduced-image flags,
dimensions, sample structure and the reference driver's rules. The admitted
internal base mask is a one-band, one-bit transparency IFD with matching
dimensions and the mask subfile flag. A mask overview also carries the
reduced-image flag and matches the associated image overview's dimensions.
Do not attach a mask to an unrelated same-sized image or select the first
same-sized directory. Ambiguous, otherwise valid associations outside this
finite profile are unsupported. Corrupt directory graphs, inconsistent
declared dimensions and truncated ranges are I/O errors.

External masks admit either one shared byte band with `per_dataset` flags,
or one byte mask per image band with its own flags. Require exact base
dimensions, coherent flags, and explicit band correspondence. An absent
sidecar is absence; an existing but unreadable, corrupt or dimensionally
inconsistent sidecar is an I/O error when that sidecar is needed. Do not
silently ignore it and return all-valid. This fail-closed behavior is a
documented difference from reference paths that ignore a broken sidecar.
An irrelevant lower-precedence sidecar need not be decoded to answer an
internal-mask read.

The native source owns admitted sidecar handles and their metadata, and
retains them with the image source through pending reads. Discovery uses the
source path and source identity, never the process working directory.
`refresh()` replaces the source/mask metadata association coherently for
subsequent requests; pending operations retain their established resources.
Concurrent external modification during reads is outside this contract.

An image overview can use only its associated mask overview. If none is
available, compute the requested mask from the base mask on the requested
grid; do not invent an all-valid overview or reuse another image's mask.
Automatic overview selection stays with the existing native read planner.
Until an overview association or base-mask route is implemented, the request
is a capability refusal. Explicit masks preserve their own compression and
bit-depth facts; a pixel decoder's eligibility does not establish mask
decoder eligibility.

## Windows, resampling and fill

Mask and pixel requests share one native window planner and the following
required scalar geometry rules.

A window names pixel-corner `(col_off, row_off, width, height)` coordinates
in the selected image. Offsets and spans must be finite real values; spans
must be nonnegative. Fractional coordinates are never truncated into integer
windows. For bounded reads, clamp each requested endpoint to
the image's physical bounds before deriving the effective footprint. For
boundless reads, retain the requested footprint and test source coverage
separately. The output is defined by `out` or `out_shape`; supplying both
raises `ValueError`, even when they agree. With neither, round each effective
spatial span by `floor(span + 0.5)`. Scalar/sequence ranks follow the
[array contract](array-contract.md#image-axes). Explicit output dimensions
must be positive. Default allocating reads can have empty spatial axes;
resampling an empty source footprint into a nonempty output is unsupported.

For effective origin `(c,r)`, spans `(w,h)` and nonempty output `(H,W)`,
output `(i,j)` samples `(c+(j+0.5)*w/W, r+(i+0.5)*h/H)` in selected-image
coordinates. Nearest selects the floor of each coordinate. The codec adapter
uses the selected sampling grid's actual origin and scale; decode-ROI or
tile alignment does not change that map or introduce physical edges.
The same native planner supplies both requests' sampling grids and coverage.

The admitted first mask sampler is nearest: bounded
integer and admitted fractional/clipped windows, integer boundless windows,
and nearest output resizing. Source mask samples use the same selected grid
and nearest coordinate mapping as their corresponding pixel read. Outside
source coverage is always mask zero. Empty allocating reads retain the
array contract's rank and the spatial dimensions derived above.

Bilinear and other recognized mask resamplers receive `UNSUPPORTED` code 2,
even when a pixel route can execute that method. Fractional boundless and
boundless bilinear remain outside the window admission. There is no silent
nearest substitution. Non-nearest RasterIO mask filtering, wide reduction
filters and mask-overview generation are separate capability gaps; they do
not inherit the shared affine sampler's validity or rounding rules.

`masked=False` does not erase source mask metadata or return an attached
mask. Ordinary nearest reads follow this explicit fill matrix:

| Read | In-image pixel values | Outside-source padding |
| --- | --- | --- |
| Bounded, omitted or `None` fill | Preserve selected stored samples, including source-invalid samples | None; the footprint is clipped |
| Bounded, explicit fill | Replace each sample whose resolved per-band mask is zero; preserve valid samples | None; the footprint is clipped |
| Boundless, omitted or `None` fill | Preserve selected stored samples | That band's effective nodata, otherwise zero |
| Boundless, explicit fill | Preserve selected stored samples, including source-invalid samples | The explicit fill value |

With `window=None`, the request covers the full selected image and uses
the bounded fill rows even when `boundless=True`, matching Rasterio.
An explicit window selects the bounded or boundless rows by the flag.

The boundless rows select Rasterio 1.4.4 behavior. Rasterio 1.3.10 also
replaces in-image nodata samples during explicit boundless filling; that
older wrapper behavior is not required. With source `[4,0,7]`, nodata zero
and explicit fill 9, a bounded read returns `[4,9,7]`. Extending the window
one pixel on each end with `boundless=True` returns `[9,4,0,7,9]` and
`read_masks()` returns `[0,255,0,255,0]`.

Neither fill choice changes validity: outside coverage is invalid,
source-invalid samples stay invalid, and valid source samples equal to fill
stay valid. `read_masks()` has no `fill_value` parameter. Explicit bounded
filling requires the resolved mask source and resampling composition to be
implemented; an unavailable composition receives code 2, without changing
existing no-fill pixel routes. This first mask contract admits nearest only.

The bounds/fill oracle asserts pixels and masks separately. Masked-array
results in the reference builds can incorrectly invalidate a valid sample
equal to explicit fill. A mask inferred from `data == fill_value` is not a
compatibility target. Use independently established source validity and
window coverage for this reference-defect case. The Rasterio 1.4.4 wrapper
defines the fill-target matrix; GDAL 3.8.4 still defines native source-mask
pixels and precedence. Record both reference builds rather than attributing
the wrapper behavior to GDAL alone.

Generic affine and reprojection sampling retain the
[pixel contract](pixel-contract.md#validity-and-boundaries)'s shared bitmap,
any-band nodata and status semantics. Ordinary dataset nearest reads use
the per-band preservation rule above rather than that shared invalidity
rule. Bounded reads without explicit fill return selected stored values even
where a resolved mask is zero. Explicit filling is per-band and never
invalidates another band's sample. This requirement changes ordinary nearest
read composition; it does not change generic affine/reprojection algorithms,
bilinear sampling or mask-overview generation. Those other operation
semantics remain independently qualified. A dataset mask, per-band mask and
sampler status are distinct results.

The [array contract](array-contract.md#read-dtype-conversion) owns
destination types and numeric fill conversion. Masks are always uint8.
Without that conversion capability, pixel outputs retain an admitted source
dtype and fill admission is
limited to scalars exactly representable in that pixel dtype, including NaN
for floating dtypes. Numeric values outside that admission receive code 2;
wrong scalar types receive `TypeError`. The array contract's conversion rules
preserve this page's fill-target and validity rules.

## Format and execution admission

This table specifies required implementation scope, not delivered support.
Every executable row needs native semantics and real CUDA qualification;
host-only completion is insufficient. Host paths use existing native
decoders; CUDA paths keep decoded pixels and masks on device.

| Source/profile | Host output | CUDA output |
| --- | --- | --- |
| TIFF proven all-valid or native per-band nodata | Required on admitted host pixel profiles | Required on admitted device pixel profiles |
| TIFF byte/UInt16 gray-alpha or RGBA | Required on admitted host pixel profiles | Required on admitted device pixel profiles |
| TIFF internal one-bit uncompressed mask | Required | Required device unpack and mask reads |
| TIFF internal one-bit LZW/Deflate mask | Required portable decoding | Explicit capability refusal until device bit-mask decode is qualified |
| External byte `.msk`, shared or per-band, none/LZW/Deflate | Required portable decoding | Required on corresponding admitted byte-mask device codec profiles; refuse other mask codec profiles |
| TIFF unrelated multi-image masks, unsupported mask bit depths/codecs | Explicit capability refusal | Explicit capability refusal |
| JP2/raw J2K or SAFE band, proven all-valid or established native nodata | Existing host pixel-route refusal | Required on admitted nvJPEG2000 profiles |
| JPEG 2000 alpha, external validity sidecars, uninspected validity metadata | Explicit capability refusal when validity is requested | Explicit capability refusal when validity is requested |

For SAFE bands, inherited native nodata is meaningful, absent nodata stays
absent, and saturation is not nodata. Proving an all-valid standalone JP2
requires inspecting validity-relevant metadata, including channel definitions
and mask sidecars; an uninspected source cannot be certified all-valid.
The source parser, not a Python filename rule, supplies that proof.

Missing source/codec capability is `UNSUPPORTED` code 2, missing CUDA build
support is `CUDA_UNAVAILABLE` code 5, resource exhaustion is `RESOURCE_LIMIT`
code 8, and corrupt admitted mask storage is `IO_ERROR` code 4. Python
preserves the native code. Unknown enum inputs, shape mismatch and invalid
argument combinations use the established argument validation classes;
they are separate from recognized unimplemented sources or methods.
Preflight refusals leave outputs unchanged. A failure after enqueue may
partially modify an output and must drain before resources are released.

Mask-source metadata inspection is available without CUDA initialization
when the native source parser can establish it. Execution admission is
separate. Read, batch, chip and submission APIs gain no new mask-return
field or tuple implicitly; this contract introduces the two scalar mask
methods only. Repeated calls may reuse existing bounded native caches, but
there is no new cache correctness or performance guarantee.

## Persistence and writer boundary

The mask validity and persisted representation are owned here. Writer modes,
mutation availability, buffering, ordering, publication, cleanup and
multi-file visibility belong to the
[dataset writer contract](dataset-writer-contract.md). `DatasetWriter.write_mask()`
persists an internal full-resolution GTiff dataset mask through that session.
CUDA mutation selects the current CuPy stream for None or an explicit override,
including defaults, joins declared producers and completes before
return; only packed one-bit payloads are downloaded for assembly.

An admitted `write_mask(mask, window=None)` writes one dataset-wide validity
mask, not per-band masks or an alpha-band replacement. Boolean input follows
Rasterio's valid-data convention: `True` writes valid (255), `False` invalid
(0). Byte input uses zero/nonzero validity. An internal TIFF one-bit mask
persists normalized 0/255 validity; external byte masks preserve the supplied
byte values. No alpha-opacity preservation is promised through a one-bit
mask. Unsupported dtypes, rank or shapes fail before mutation.

The mask is HW and independent of image band selection. The first partial
explicit mask write initializes untouched regions invalid. Subsequent
supported window writes replace their region without changing validity
elsewhere, following the writer contract. An explicit mask
overrides nodata/alpha when reopened but does not change those metadata or
the stored pixels. Shared-mask flags and independent reference reopen must
prove that precedence. Per-band explicit mask writing, JPEG 2000 mask
persistence and mask-overview generation are outside this first admission;
they receive code 2 rather than being converted into nodata or extra bands.

A copied reader profile contains no explicit mask; reading and writing
pixels alone does not preserve it. The writer must require an explicit mask
write/copy operation and report whether it emitted an internal mask or a
sidecar. It cannot claim an atomic two-file publication merely because its
single-file writer uses rename. The writer contract admits internal GTiff
storage first and refuses external storage and explicit COG masks with code 2.
COG mask persistence requires admitted, independently qualified mask-overview
generation; ordinary COG pixel writing remains admitted. These writer
restrictions change no read-mask semantics.

## Reference and evidence boundary

GDAL 3.8.4 defines mask pixels, flags and GTiff source precedence. Rasterio
1.4.4 defines the Python method and selection reference. Qualification uses
the source-built Rasterio 1.4.4/GDAL 3.8.4 environment in the
[qualification contract](qualification-contract.md). The probe also retains
Rasterio 1.3.10/GDAL 3.8.4 for version comparison. Neither becomes a runtime
dependency or fallback. The reference-only
[mask probe](../scripts/probe_dataset_masks.py) checks
source precedence, flags, data/masks, scalar/singleton/repeated selection,
alpha, NaN nodata and fill behavior. It establishes no cuGeo runtime parity,
device residency, overview association or performance result.

Implementation qualification compares exact byte masks and native-resolution
pixels independently. Nearest mask bytes and selected sample indexes are
compared exactly on the admitted grids, including explicit floor boundaries.
Merge-tier fixtures distinguish per-band masks from dataset combination,
internal from external precedence, and valid fill-equal samples from padding.
Deliberate value-equality and reversed-precedence controls must fail.
Real-device decoding, producer/current-stream ordering, reader-close/early-
output-release lifetime, resource exhaustion and failure-drain checks run
on demand and report unavailable runtimes as skipped. Reference fixture
generation preserves source provenance through the existing manifest owner.
