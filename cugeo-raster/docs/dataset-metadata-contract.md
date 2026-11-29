<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dataset metadata and helpers contract

The ordinary Python dataset interface presents native raster metadata with
Rasterio-compatible names, values and containers. Native Rust records own
format interpretation; Python performs no second TIFF, JP2 or metadata XML
parse. GDAL and Rasterio are independent references, never runtime fallbacks.

This page defines required behavior. The reader exposes ordinary geometry,
per-band properties, detached meta/Profile values and native catalog-backed
tag and namespace queries. Raw image and georeference records retain typed
values and source availability. Native JP2 grayscale declarations supply gray
for one or two components and undefined for larger component counts; sRGB
declarations supply their declared color associations. Unknown color spaces
remain unsupported. Physical JP2 components imply no TIFF ExtraSamples;
explicit owned declarations preserve both absence and a declared zero.
Native JP2 block presentation is separate from physical codec tile dimensions.
The writer accepts one immutable
RasterWriteProfile or primitive creation options. Explicit descriptions, units
and admitted domains are copied into that immutable native profile; reader
Profile keyword expansion carries only the fields that mapping contains. Ordinary reader and writer
driver names use GTiff, COG and nvJPEG2000 where applicable; noncanonical
creation aliases are refused. The [Python guide](python-api.md) and
[writing reference](raster-writing.md) describe delivered behavior.
The [reference and delivery boundary](#reference-and-delivery-boundary) defines
the metadata compatibility target and deliberate XML differences.

Dataset `xy()` and `index()` implement the host affine coordinate interface;
`sample()` provides native GPU point sampling. Their
[required interface](#dataset-helper-interface-and-ownership) defines affine
coordinates and device point arrays. These requirements establish no runtime
parity or GPU qualification.

## Dataset identity and geometry

A dataset's ordinary properties describe the raster selected at open time.
A plain file open selects native image index zero. JP2/J2K has one such
raster. Opening a TIFF by a
[page identifier](portable-tiff-decode.md#page-subdatasets) selects that page
as the ordinary raster. An image selection on an individual read does not
change the opened raster's properties.
`metadata.images` exposes non-default image facts.
Overviews, masks and other TIFF directories retain separate native records.
Band text, domains and scale/offset roles are not copied between directories;
any reference-defined overview georeference association belongs to the native
georeference owner.

| Property | Public value | Meaning |
| --- | --- | --- |
| driver | str | GTiff for TIFF input; nvJPEG2000 for the admitted JP2/J2K source family |
| width, height, count | int | Columns, rows and bands of the default raster |
| indexes | tuple[int, ...] | One-based source band indexes |
| shape | tuple[int, int] | (height, width), independent of the rank of a pixel read |
| dtypes | tuple[str, ...] | NumPy-compatible dtype names in band order; no DType enum values |
| transform | Affine | Pixel-corner affine in (a, b, c, d, e, f) order |
| crs | CRS or None | Interpreted CRS or absence, using the shared CRS interface |
| bounds | BoundingBox | Tuple-compatible left, bottom, right, top from the shared native bounds owner; nonfinite bounds raise Error::Buffer, code 3 |
| res | tuple[float, float] | Magnitudes of the affine column and row steps, in coordinate units |

Affine and CRS use the library's shared types, described in the
[Python reference](python-api.md). The bounds property uses the same
native calculation and overflow check as
[array_bounds](affine-contract.md#construction-and-bounds).
BoundingBox is a cuGeo-owned immutable named tuple with reference field order,
tuple comparison, unpacking and named access. Cross-package class identity is
not promised for cuGeo-owned values.

The ordinary JPEG 2000 driver identifier is exactly nvJPEG2000, including
case. This is an intentional naming difference from Rasterio's JP2OpenJPEG
driver. Reader driver, meta, profile and write-receipt driver values report
the canonical name. The ordinary writer compares canonical driver names
ASCII-case-insensitively and reports nvJPEG2000 for admitted JPEG 2000 output.
This case normalization adds no second name. Neither JP2 nor JP2OpenJPEG is
an ordinary creation spelling. The same rule applies to GTiff and COG;
GEOTIFF and GTIF are not canonical names. Non-canonical driver names raise
UnsupportedError with native UNSUPPORTED code 2, including these aliases. Internal native
container enums retain their format meanings; they need no rename to match this Python
identifier. TIFF input reports GTiff even when its layout is a COG; COG remains
an explicit output creation choice.

The identifier names the cuGeo driver family. Metadata-only inspection does
not initialize CUDA or prove that a decode ran. Receipts identify actual codec
execution, transfers and capability failures.

For transform coefficients a, b, c, d, e, f and dimensions W, H, resolution is
(sqrt(a*a + d*d), sqrt(b*b + e*e)). Bounds match the Python reference: when
b and d are both zero, return (c, f + e*H, c + a*W, f) without sorting flipped
axes. Otherwise transform all four outer pixel corners and take coordinate
minima and maxima. Bounds neither reproject coordinates nor derive an RPC or
terrain footprint.

Without an affine, the ordinary transform is identity. The native
Georeference.transform remains absent, so callers requiring actual source
georeferencing can distinguish absence from a stored identity. Native
operation admission and file orthorectification must test that raw fact;
an identity presentation does not authorize treating an ungeoreferenced
source as georeferenced. Missing CRS remains None. Ordinary reader metadata
initialization emits NotGeoreferencedWarning, a UserWarning, when affine,
GCPs and RPCs are all absent. The delivered warning hierarchy lacks that
class; its public namespace and shared filtering rules are a separate gap.
The native georeference owner must establish GCP presence as well as affine
and RPC presence before this warning is admitted. Uninspected GCP metadata
is not absence; until that fact is available, this warning is suppressed.
RPC/GCP presence suppresses this warning but does not turn the ordinary
affine into an RPC/GCP transformer. Pixel-is-point metadata is normalized by the
native georeference owner to the same pixel-corner convention as pixel-is-area;
Python applies no additional half-pixel shift.

## Per-band values

| Property | Public value | Missing value |
| --- | --- | --- |
| nodatavals | tuple[float or None, ...] | None for absent nodata or a value outside the band dtype range |
| nodata | float or None | First band's nodata, including None |
| scales | tuple[float, ...] | 1.0 |
| offsets | tuple[float, ...] | 0.0 |
| descriptions | tuple[str or None, ...] | None, including an empty reference description |
| units | tuple[str or None, ...] | None, including an empty reference unit |
| colorinterp | tuple[ColorInterp, ...] | The reference interpretation, including undefined where established |

Every tuple has count entries in source order. Per-band facts remain per-band;
metadata inspection does not require all bands to share a value. Nodata
presentation follows the reference dtype-range check: a stored value outside
the band dtype range becomes None. Floating-point NaN is retained for floating
dtypes and becomes None for integer dtypes. This is a range check, not a
requirement that a fractional value be exactly representable in an integer
dtype. Native records retain stored nodata presence and value; presentation
filtering does not erase those facts or decide mask precedence.
Scale and offset values describe raw * scale + offset;
reading metadata does not calibrate pixels. Native unsupported or malformed
metadata must not be replaced with an absent/default value. A property that
requires an unsupported native fact raises UnsupportedError with native
UNSUPPORTED code 2, rather than returning a partial tuple. This applies to
dtypes, nodatavals, scales, offsets, descriptions, units and colorinterp.
UNKNOWN/UNSUPPORTED dtype sentinels are not public dtype strings; an unknown
native color meaning is not silently converted to undefined. Unaffected
properties, such as dimensions, remain inspectable. Malformed facts preserve
the native parser's error classification; malformed admitted metadata is an
I/O failure (native IO_ERROR code 4), not an unsupported or absent fact.

ColorInterp is a cuGeo-owned IntEnum with the Rasterio member spellings and
numeric values. The baseline color meanings use GDAL 3.8.4 values 0 through
16, including the gray/grey alias. Representing an enum does not admit a new
photometric decoding capability. Native color enum ordinals are translated
explicitly, never cast on the assumption that the two enums coincide.
Detailed native records retain raw photometric and ExtraSamples facts;
ordinary color interpretation does not encode alpha association.

## Basic metadata and profiles

meta returns a new dict with exactly driver, dtype, nodata, width, height,
count, crs and transform. dtype and nodata follow the first band, matching the
reference; this does not certify that a heterogeneous dataset can be cloned
by a single-dtype writer.

profile returns a new cuGeo-owned Profile mutable mapping, with ordinary dict
construction, copying, update and keyword expansion. Profile follows the
reference's UserDict behavior, including rejection of assignment to the
obsolete affine key. It contains meta plus these source-derived creation
options where applicable:

| Key | Value |
| --- | --- |
| blockxsize, blockysize | First band's reference block width and height |
| tiled | Reference predicate: block geometry exists and every band's block width differs from dataset width |
| compress | Compression member name in lower case, or the reference's unrecognized string; omitted when the reference reports no compression |
| interleave | Reference interleaving member name, such as pixel or band, when available |
| photometric | Reference source-color-space member name when exposed; omitted when absent |

The tiled predicate is the reference's profile convention, not a replacement
for native physical tile facts. A full-width tile can therefore have different
native is-tiled and ordinary profile tiled values. The required block_shapes
property is an ordered list of per-band (height, width) tuples, matching the
reference. Profiles consume the same native block facts that this property
exposes.

Returned mappings are detached snapshots: changing a profile, meta or tag
dictionary does not change the dataset or a later property query. Ordinary
readers expose no metadata mutation through those snapshots. Refresh replaces
the authoritative snapshot as one coherent metadata state; it does not mutate
mappings already returned to callers. Native source/handle lifetime remains
owned by the reader; returned strings and value containers own their data.

Profile options describe source encoding, not decoded array storage. A CHW
view over interleaved pixels does not change interleave. The native parser
supplies driver and creation facts; Python does not guess them from a suffix,
codec backend or array strides.

## Tags and namespaces

The native metadata catalog owns dataset and one-based band scopes, named
metadata domains and their ordered values. tags(bidx=0, ns=None) returns a new
dict[str, str]. Band zero selects the dataset; positive indexes select bands.
The default namespace is selected by None or an empty string. Native zero-based
band indexes and XML sample attributes are converted at the binding boundary.

Ordinary key/value domains preserve decoded Unicode and string values,
including equals signs in values. Empty-value retention follows the reference
format parser rather than a Python blanket filter. Structured roles such as
scale, offset, description and unit are interpreted by the native owner; their
appearance in tags also follows the reference. Numeric metadata is not parsed
a second time by Python.

For an admitted domain whose name starts with xml, including xml: domains,
tags follows the Python reference's prefix test: return one domain-name key
and the first raw metadata string. It does not reinterpret that string as
arbitrary key/value pairs. tag_namespaces(bidx=0) returns a new list[str] in
native catalog order, omits the empty default domain and separates dataset
from band scope. Band zero selects the dataset, as for tags.

Listing and query availability are distinct facts. A queryable domain can be
omitted from tag_namespaces, as GDAL does for IMAGE_STRUCTURE on some one-band
JP2 sources. The native catalog preserves listing visibility separately from
value availability; absence from the list does not establish domain absence.

The Python xml prefix rule does not change the native storage kind. For a
native key/value domain with that prefix, the first raw GDAL metadata item is
the KEY=VALUE string. Native facts must retain the order and content needed
to present it, without parsing the payload again.

The initial catalog scope is embedded metadata in admitted sources: default
and arbitrary named key/value domains, descriptions and units, IMAGE_STRUCTURE,
and embedded XML domains. Existing SAFE source tags retain their source
provenance through that same catalog boundary. The RPC semantic owner supplies detached `rpcs` values and the RPC-domain
string view from the same tag doubles, under the [RPC contract](rpc-contract.md).
The native 92-value tuple remains a serialization boundary. SAFE exposes a product
catalog rather than ordinary subdataset strings; that mapping is also a gap.
These interfaces must supply their own semantic interpretation, not a second
parser inside tags. Synthetic derived-dataset discovery, PAM sidecar discovery
and additional format inputs are not implied by a catalog interface.

An absent domain returns an empty dict. A known domain whose interpretation
is unsupported raises a capability error; it must not masquerade as an empty
domain. Discovery must not certify uninspected metadata as absent. Malformed
admitted metadata follows the native parser's error classification. No external
entity, network request or unrelated sidecar is resolved during XML parsing.
An unsupported namespace raises UnsupportedError with native UNSUPPORTED
code 2, the same capability classification as an unsupported per-band fact.
The [capability reference](capabilities.md) describes the distinction between
unsupported capability and invalid input.

## Copying metadata to a writer

The ordinary writer accepts copied profile values directly for admitted
creation options. Its argument normalization owns keyword case, conflicts,
validation and conversion to one native immutable creation specification.
A Profile and a plain dict with the same values produce the same specification.
No .value extraction is required from public enums.

A plain copied profile cannot encode whether identity was stored or is the
ordinary fallback for absent georeferencing. With transform=identity and
crs=None, the ordinary GTiff, COG and nvJPEG2000 writers accept an ungeoreferenced
output.
TIFF output omits georeference tags; JPEG 2000 output omits GeoJP2 and GML
georeferencing boxes. The writer must not invent a CRS or treat identity as proof
of source georeferencing. That is an admitted ordinary creation case even
though the delivered immutable writer requires paired transform and CRS.
Reopening exposes raw absent georeferencing and ordinary identity. A caller
requiring preservation of source presence must inspect the native fact and
copy metadata explicitly; a profile alone makes no archival guarantee.

A copied profile carries no descriptions, units, scale/offset tuples, arbitrary
tags, masks, colorinterp tuple or RPC object. Copy those deliberately through
the corresponding writer fields or setters when admitted. Some basic source
color-space meaning can appear as photometric; it is not a complete per-band
metadata copy. A reader profile is not an archival manifest.

Each reader-profile key has this creation disposition. Applied means the
native writer must implement the requested encoding; a valid encoding outside
its admitted capabilities raises UnsupportedError (native UNSUPPORTED code 2).
A key is never silently discarded to make a profile writable.

| Profile key | GTiff and COG output | nvJPEG2000 output |
| --- | --- | --- |
| driver | Select the requested canonical driver | Select nvJPEG2000 |
| width, height, count, dtype | Apply dimensions, bands and sample type | Apply dimensions, bands and sample type |
| nodata | Apply when present | Apply when admitted; otherwise capability refusal |
| crs, transform | Apply paired georeferencing; identity with None follows the rule above | Same, using admitted JPEG 2000 georeferencing boxes |
| tiled, blockxsize, blockysize | Apply requested tile geometry or strip geometry; strip width must equal raster width; COG requires tiles | Capability refusal: these profile keys do not select JPEG 2000 tile or code-block geometry |
| compress | Apply the requested TIFF compression | Accept jpeg2000 as the codec request; JPEG 2000 loss/quality controls remain explicit creation options |
| interleave | Apply pixel or band storage when admitted | Accept pixel only when it matches the admitted output encoding; other values are capability refusals |
| photometric | Apply the requested source color space when admitted | Apply gray or RGB when admitted; other values are capability refusals |

An omitted option uses the selected writer's documented default. Without an
explicit photometric or colorinterp, TIFF color defaults follow the reference:
uint8 with three bands is RGB, uint8 with four bands is RGBA, and other
combinations are gray followed by undefined bands. The admitted nvJPEG2000
encoder defaults to gray for one band and RGB for three bands. An explicit
photometric or colorinterp overrides that default; conflicting explicit
values raise ValueError. An unsupported resulting color configuration,
including alpha on the delivered JPEG 2000 encoder, is a capability refusal.
These defaults do not copy a source's colorinterp tuple.

Malformed creation values, conflicting options and unknown creation keys are
invalid arguments: Python raises ValueError (TypeError for a wrong argument
type); native entry points return INVALID_ARGUMENT code 1. Well-formed but
unsupported driver names, encodings or option values raise UnsupportedError
with native UNSUPPORTED code 2. All refusals precede publication. The delivered
Python exception hierarchy does not yet expose every required subclass.
Format-specific creation limits remain explicit; an inspectable profile does
not guarantee
that every source encoding can be written. Writer mutation, buffering, close,
publication and modes follow the
[dataset writer contract](dataset-writer-contract.md#modes-completion-and-publication).
Incremental writing and separate mask persistence are delivered gaps. Their operation-specific semantics are not inferred by
copying arbitrary tags.

Description, unit and admitted key/value/XML-domain persistence use the same
native catalog model as reading. Read-only structural domains are derived
from actual encoding, never blindly copied as user tags. AREA_OR_POINT is a
source semantic tag: preserve it through an explicit metadata copy, and do
not infer its source presence from profile.transform. A writer default may
choose its documented pixel interpretation without claiming source preservation.

## Dataset helper interface and ownership

The required default-image interface is:

| Interface | Result |
| --- | --- |
| `xy(row, col, *, offset="center")` | `(x, y)` scalars or two one-dimensional NumPy arrays |
| `index(x, y, *, op=None)` | `(row, col)` Python integers for one coordinate pair |
| `sample(xy, indexes=None, masked=False, *, stream=None)` | CuPy array of shape `(N, selected_bands)` |

These helpers name the default image's full-resolution grid. They do not
inherit an image, window, output shape or overview from an earlier read.
They add no image-selection argument. The canonical Python
[Affine type](affine-contract.md), [Window value](window-contract.md),
[mask rules](dataset-mask-contract.md)
and [error classes](python-errors-contract.md) retain their owners.

Rust owns affine admission, forward/inverse coordinate evaluation, nearest
pixel classification and source coverage. Extend the affine
validation/inversion owner in [warp.rs](../src/warp.rs); Python must not
create another affine inverse or source-boundary bias. Dataset methods and
the [public affine utilities](affine-contract.md#public-affine-coordinate-utilities)
share these native primitives.
Reuse existing native interfaces; expose only the missing primitives needed
by the helpers, updating affected mirrors, bindings and generated pins together.
This interface does not require a second sampling engine or a matching
Rasterio-style iterator in every native language. Python owns array presentation, argument marshalling and invoking an explicitly supplied Python `op`.
Metadata-only helpers require neither CuPy nor a CUDA context nor pixel decode.

### Existing mechanisms and helper gaps

| Behavior | Existing mechanism | Helper work |
| --- | --- | --- |
| Pixel to world | Extent-free raster_grid::apply_transform and GeoGrid::coordinate | Share native forward evaluation for dataset xy and its offsets/vector presentation |
| World to pixel | Extent-free raster_grid::inverse_transform delegates to warp::invert_affine_transform | Reuse the checked inverse for scalar dataset index; retain imagery admission rather than terrain failure semantics |
| Point sampling | Native device decode owners and point_sampling | Classify device points, group physical decode units and gather ordered rows |

Terrain's sampler reads heights, applies terrain scale/offset and uses terrain
validity/failure rules. It is not an ordinary multiband imagery sampler.
Factor shared affine mechanics where needed; preserve those distinct policies.

## Affine coordinates

Coordinates use the dataset's X/Y axis order and coordinate units. A missing
CRS does not prevent applying a present affine; it means those units have
no declared CRS. Helpers neither reproject nor infer a CRS or sensor model.
For `Affine(a,b,c,d,e,f)`, a pixel-corner position `(column,row)` maps to:

```text
x = a*column + b*row + c
y = d*column + e*row + f
```

`xy` adds the following offsets before applying the full affine, including
rotation and shear:

| offset | Column increment | Row increment |
| --- | ---: | ---: |
| center | 0.5 | 0.5 |
| ul | 0 | 0 |
| ur | 1 | 0 |
| ll | 0 | 1 |
| lr | 1 | 1 |

Row and column inputs are finite real Python/NumPy scalars or one-dimensional
host sequences/arrays. Scalar/scalar input returns two floats. If either
input is a vector, broadcast a scalar or length-one vector to the other's
length, preserving input order, and return two float64 NumPy arrays. Two
empty vectors return two empty arrays; pairing an empty vector with a scalar
or length-one vector is also empty. Other
incompatible lengths raise ValueError. Higher-dimensional arrays, strings,
complex values and CUDA arrays raise TypeError; helpers perform no implicit
device-to-host coordinate transfer. Nonnumeric elements raise TypeError,
nonfinite elements raise ValueError. Unknown offsets raise ValueError.
Forward coordinates may be fractional, negative or outside the image;
`xy` does not clamp or test source coverage.

`index` accepts two finite real scalars, inverts the affine and returns
row before column. Vector arguments raise TypeError. This follows Rasterio
1.4.4's scalar dataset method; its vector `transform.rowcol` function is a
separate API. With `op=None`, select each integer by exact mathematical floor
of the computed binary64 inverse coordinate. Negative coordinates floor
toward negative infinity. Bounds do not constrain the answer: an integer
outside the image is returned rather than clamped or refused.

A supplied `op` must be callable. Invoke it separately on the continuous row
and column, then apply Python `int()` to each result, as the reference's
dataset wrapper does. This permits `math.floor`, `math.ceil` and `round`;
it does not install that rounding policy in the sampler. Propagate callable
exceptions and invalid-result conversion errors. No deprecated `precision`
argument or compatibility warning is added.

Both methods check that the reader is open and use its current native
default-image affine. A call after reader closure raises the common
closed-dataset error. Returned values own their storage and survive later
calls, metadata refresh and reader closure. Neither method decodes pixels
or starts asynchronous work.

The default `transform_method=TransformMethod.affine` requires a native present
affine. The ordinary metadata identity used to present missing georeferencing
is insufficient. A stored identity is admitted. Missing affine raises
UnsupportedError, code 2, including RPC-only or GCP-only datasets.

Explicit `TransformMethod.rpcs` selects the native RPC owner described by the
[RPC contract](rpc-contract.md). Both methods accept `z` in metres and RPC
options for this selection. `xy` returns longitude/latitude; `index` returns
row/column with the same exact floor and user-op rules. Failed computed RPC
points raise before rounding. Missing RPC metadata raises code 2. Full GDAL
mapping bounds remain available to native initialization. GCP and
geolocation-array transformers remain unsupported. Metadata presence never
silently changes the selected transform.

Use the [pixel contract's numerical admission](pixel-contract.md#coordinates).
Nonfinite coefficients and singular or cancellation-indistinguishable linear
parts are native INVALID_ARGUMENT, code 1. `index` and `sample` additionally
require a finite representable inverse. `xy` needs only the forward map.
For `xy` and `index`, a nonfinite computed result raises native INVALID_ARGUMENT,
code 1, before integer conversion or invoking `op`. Point sampling classifies
per-point nonfinite results as outside coverage.

### Integer boundaries

The existing exact-floor rule applies to `index` with its default `op` and
to `sample`. No epsilon, integer snapping or GDAL warp offset is added.
Rasterio's affine index/sample path uses floor too. GDAL 3.8.4's separate
warp sampler can add `1e-10` before integer conversion, as recorded in the
[pixel contract](pixel-contract.md#validity-and-boundaries). This contract
retains that documented difference and makes no decision to change the
shared warp predicate. Coordinate-helper comparisons must exercise the
actual affine helper reference, rather than substitute a GDAL warped pixel.

The [affine compatibility limits](affine-contract.md#compatibility-limits)
record where these selected errors, finite-input admission and keyword
signatures differ from Rasterio. Qualification records those cases as
expected divergences.

## Point samples

`sample(xy, indexes=None, masked=False, *, stream=None)` accepts a GPU-backed
CUDA Array Interface array of shape `(N,2)`, containing X/Y in dataset units.
Native float32 and float64 are admitted without a separate widening array;
each loaded value participates in binary64 affine arithmetic. Widening cannot
recover precision lost in float32 input. Host arrays and iterables raise
TypeError. Wrong rank/shape raises ValueError; unsupported coordinate dtypes
raise TypeError. Positive aligned strides, complete forward extents and the
current device/context follow native array admission.

Band selection follows the ordinary index authority: None means all bands,
a one-based integer selects one band, and a nonempty ordered integer sequence
preserves order and repetitions. Out-of-range indexes raise IndexError, wrong
types TypeError and an empty selection ValueError. The result is one CuPy array
of shape `(N,number_of_selected_bands)`, including `(N,1)` for a scalar band
index and `(0,number_of_selected_bands)` for empty input. Preserve input point
order and repetitions. Selected bands share one native dtype; mixed dtypes
raise UnsupportedError, code 2. There is no promotion, calibration, reprojection,
interpolation or output conversion.

Use the shared checked affine inverse and exact floor. For an in-image point,
copy each selected stored sample independently, including nodata values and
samples marked invalid by a source mask. Outside half-open coverage
`0 <= column < width`, `0 <= row < height`, use effective first-band nodata,
or zero when absent, cast to the selected common dtype. Retain floating NaN
nodata. NaN/Inf coordinates, nonfinite inverse results and coordinates outside
integer range receive this fill. Test finite coverage before integer conversion.
This fill is the reference's unmasked outside value, not a validity claim.

`masked` must be a Python bool; non-bools raise TypeError. True raises
UnsupportedError, code 2, including empty input. Return no mask or validity
object. A fill value cannot distinguish missing data from a valid equal sample.

### Device execution and lifetime

Use existing native TIFF and JPEG2000 device decoders and their admitted
profiles. Missing GPU/codec/profile capability raises UnsupportedError, code 2;
there is no host decoder/upload or decoded-imagery host copy. Python executes
no classification or gather kernel. There is no `out`, public memory budget,
context selector or receipt argument. Host iterator support is absent.

Native classification handles bounded point batches. Source planning groups
physical decode units and reuses them where the decoder supports reuse.
Planning may copy bounded derived integer positions to the host, without
copying input coordinates or decoded imagery. Scratch is independent of total
point count; input and final output scale with N. A required physical tile or
strip may span the raster. Sparse requests must not allocate/decode a complete
raster for convenience. Actual exhaustion retains its resource class.

Omitted stream selects the calling thread's current CuPy stream; an explicit
stream overrides it. Establish same-stream dependencies before return, joining
internal streams. Other consumers require caller dependencies. There is no
unconditional final completion wait. Host I/O, planning, allocation, SDK
constraints and error observation may block as the [array contract](array-contract.md)
requires. Retain coordinates, output, scratch and native source/decoder owners
through completion and failure draining, including after dropped Python
references or reader closure. Output survives close. Calls on an already closed
reader raise the shared closed-dataset error. Empty input still receives
ordinary argument, affine and route admission; masked=True is refused.

## Helper reference and qualification

The Python reference is Rasterio 1.4.4; record its linked GDAL version
separately. The inspected Linux wheel links GDAL 3.10.3. Native pixel
fixtures use GDAL 3.8.4. Neither engine is a runtime dependency.
Reference sources are the released
[transform helpers](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/transform.py),
[sample generator](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/sample.py).

Coordinate qualification uses independent analytic affine examples and the
pinned Rasterio helpers: rotation/shear, all offsets, scalar/vector forward
inputs, scalar inverse, empty/broadcast/error inputs, negative and outside
coordinates, exact/adjacent binary64 integer boundaries, stored identity,
missing affine, singular/nonfinite maps and nonrepresentable inverses.
Computed finite coordinates use a stated small tolerance; indexes and selected
pixels are exact. Include a matrix with exactly representable boundary
coordinates so inverse-rounding differences do not obscure floor behavior.

Sample fixtures require float32/float64 device coordinates, ordered/repeated
points and bands, scalar-index rank, every advertised codec/profile/dtype,
nodata including NaN where admitted, source masks, nonfinite/outside coverage,
invalid inputs, empty arrays, reader close and retained arrays/storage.
Deliberately transpose row/column and substitute the GDAL warp bias in the
comparison harness; each control must fail. No empty comparison passes.

## Reference and delivery boundary

The Python metadata reference is Rasterio 1.4.4. The native metadata target is
ordinary, well-constructed metadata from canonical TIFF/JP2 producers,
including GDAL-produced metadata. For admitted forms, dataset/band scope,
domain order, descriptions and units, empty values, namespaces, Unicode text
keys/values and escaping follow GDAL 3.8.4. The pinned native fixtures compare
these facts against that independent reference.

Native XML handling has three deliberate differences from GDAL 3.8.4:

- Unusual processing instructions can differ in serialized text and admission,
  including whether an XML domain is exposed.
- Native structured XML can accept Unicode attribute names, such as the name
  in `<root 雪="x"/>`, where GDAL exposes no XML domain. XML attribute names
  are distinct from ordinary Unicode metadata text keys and values, which
  remain supported.
- Additional raw JP2 XML association domains that GDAL does not expose are a
  native catalog extension. For example, a labelled association can expose
  `xml:other` and its opaque source text where GDAL lists and returns no such
  domain. Supported GMLJP2 `xml:gml.root-instance` metadata is exposed by both
  native and GDAL.

The first eligible top-level GDAL multidomain box owns the JP2 structured
catalog. Groups within that box merge; nested structured association boxes
do not claim its authority. Raw association extensions retain their own source
text. Per-image ownership, detached lifetimes, explicit unavailable/unsupported
facts and XML safety/resource refusals apply throughout. Catalog availability
describes native facts; it does not certify identical arbitrary-XML admission
or serialization by GDAL.

Tests record the GDAL version linked to Rasterio separately; a newer reference
wheel is not the pinned GDAL oracle. A reproducible shared Rasterio
qualification environment is absent from the repository. Qualification must
pin the Rasterio source or package and its linked GDAL version, then report
API and native-oracle results
separately. This design record is not an installed test dependency or a claim
that reference comparisons run in every gate.

Native extraction, source-domain availability, semantic roles and metadata
serialization belong to Rust and its C ABI, mirrored by C++ and Python.
The delivered native georeference record lacks the GCP-presence fact required
for complete missing-georeferencing warning admission.
Python owns the ordinary value containers and assembles profiles from native
facts. These layers share one metadata authority. Parsing and inspecting
metadata alone require no decoded-pixel transfer, CUDA initialization or CuPy
allocation. This contract changes no codec admission, pixel-array axes,
caller-alias policy or synchronization guarantee.
