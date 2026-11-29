<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sentinel-2 SAFE reader contract

This contributor reference defines the required behavior of the L1C/L2A SAFE
catalog and its band readers. It distinguishes source metadata, effective
reflectance conversion and raw pixel access. The requirements below include
behavior the implementation does not provide; the implementation limits beside
each requirement identify those gaps. The [Python API](python-api.md) and
[capability matrix](capabilities.md) describe delivered interfaces and
qualification.

The native catalog owns product interpretation. Rust, C, C++ and Python expose
the same meaning; bindings do not independently infer processing profiles,
product roots or calibration. Recording this contract does not add those
interfaces or establish that qualification passed.

## Products and schema identification

The catalog covers unpacked, single-granule, compact L1C/L2A products with
spectral JPEG 2000 assets. The standalone L1B profile is specified below.
ZIP transport and multigranule mosaics are outside this contract. The auxiliary
requirements specify a separate native-grid catalog. The subdataset requirements
include auxiliary members of GDAL groups. Each selected spectral asset is one
UInt16 component with precision at most 16 bits and uses the JPEG 2000 backend's
input, feature and stream requirements.

Schema identity and processing baseline are separate facts. Recognized
product/tile namespace families, level and required structure establish a
supported metadata contract. The reference revisions are PSD 14.9, 15.0, 15.1
and 15.2 and their exact attached metadata schema bundles. Minor PSD revisions
can share namespaces, so a namespace alone does not identify an exact revision.
Product and tile metadata must belong to a compatible recognized contract.

A newer processing baseline within a recognized supported contract is not
rejected solely for exceeding an upper baseline limit. Additional optional
metadata is allowed. An unknown schema family or unsupported meaning receives
unsupported code 2; malformed required metadata in a recognized supported
contract receives invalid-argument code 1. Structural checks do not prove that
every future change in meaning is compatible. Runtime parsing neither downloads
schemas nor requires GDAL or whole-document XSD validation.

The implementation matches element local names without checking namespace
families and admits baselines at or above 04.00. It does not establish the
schema-family admission guarantee above, and it rejects every earlier baseline.

## Product root, containment and lifetime

Opening a SAFE directory or its named `MTD_MSIL1C.xml`/`MTD_MSIL2A.xml` entry
must use the same canonical native product root; a bare metadata filename names
the entry in the current directory. A contained metadata symlink
does not change that root to the target's parent. Bindings obtain the root from
the native catalog and resolve catalogued relative paths against it.

cugeo-raster requires metadata used by the reader and spectral asset references
to remain inside the product after symlink resolution. It rejects DTDs and bounds XML parsing to 16 MiB per
metadata file, 2,000,000 parsed nodes, 128 nested elements, 1,024 namespace
declarations and 256 attribute names per tag, namespace declarations included. Opening a selected asset retains the
native containment and file-identity checks. No external entity or schema
resource is resolved during parsing. These are cuGeo parser and filesystem
policies, rather than PSD conformance requirements.

A band reader owns its source independently of the catalog and remains usable
after the catalog closes. Closing the catalog prevents further band opening.
Returned metadata does not borrow the catalog's storage. CUDA output, streams
and completion lifetimes retain the [shared execution contract](pixel-contract.md#execution).

Rust's `Sentinel2Product::root()`, the C ABI's
`cugeo_raster_sentinel2_product_get_root_v1`, C++'s `io::sentinel2::product::root()`
and Python's `product.path` expose the native canonical SAFE directory. The C
accessor copies UTF-8 into a caller-owned buffer; its required byte count includes
the terminating NUL. A null buffer with zero capacity queries that count.
If the canonical root is not representable as UTF-8, the accessor returns
invalid-argument code 1, sets the required count to zero and clears any writable
nonempty buffer. C++ propagates that typed error; Python catalog construction
raises with code 1 and closes its native handle. Rust's path-valued root retains
the filesystem bytes, and native catalog opening does not require a UTF-8 root.

## Spectral assets and resolution selection

Band names identify physical spectral bands. A catalog descriptor identifies
an asset by band and stored resolution, reports its relative path and records
whether the file is present. Descriptors are ordered by physical band ID and
then stored resolution. A recognized reference to a missing file remains in
the catalog. Opening that selected missing asset returns I/O code 4; an unused
missing asset does not prevent opening another band.

Known auxiliary images such as TCI, AOT, WVP, SCL and quality masks are excluded
from this spectral catalog. Unrecognized asset names are also ignored, subject
to the existing product, granule and containment checks. A structurally accepted
catalog may contain zero recognized spectral references. Requesting an
uncatalogued band returns invalid-argument code 1. The reader does not recover
unreferenced bands by scanning the filesystem.

Native spatial resolution is a band's nominal pixel spacing at acquisition.
Stored resolution is the pixel spacing of a particular delivered image file.
For L1C spectral assets, the PSD native-band mapping assigns stored resolution:

| Resolution in metres | Bands |
| --- | --- |
| 10 | B02, B03, B04, B08 |
| 20 | B05, B06, B07, B8A, B11, B12 |
| 60 | B01, B09, B10 |

`Spectral_Information_List` may be absent or contain a subset of bands. Present
entries must have valid, unique band identities and agree with this native
mapping. Missing optional entries do not invalidate a catalog or band.

L2A can deliver the same band on several grids. B02 has a native spatial
resolution of 10 m; its 20 m and 60 m files are resampled representations of
that band. The product image reference identifies the stored grid:

| L2A image reference | Stored pixel spacing | Tile grid used by the reader |
| --- | --- | --- |
| `IMG_DATA/R10m/..._B02_10m` | 10 m | 10 m |
| `IMG_DATA/R20m/..._B02_20m` | 20 m | 20 m |
| `IMG_DATA/R60m/..._B02_60m` | 60 m | 60 m |

The directory (`R10m`, `R20m` or `R60m`) and filename suffix (`_10m`, `_20m`
or `_60m`) in an L2A reference must agree. A B02 entry in
`Spectral_Information_List` describes its native 10 m resolution and must
agree with the native-band mapping. Opening B02's 20 m file must instead use
the 20 m tile grid; the native 10 m metadata does not conflict with that
stored grid.

Opening a band requires an explicit stored resolution when several are
referenced. A unique band/resolution descriptor can be opened with resolution
omitted. Repeated descriptors for the same band and resolution remain invalid.

The implementation parses L2A stored resolutions but requires a complete
13-entry spectral list for both levels. L1C obtains its resolutions from that
list rather than independently applying the native mapping. Neither level
checks spectral-entry resolutions against the native mapping. L2A reads its
stored resolution from the filename suffix without comparing it to the
directory.

## Native-grid auxiliary assets

The auxiliary catalog and reader expose TCI, SCL, cloud and snow
probabilities, AOT and WVP through `assets` and `open_asset`. The
[capability matrix](capabilities.md) lists delivered profiles.

The native catalog identifies an auxiliary asset by kind and stored
resolution. Python exposes these descriptors as `product.assets` and opens
one with `product.open_asset(kind, resolution_metres=...)`. Rust, C and C++
use the same typed kind and stored resolution. Each descriptor carries its
contained path relative to the product and a snapshot of file presence.
The catalog checks the relative path syntax of references at other resolutions
and ignores those references for selection, including 10 m AOT and WVP.
Omitting the resolution is valid when the product references one admitted
resolution for that kind. Multiple admitted resolutions require an explicit
choice. A request for a resolution outside the kind's profile returns
unsupported code 2. An admitted resolution absent from the catalog returns
invalid-argument code 1.

| Kind | L1C stored resolution | L2A stored resolutions | Stored samples |
| --- | --- | --- | --- |
| True color image (TCI) | 10 m | 10 m, 20 m, 60 m | UInt8 red, green, blue |
| Scene classification (SCL) | | 20 m, 60 m | UInt8 class codes |
| Cloud and snow probabilities | | 20 m, 60 m | UInt8 percentages |
| Aerosol optical thickness (AOT) and water vapour (WVP) | | 20 m, 60 m | UInt16 digital numbers |

Use the tile grid for the asset's stored resolution and require any embedded
JP2 grid to agree. Product image references identify TCI, SCL, AOT and WVP.
Tile quality mask references identify cloud and snow probabilities. The
catalog uses the profile's path and resolution rules with the same containment
validation as spectral reads. It retains references to missing files so
discovery can report partial deliveries. It reads only metadata-referenced
assets. The GDAL-compatible TCI subdataset selects the 10 m RGB asset.

The opened reader carries product metadata separately from the generic
per-component band information. Python exposes it as `reader.sentinel2_asset`.
It includes the kind, any nodata declared for that asset, source units,
quantification and exact SCL class labels. SCL class labels come from the
product declaration, including its nodata class. Treat nodata as asset
metadata and preserve it in the raw samples. Spectral special values apply
to spectral bands. Missing class metadata leaves the catalog usable and
returns invalid-argument code 1 when opening SCL. Invalid
present class records or conflicting references for a supported kind and
resolution invalidate the catalog with code 1. Ambiguous or invalid selection
returns code 1. A selected file that is missing returns I/O code 4.

Native-grid reads preserve the stored components and numeric samples. TCI
keeps RGB order. Probability values are percentages. AOT and WVP use their
own source units and quantification. The reader applies no reflectance
offset, threshold, mask or normalization.

Standalone pixel reads from `open_asset` admit full-resolution reads and
in-bounds integer windows whose output dimensions match the window. An affine
with unchanged pixel spacing and a nonnegative integer pixel translation is
admitted when it describes such a window. Reduced resolution, fractional
translations, scaling, rotation, reflection, shear, resizing and out-of-image
sampling return unsupported code 2 before pixel writes. Bounded window reads
clip to the image and preserve the stored grid of the clipped window. A bounded
read with empty output returns an empty array. Prepared, explicit comparator
and batch pixel reads of the standalone source also preserve the stored grid.
A caller can run explicit resampling on the result. Grouped readers follow
the subdataset requirements below.

TCI validity masks use the ordinary JPEG2000 mask rules. They admit nearest
resizing and boundless integer windows. In-bounds TCI mask samples are 255,
and boundless padding is 0.

## Subdataset discovery and reopening

Compact L1C and L2A products expose 10 m, 20 m and 60 m numeric views.
L2A numeric discovery requires each group member to be referenced by the
product. The numeric views can read the stored SCL samples when scene-class
labels are absent. A referenced file can be absent, with an I/O error raised
when that file is selected. Both levels expose the TCI view when the product references
its stored 10 m true-color image.
Rust, C and C++ use typed identifiers. Python exposes canonical names
through `product.subdatasets` and reopens them with `cugeo.raster.open`.
Grouped reads return raw UInt16 for numeric groups and raw UInt8 for TCI.
Numeric L2A groups widen stored UInt8 auxiliary values exactly. Uniform batches use NCHW order.

### Compatibility boundary

Subdatasets cover the admitted unpacked, single-granule compact L1C/L2A
profiles. Each advertised group has the complete membership and order of
GDAL 3.8.4's default SENTINEL2 view, including auxiliary members. A spectral
subset must not use that group's identifier. There is no additional
all-assets-at-one-stored-resolution selector; explicit spectral selection
already serves that use case.

Support can be delivered per group and level. Discovery lists only groups
whose metadata ownership and complete indexed read operation are implemented.
An unavailable optional codec does not remove a group: metadata opens without
it, and reads return missing-capability code 2. A capability matrix must name
omitted groups. Complete discovery compatibility for a level requires all
three numeric groups and its TCI group. No L2A compatibility claim follows
from L1C support or from a spectral-only common-grid reader.

TCI is a separate three-component UInt8 RGB view on its supplied 10 m grid;
it does not apply spectral reflectance offsets. PREVIEW belongs to the
noncompact product profiles and receives unsupported code 2. L1B identifiers,
tile-metadata identifiers, multigranule mosaics and ZIP/VSI/remote SAFE
transport receive unsupported code 2. Existing standalone L1B band opening
is separate. The [TIFF page subdataset contract](portable-tiff-decode.md#page-subdatasets)
governs TIFF identifiers.

### Native identifiers and discovery

Rust, C and C++ discover subdatasets as typed identifiers and reopen groups
directly from those values. Each identifier contains the UTF-8 product XML
path, the L1C or L2A level, a selector with four cases (10 m, 20 m, 60 m and TCI),
and a positive uint32 EPSG code. Callers can inspect those fields without
parsing a name. Rust and C++ return values with owned paths. C copies the
typed fields and UTF-8 path into caller-owned storage. Its path-size query
includes the terminating NUL and insufficient capacity returns code 3. A C
open call borrows its input path only for the call. A returned identifier
remains usable after the catalog closes, and releasing the identifier after
opening a reader does not affect that reader.

Discovery orders the numeric selectors 10 m, 20 m and 60 m, followed by TCI.
Within each selector, EPSG codes are ascending. The single-granule profile
has one EPSG code. A selected SAFE group has no subdatasets.

### Python discovery and string grammar

An open Python product exposes `subdatasets` as a fresh `list[str]` by
formatting the native identifiers in discovery order. A selected SAFE group
exposes an empty list. Access on a closed catalog
or reader raises its existing closed-object `ValueError`. A returned list
remains independently usable and mutable.

A product catalog raises unsupported code 2 for `tags(ns="SUBDATASETS")`
until the raw name and description domain is exposed. A selected group
returns an empty dictionary for that domain.

Python emits names in these forms:

```text
SENTINEL2_L1C:<XML-path>:<selector>:EPSG_<code>
SENTINEL2_L2A:<XML-path>:<selector>:EPSG_<code>
```

`selector` is exactly `10m`, `20m`, `60m` or `TCI`, with case significant.
`code` is positive ASCII decimal without a sign, whitespace or leading zeroes,
within uint32 bounds. The XML path is nonempty UTF-8 and contains no NUL.
Spaces and colons are literal path characters; quotes and percent escapes
have no special meaning. Split the level prefix first and the final two
colon-delimited fields from the right, leaving the path intact.

Discovery returns an absolute XML entry path formed from the native canonical
product root and its named `MTD_MSIL1C.xml` or `MTD_MSIL2A.xml`. Directory,
relative XML and absolute XML entry points therefore emit the same names.
Do not independently resolve a metadata symlink and change the established
root. Directly supplied typed identifiers and Python names may use relative
XML paths, resolved against the working directory when opened. Discovered
identifiers remain independent of later working-directory changes. Reopening
reparses the product at that path and validates its level, containment and
selected grid without retaining a catalog. A later open uses the files present
at that time.

Canonical grammar is the supported subset of GDAL's permissive parser.
Case variants, omitted `m`, integer-prefix spellings such as `20metres`, signed
or padded numbers and trailing numeric text receive unsupported-meaning
code 2. They are not classified as invalid merely because cuGeo excludes
them. Missing delimiters, empty paths and embedded NUL receive invalid-argument
code 1. An unknown selector or out-of-range numeric meaning receives code 2.
A canonical level that disagrees with the opened product, or an EPSG code
absent from its grids, receives code 1. A missing named XML receives I/O
code 4. Recognized unsupported transport/driver forms receive code 2 before
local file dispatch. Ordinary local file paths retain ordinary dispatch.

### Membership, indexing and resolution

The following order uses SAFE physical names; `tags(i)["BANDNAME"]` uses
GDAL's unpadded names, such as `B4`, `B2` and `B8A`.

| Level | Selector | Ordered members |
| --- | --- | --- |
| L1C | 10m | B04, B03, B02, B08 |
| L1C | 20m | B05, B06, B07, B8A, B11, B12 |
| L1C | 60m | B01, B09, B10 |
| L2A | 10m | B04, B03, B02, B08 |
| L2A | 20m | B05, B06, B07, B8A, B11, B12, AOT, CLD, SCL, SNW, WVP |
| L2A | 60m | B01, B09, AOT, CLD, SCL, SNW, WVP |

These are compact-profile groups, rather than the union of files in an L2A
resolution folder. L1C `10m` index 1 is red B04 and index 3 is blue B02.
If an L2A product references B02 at 10, 20 and 60 m,
`open_band("B02", resolution_metres=20)` selects its supplied 20 m file.
The L2A `20m` group still begins with B05 and has no B02 member.
The L2A `10m` group's index 3 selects B02's supplied 10 m representation.
No source is silently resampled to manufacture a missing group member.

EPSG chooses an existing product grid and never requests reprojection.
Stored pixel spacing selects the delivered source; JPEG 2000 discard level
selects a codestream reduction of that source; output shape belongs to the
ordinary read's separately supported sampling contract. None changes group
membership or substitutes for another resolution selector.

A selected reader exposes ordinary `count`, one-based `indexes`, ordered
`dtypes`, width, height, transform and CRS. Numeric groups expose UInt16
samples, including exact widening of narrower unsigned auxiliary sources.
TCI exposes three UInt8 bands in RGB order. `descriptions` is a tuple of
per-band descriptions from the pinned reference, with its spelling and units;
band tags preserve BANDNAME and the applicable source metadata. TCI tags and
descriptions follow the TCI reference rather than inferred spectral metadata.
Per-band source radiometry, optional conversions, nodata, scales and offsets
remain ordered native metadata. Auxiliary values retain their own units and
scales; spectral quantification/offsets are never applied to them. Reads
preserve raw samples and perform no implicit masking or reflectance conversion.
No optional synthetic alpha band is added.

L1C and L2A subdataset tags preserve the text reported by the pinned GDAL driver for
admitted XML, including trailing spaces and empty text values. Copied
`Product_Info`, `Datatake`, `quality_check` and `Image_Content_QI` fields use
the first text node. Scalar quality indicators, radiometry, special values and
band metadata tags that require a single text node are absent when markup
adds a sibling. The scalar rule includes L2A BOA, AOT and WVP quantification
tags. The group's processing baseline and selected reader band metadata use
the validated value from the same product snapshot. The product exposes that same
validated baseline even when the source tag is absent. L1C and L2A product and
standalone band metadata preserve the copied text for these fields, including
trailing spaces, first-text values and empty CDATA. Their
`PROCESSING_BASELINE` tag reports the validated baseline.

### Read ownership, errors and qualification

Rust owns the identifier fields, canonical name parsing and formatting,
group construction, ordered source/component selection and metadata. Python
dispatch recognizes names before file probing. The native parser converts
them to the same typed values that Rust, C and C++ pass to the shared validation
and open path. C exposes owned reader handles, metadata and indexed reads.
C++ and Python adopt those same owners. The shared native JPEG 2000 selection/read
owner performs source binding, decode, ordered gathers, completion and receipt
aggregation. Repeated band indexes retain repeated writable output channels.

Group opening owns metadata without requiring a codec or every image file.
Discovery does not erase a member because its referenced file is missing.
Reading selected missing members returns I/O code 4. A subset can read its
available sources while other members are missing. The pinned GDAL fixture
probe records zero-filled samples for a missing selected source. Every
selected source retains contained-file and
identity checks, canonical-grid validation and transactional failure draining.
Invalid selected metadata or indexes receive code 1. Unsupported profiles or
packing receive code 2, insufficient caller-buffer capacity receives code 3,
and a resource limit receives code 8.

Each Python group `read` or `read_many` opens the sources needed for that call
and releases the selection owner afterward. A later call binds the current
contained files and can observe their replacement or removal. An explicitly
opened native selection survives catalog closure and retains its sources until
it closes. Results and in-flight operations retain allocations, sources and
execution resources through safe completion,
independently of catalog or reader closure. Ordinary arrays follow the approved
scalar-HW/sequence-CHW and batch-NCHW contract, including sequence duplicates,
CuPy-default allocation, caller-output identity/residency and selected-stream
ordering. Supported NumPy output remains explicit and requires no CuPy import;
an unavailable host decoder receives code 2 without device staging. Physical
packing limits, completed-receipt waits and observable decode errors remain
explicit. Caller-buffer non-overlap is a caller obligation. No new cache,
parse-count, isolation, allocation provider or performance guarantee is implied.

The reference is GDAL 3.8.4 `frmts/sentinel2/sentinel2dataset.cpp` and Rasterio
1.4.4 `rasterio/_base.pyx`. The inspected source SHA-256 values are respectively
`26be50fb1c2eba5e859cee9086d2dc4f5cd5f180d3ce2d5a85728c463ba39fab`
and `3b1c2c0b194635b9a6cae68f43dfc0ba61ccb8251e743df4ef938dbc48e082b9`.
Source inspection establishes this design comparison, not an executed reference
build. Qualification must record Rasterio 1.4.4 linked to GDAL 3.8.4, codec
identities and source/build provenance before recording metadata or pixel parity.
Verify typed discovery and direct reopening after catalog closure, including
caller-owned C path storage, and compare the resulting reader with one opened
through Python's name. Compare Python names after absolute-path normalization.
Compare exact member order, descriptions, tags and independent GDAL pixels. Preserve
GDAL-readable controlled fixtures separately from abbreviated parser fixtures.
Authentic L1C/L2A checks cover every claimed group member, selected reads,
duplicates, output/lifetime/stream/receipt behavior and typed negative controls.
Missing inputs are skipped or unqualified; empty comparisons cannot pass.

## Tile grids and duplicate records

Tile metadata supplies each resolution's dimensions, EPSG CRS and pixel-corner
transform. Resolution keys are numeric integers: `010` and `10` identify the
same 10 m grid. Match `Size` and `Geoposition` by numeric key. In document order,
the last matching `Size` supplies dimensions and the last matching
`Geoposition` supplies the origin, following GDAL 3.8.4. The two record kinds
are selected independently. Identical or conflicting duplicates alone do not
cause refusal; changing their order can change the selected geometry.

Required fields and malformed values retain their validation; precedence does
not authorize skipping malformed records. Dimensions must be positive, and
`XDIM`/`YDIM` must equal the positive/negative resolution in metres. The JP2
dimensions must match the selected grid exactly. A JP2 without embedded
georeferencing uses tile metadata. Embedded georeferencing must have area
interpretation. Its EPSG and transform must match each corresponding catalog
fact that is present. Transform coefficients use the comparison
`abs(a-b) <= 1e-9 * max(abs(a), abs(b), 1)`.

An unknown catalog CRS or affine supplies no comparison constraint for that
fact. Embedded metadata still passes the JP2 parser's own validation and the
area-interpretation check. Band metadata preserves the catalog's absence;
it does not fill unknown catalog geometry from the embedded georeference.
The independently owned JP2 source retains its embedded metadata.

Catalog and band map CRS, grid and band affine transforms, and source
quantification have explicit availability. Rust uses `Option` for these facts;
Python uses `None`. In the C records and their C++ aliases, `has_epsg`,
`has_transform` and `has_quantification` independently govern their respective
payloads: 0 means absent and 1 means present. An absent payload has no numeric
interpretation. Dimensions remain available independently of map geometry.

All admitted modern L1C/L2A products supply these facts. Missing required map
geometry or quantification still fails admission; the optional representation
does not widen the supported product scope. Python omits `QUANTIFICATION_VALUE`
when the source Q is absent and preserves `None` geometry through `refresh()`.
The catalog and band metadata C records require their exact `abi_size`;
a mismatched size returns invalid-argument code 1 before writing payloads.

## Source radiometry and effective conversion

Source offset and effective conversion are separate values. The source offset
has exactly one state:

| Source state | Numeric source payload | Source offset tag |
| --- | --- | --- |
| `Numeric` | Supplied finite numeric value | Supplied numeric value |
| `NotApplicable` | Unavailable | Literal `Not applicable` |
| `Absent` | Unavailable | Omitted |

Malformed or nonfinite numeric source values, invalid band IDs and repeated
offset entries remain invalid metadata. Quantification must be finite and
positive. `NotApplicable` is distinct from zero and from absence. The schemas
permit the literal; it does not establish an alternative reflectance conversion.

An effective conversion is one optional record containing finite `scale` and
`offset` together. For ordinary valid samples it expresses:

```text
reflectance = DN * scale + offset
```

For an applicable numeric source offset `A` and present quantification `Q`, the
coefficients are `scale = 1/Q` and `offset = A/Q`. If either coefficient is
nonfinite, no conversion record is exposed. The finite numeric source offset
and quantification remain intact; arithmetic overflow does not change the
source state to `NotApplicable` or `Absent`. An absent Q supplies no conversion
and does not change the source-offset state.

Explicit `NotApplicable` supplies no conversion. A missing modern offset also
supplies no conversion; absence alone never establishes zero. Raw DN access to
an affected band remains available when its source and geometry are valid, and
unrelated bands remain usable. Reads do not apply radiometry or implicitly
convert raw samples to reflectance. Source nodata and saturation codes are
handled separately from ordinary-sample conversion.

The cross-language representation preserves the same state and optional pair:

| Surface | Required representation |
| --- | --- |
| Rust | Source enum with numeric payload only in `Numeric`; optional effective conversion record |
| C/C++ | Explicit source-state discriminator; numeric payload valid only for `Numeric`; one presence indicator governing both conversion coefficients |
| Python | Immutable typed source state/value and optional immutable conversion record |

Python band readers expose these facts through `reader.radiometry.source_offset`
and `reader.radiometry.conversion`. The source record carries a
`Sentinel2SourceOffsetState` and a finite `value` only for `NUMERIC`;
the other states carry `None`. The conversion record carries `scale` and `offset`.
An unavailable source or conversion payload has no numeric interpretation.

Ordinary Python `scales` and `offsets` retain numeric convenience values. With
an established conversion they expose its coefficients. Without one, the
single-band defaults are `(1.0,)` and `(0.0,)`, following Rasterio's convention
for absent numeric transforms. These defaults do not establish that DN equals
reflectance; conversion availability is determined by the optional record.

The delivered modern L1C/L2A reader implements this state/pair model. Lower-level
Python band metadata retains `None` and `ABSENT` coefficient status when no
conversion exists, including after `refresh()`. Numeric source tags retain the
binary64 source value; formatting may use scientific notation. These host
metadata guarantees establish no additional authentic-product GPU qualification.

## Historical processing profiles

Effective conversion depends on the recognized processing profile, including
level, baseline and required metadata facts. Exactly these historical profiles
have an established zero-offset interpretation under this contract:

| Level | Processing baseline | Source offset state | Effective conversion |
| --- | --- | --- | --- |
| L1C | 02.08 | `Absent` | Scale 0.0001, offset 0 |
| L2A | 02.12 | `Absent` | Scale 0.0001, offset 0 |

Each requires recognized PSD14 product/tile structure, compact single-granule
JPEG 2000 organization, quantification 10000, source special codes 0/65535 and
wholly absent appropriate offset lists and entries. Their historical PSD14
structure predates the offset lists made mandatory by the pinned PSD 14.9
bundle. Empty lists are explicit lists, not absence. Do not admit the swapped
level/baseline pairs or infer a profile from filenames, acquisition dates,
tiles or fixture identities.

Unselected pre-04.00 pairs return unsupported before parsing their radiometry.
For selected recognized profiles, malformed required numeric values, invalid
band IDs and repeated recognized values return invalid-argument first; a
well-formed explicit offset list, including an empty one, then receives
unsupported. Preliminary XML/root/type checks retain their precedence. These
rules do not authorize zero for a missing modern offset.

The zero-offset interpretation comes from the historical processing profile's
conversion rules. GDAL 3.8.4 returns raw DN and leaves a missing source-offset
tag absent; it does not construct the effective conversion record defined here.
Its SAFE driver has no pre-04.00 baseline gate. cugeo-raster's implementation
does have that gate and rejects these historical profiles.

## Special pixel values

Nodata and saturation independently identify special stored pixel codes. Preserve
supplied values according to the metadata schema's `xs:int` contract: signed
32-bit integers from -2147483648 through 2147483647, with an optional sign,
leading zeroes and surrounding XML whitespace (space, tab, CR and LF).
Reject fractional, malformed, nonfinite or repeated recognized entries
with invalid-argument code 1; do not truncate or round a fractional value.

Missing records remain unknown independently, with absent native presence and
Python `None`. Omit their source tags and retain raw DN access. Do not infer
nodata 0, saturation 65535 or a mask from an absent entry. A historical profile
can require particular special codes as an admission predicate without inventing
missing values.

Accepting missing records is permissive relative to the inspected schemas;
fractional rejection is stricter than GDAL 3.8.4's source-metadata behavior.
GDAL special-value tags, its spectral nodata getter and optional alpha behavior
are distinct comparison surfaces. Source tags expose the complete integer value
in decimal form; they do not preserve the original sign or leading zeroes.

## Python arguments and typed errors

Only `resolution_metres=None` means unspecified in Python. Explicit arguments
must implement the integer-index protocol and lie in `[1, 4294967295]` before
ctypes conversion. Non-index values raise `TypeError`; zero, negative and
out-of-range values raise `ValueError`. An in-range integer with no matching
asset follows native selection's invalid-argument result. Closed-product access
retains its existing `ValueError` behavior.

| Native code | Relevant SAFE meaning |
| --- | --- |
| 1, invalid argument | Malformed required metadata, invalid/ambiguous band selection or a reference outside the product |
| 2, unsupported | Unknown schema meaning, unsupported packaging/profile, unavailable backend capability or the XML byte limit |
| 3, buffer error | Insufficient caller-owned buffer capacity |
| 4, I/O | Missing selected referenced file or failed source access |

Callers classify failures by typed codes or language exceptions, never message
text. Missing conversion alone does not refuse raw band access. Existing parser
bounds and containment checks retain their rejection behavior: exceeding
16 MiB returns code 2, while exceeding 2,000,000 XML nodes, nesting elements
deeper than 128 levels, declaring more than 1,024 namespaces or putting more
than 256 attribute names on one tag returns code 1. The nesting check runs before the XML parser, so an over-deep
document fails without exhausting the process stack. The namespace and attribute checks run
there too, in the same pass. The XML parser compares each attribute and
namespace declaration with the earlier ones on its element, so work grows with
the square of the attributes per element; at most 256 per element, and at
least five source bytes per attribute, bound these duplicate checks to 25.5
comparisons per source byte, linear in the document. The parser also scans the
declarations in scope to resolve each prefixed attribute's namespace; the
1,024-declaration limit bounds that scan to 1,024 comparisons per prefixed
attribute.

## Reference fixtures and qualification evidence

GDAL 3.8.4 defines independent metadata/raw-pixel comparisons. Its SAFE driver
uses built-in band knowledge, constructs some source paths and follows
last-matching grid-record precedence. It does not certify the chosen stricter
special-index policy or the processing-conditioned conversion record. Rasterio's
scale/offset defaults are interface conventions, not reflectance calibration.
Neither reference is a runtime fallback.

Controlled product/tile XML representing the four reference PSD revisions must
validate against its exact metadata XSD roots and complete local import closure.
Disk-structure XSDs and scalar-type checks do not establish complete metadata
validity. Pin original PDF/bundle and fixture identities; generate compact
fixtures through their owner. Optional valid variants and deliberately malformed
controls remain separate. The abbreviated example-namespace fixtures do not
establish full schema conformance.

Historical-profile fixtures follow the profile constraints above, their cited
historical specification and the pinned GDAL 3.8.4 oracle. Record the supporting
specification and source identities. These fixtures do not establish conformance
to the four reference bundles, which require the offset lists absent from the
historical profiles.

Qualification selects explicit band/stored-resolution pairs throughout opening,
oracle asset identity, reports and reads after catalog closure. L2A defaults
exclude B10. Name-only opening cannot qualify an ambiguous stored representation.
The delivered qualifier accepts repeatable `--band BAND[:METRES]` selections
and level-specific explicit defaults. Its component, selected-grid geometry
and native-band source-radiometry references remain separate, with missing
evidence reported as unqualified. Synthetic host checks of those comparisons
do not establish authentic L2A qualification.

Authentic-product qualification requires original source identities, hashes,
level/baseline, bands/resolutions, build, oracle and device evidence. Required
comparisons include metadata and raw full/window/reduced reads, caller-output
padding, nondefault streams and reader lifetime. A missing fixture or route is
skipped or unqualified; zero comparisons and corrupt present inputs cannot pass.
Small schema-valid fixtures, original component JP2 decoding and complete SAFE
qualification establish different guarantees.

The authenticated T18TWL L1C and L2A baseline 05.12 products qualified for
all four advertised groups on L40S. Rasterio 1.4.4 linked to GDAL 3.8.4
supplied the reference for discovery, group metadata and exact pixels.
Every grouped read used an explicit nvJPEG2000 pool with 2 GiB of device
capacity and 64 MiB of pinned capacity. The
[qualification inputs](product-qualification-inputs.md)
record the commands and the separate spectral band-view results.

## Specification and implementation references

The [official Sentinel-2 document index](https://sentiwiki.copernicus.eu/web/s2-documents)
provides the Product Specification Documents. PSD sections 4.9 and 4.10 describe
L1C and L2A products. PSD section 1.1 describes the two PDF attachments. The
`Schema` bundle contains both metadata schemas and physical-structure schemas.
For product/tile XML validation, use `S2_User_Product_Level-1C_Metadata.xsd`,
`S2_User_Product_Level-2A_Metadata.xsd`, `S2_PDI_Level-1C_Tile_Metadata.xsd`
and `S2_PDI_Level-2A_Tile_Metadata.xsd` with their complete import closure.
The bundle's `STRUCTURE/*_Structure.xsd` files are informational descriptions of
disk organization, as PSD section 3.4.3 explains. The separate `SAFE` bundle
contains SAFE manifest examples and their corresponding `xfdu.xsd` schemas.

| Reference PSD | Original PDF SHA-256 |
| --- | --- |
| 14.9 | `3f6456a05d7067b17f695e99173e7a8a9c1dca6fd14522d1b2db087198f991f9` |
| 15.0 | `72424fb2826c4d4f171171a668488cf682484bc5b98be35abb02bb555bdb26db` |
| 15.1 | `4acfc4eb4e7a199f1ebebd41a162b301bd82022ab5746a66ec9432bf9756b80e` |
| 15.2 | `8e7784899565decb9f917e70a8f7c775aee5ebedadf2bfe681f404740b06fcd4` |

The native implementation is in [sentinel2.rs](../src/sentinel2.rs), its
[C binding](../src/ffi/sentinel2.rs) and the [public header](../include/cugeo/raster/raster.h).
The [Python binding](../cugeo/raster/io/sentinel2.py) supplies ordinary band
readers. [ABI](../tests/abi/README.md) and [API](../tests/api/README.md) generators
pin their surfaces. Qualification uses the [SAFE comparison tool](../tools/qualify-sentinel2-safe.py).
The [fixture generator](../scripts/generate_sentinel2_safe_fixtures.py) produces
synthetic SAFE test fixtures using GDAL-written JP2 assets.
The pinned [GDAL driver](https://github.com/OSGeo/gdal/blob/v3.8.4/frmts/sentinel2/sentinel2dataset.cpp)
and [Rasterio scale/offset accessors](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_base.pyx#L724-L762)
are external reference implementations.

## Standalone L1B raw-reader profile

PSD15 standalone granule directories and their original metadata XML use the
same native catalog. PSD15.2 sections 3.9 and 4.8.1 and the complete external
L1B XSD closure define the profile; PSD15.1 is checked compatibility evidence.
The first-party fixture generator and `L1B_SCHEMA_VALIDATION.json` under
`tests/data/sentinel2_safe` record exact-byte offline validation with xmlschema
3.4.3. Runtime and ordinary host tests load neither XSDs nor that validator.

The native owner combines XML meaning, PSD naming grammar and contained
manifest references. It reads all three independent dimension records and
checks a selected JP2's shape and unsigned 13-bit precision. Missing unrelated
assets do not prevent selecting a present band. Physical-band order includes
B8A/B10 and excludes QA/previews. Canonical-root, bounded XML and selected-file
identity rules apply to metadata used by the reader and spectral imagery.
Ignored schema, QA and auxiliary references must use syntactically valid relative
paths, but do not undergo filesystem resolution or require available targets.

L1B has POINT source interpretation and no map affine, CRS, source Q, source
offset or effective conversion in this profile. L1C/L2A baseline and reflectance
rules do not apply. Source identity, baseline, sensing time, footprint, angles,
RASTER_CS_TYPE and PIXEL_ORIGIN remain native-owned text. The footprint supplies
no public GCP, raster CRS or fitted affine. Ordinary reads preserve raw DN and
numeric convenience defaults; precision implies no nodata or saturation code.
Sensor modeling, geolocation, radiance/reflectance operations, quality-mask
reading and user-product aggregation are outside the raw-reader profile.

The [authentic L1B qualification](product-qualification-inputs.md#qualify-the-original-l1b-raw-bands)
authenticates the pinned original granule XML, `manifest.safe` and 13 analytical images before
device comparisons. It checks all three original dimensions, unsigned 13-bit
storage, source text and absent map/calibration fields against independent
XML/GDAL evidence. Its full/window/reduced, padded, non-default-stream,
refresh and retained-reader comparisons qualify that packet. The record names
the selected native artifact and the GDAL reduction/GCP boundaries; it does
not broaden the sensor or radiometry interface.
