# Resampling interface contract

This contributor contract defines Python resampling values, normalization and
operation admission. The [Python guide](python-api.md#bands-windows-output-shape-and-resampling)
describes their use. Method recognition adds no sampling algorithm or runtime
qualification.

## Public values and inputs

`cugeo.raster.enums.Resampling` is a cuGeo-owned `enum.IntEnum`. Rasterio is not a runtime dependency. Canonical
members match [Rasterio 1.4.4](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/enums.py):

| Name | Integer ID | Native imagery ID |
| --- | ---: | ---: |
| nearest | 0 | 1 |
| bilinear | 1 | 2 |
| cubic | 2 | unavailable |
| cubic_spline | 3 | unavailable |
| lanczos | 4 | unavailable |
| average | 5 | unavailable |
| mode | 6 | unavailable |
| gauss | 7 | unavailable |
| max | 8 | unavailable |
| min | 9 | unavailable |
| med | 10 | unavailable |
| q1 | 11 | unavailable |
| q3 | 12 | unavailable |
| sum | 13 | unavailable |
| rms | 14 | unavailable |

Enum iteration describes recognized names, not executable methods. Uppercase
aliases are absent. Explicit serialization uses `.name` for the lowercase name
and `int(member)` for the public ID; deserialization validates the operation
again. Do not use `str(member)` as a method name or persist native IDs as public
IDs. Existing textual receipt and plan-explanation fields keep lowercase names.

Every Python imagery sampling boundary uses one normalizer, including ordinary
and batch reads, reusable affine/reprojection/orthorectification plans, prepared
JPEG2000 affine reads, compound sampling specifications and overview profiles.
It accepts the cuGeo enum, Rasterio `Resampling` members and integer scalars
implementing `__index__`, including NumPy integer scalars. External integer
enums are interpreted by integer value; the normalizer does not import or
inspect Rasterio. Python and NumPy booleans, strings, bytes, floats, `None`,
arrays and non-scalar values raise `TypeError`. An integer outside the table
raises `ValueError`. There is no float truncation or string conversion.

After normalization, a recognized method unavailable to the operation raises
`UnsupportedError` with `code=2` (`CUGEO_RASTER_UNSUPPORTED`), a missing-capability
refusal. Admission runs even for identity grids and direct decode, before
submitting work or modifying output. Diagnostics name the method and operation;
callers classify by exception type and code. For these method-admission failures,
the Python binding sets code 2 itself. This extends the exception attribute
contract beyond native failures: other binding-raised failures keep `code=None`
unless their own contract specifies a code. An admitted method proceeds to the
existing route checks. Missing CUDA, codec or coordinate features retain their
native codes, including code 5 for CUDA unavailability; resource failures retain
their resource classification. No route substitutes nearest or another backend.

## Arguments and mapping ownership

Python imagery arguments and readable plan properties use `resampling`.
Properties return canonical cuGeo `Resampling` members, regardless of the
accepted input form; they do not return strings or raw integer IDs. The writer's
`overview_resampling` property returns that enum or `None`. Native-field
construction uses the shared adapter rather than string comparisons or enum
truthiness, since nearest has public value zero.
Reads, affine warp and reprojection default to `Resampling.nearest`;
orthorectification imagery defaults to `Resampling.bilinear`. Terrain lookup uses
`terrain_resampling=Resampling.bilinear` on the file helper and `resampling` on
its terrain owner, with the same enum and normalization. Its stricter contributor
validity rule remains separate from imagery. COG `overview_resampling` keeps its
operation-specific name, uses the same enum and requires an explicit nearest
value with overview factors. Non-COG profiles retain `None` for no overview
request. Python `interpolation` and `terrain_interpolation` argument/property
spellings are absent at these boundaries.

Angular and coordinate-lattice interpolation, including Sentinel-2 viewing-angle
and atmospheric-LUT interpolation, is a different operation. Surface-reflectance
`SurfaceGeometryPlan` DEM preparation is also separate: its
`interpolation="bilinear" | "cubic_bspline"` argument and string property retain
their own contract. Its B-spline without prefilter does not establish Rasterio
`Resampling.cubic_spline` execution. These operations retain their own types and
naming; imagery enum IDs do not describe those algorithms.

One Python adapter owns public-ID-to-native mapping. Native Rust `Interpolation`,
the C `cugeo_raster_interpolation`, C++ wrappers and CUDA retain nearest=1 and
bilinear=2. Native overview nearest also remains 1 through its separate enum.
Pass neither a public ID nor `member.value` directly into these fields. No native
ABI, header, enum or record layout change is required. Regenerated snapshots
must show only the intended Python surface changes; native pins stay identical.
Native host/CUDA sampling owners remain the numerical authority.

## Operation and build admission

The table states method admission within each route's existing dtype, profile,
packing, CRS and resource limits. It does not admit a new route or layout.
All thirteen methods from cubic through rms remain unavailable in every cuGeo
row, including gauss. Their enum values establish no execution capability.

| Operation or route | nearest | bilinear | Required build or restriction |
| --- | --- | --- | --- |
| Ordinary host TIFF read | admitted | admitted | Portable host core; owned affine work when needed |
| Ordinary host JPEG2000 read | unavailable | unavailable | No host decoder |
| Ordinary device TIFF read | admitted | unavailable | `nvtiff`; native-resolution selected-image window only |
| Ordinary device JPEG2000, direct backend | admitted | admitted | `nvjpeg2k`; affine composition only where the existing route admits it |
| Explicit nvImageCodec JPEG2000 read | admitted | unavailable | `nvimagecodec`; existing native-grid route |
| Host affine warp | admitted | admitted | Portable host core |
| CUDA affine warp | admitted | admitted | `cuda`; explicit prepared ownership |
| Host reprojection | admitted | admitted | default shared cugeo-proj dependency |
| CUDA reprojection | admitted | admitted | `cuda`; prepared coordinate workspace |
| RPC imagery and terrain plans | admitted | admitted | `orthorect` and coordinate features required by the selected plan; CUDA preparation also needs `cuda` |
| File orthorectification | admitted | admitted | Existing host or explicitly staged CUDA route; imagery and terrain select independently |
| Compound sample-minimum CUDA | admitted | admitted | `cuda`; existing four-source UInt16/C3 BIP restrictions |
| Owned host COG overview generation | admitted | unavailable | Portable host writer |
| Owned device COG overview generation | unavailable | unavailable | No device COG writer |

The [capability matrix](capabilities.md), [Python guide](python-api.md) and
[write contract](raster-writing.md) own the remaining route restrictions and
qualification evidence. Host decoding followed by CUDA orthorectification stays
explicit staging; this table does not turn it into device decode.

For reference, Rasterio 1.4.4's source admits IDs 0–7 and 14 for
RasterIO, rejects IDs 8–13 there, and admits every table member except gauss for
warp. Its overview enum admits IDs 0–7 and 14. These are operation restrictions,
not an assertion that every driver/profile executes them. See Rasterio's
[read validation](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_io.pyx),
[warp admission](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_warp.pyx)
and [overview enum](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/enums.py).
GDAL 3.8.4 is the pixel oracle; an oracle built with another GDAL version must
identify that version separately. A cuGeo build never gains methods from the
GDAL version installed beside it.

## Pixel semantics and resolution selection

Nearest and bilinear retain the [pixel contract](pixel-contract.md):
pixel-corner coordinates, destination centers, exact-floor nearest selection,
bilinear center offset and physical-edge normalization, singleton-axis nearest
behavior, source-window halos, shared any-band invalidity, mapped-pixel validity
gate, zero-weight exclusion, all-band fill and distinct pixel statuses.
Integer conversion clamps and rounds ties to even; Float32 uses normal
conversion after binary64 bilinear arithmetic. Nonfinite coordinates fail
coverage; NaN nodata matches NaNs. No new image-value nonfinite policy, alpha
weighting, antialiasing footprint or scale-dependent filter is introduced.
Undeclared nonfinite image values receive only the behavior already established
by the pixel contract and qualified cases, not a new GDAL parity promise.

Nearest is a point selection and bilinear uses at most four contributors;
downsampling does not become area averaging. Terrain bilinear still requires
every nonzero-weight contributor in bounds and valid. Positive strides,
axis order and caller-alias obligations remain independent of method admission;
the [memory contract](memory-layout.md) owns native addressing.

GDAL 3.8.4's positive integer-boundary offset differs from cuGeo's exact floor.
Enum compatibility does not resolve that difference or promise unrestricted
GDAL pixel parity. Qualification compares nearest values, masks, statuses and
stable integer rounding exactly. Bilinear GDAL comparisons use each independent
fixture's declared dtype/coordinate tolerance; cases at rounding or coordinate
boundaries record the convention difference explicitly. No universal epsilon
or tolerance increase follows from the enum change.

JPEG2000 `overview_policy`, explicit discard levels and exact selected-grid
decode keep their existing meanings. An admitted bilinear request can have
`resampling_executed=False` when codec resolution selection supplies the output
grid directly. Receipt `resampling` records the requested canonical name;
source-resolution and execution fields identify what actually ran. TIFF retains
explicit image selection; automatic stored-overview selection is unavailable.
An overview selector owns source resolution and window mapping, never a second
method enum or a reinterpretation of a sampling ID.
