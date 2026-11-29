<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python affine interoperability contract

A transform read from a dataset must be usable in a write profile, a warp,
a reprojection or an orthorectification destination without flattening or
reordering its coefficients. This engineering contract defines that Python
value boundary. The bindings re-export upstream affine.Affine and convert native coefficients
through one private adapter.
The [Python API reference](python-api.md) describes delivered operations.

This contract governs the Python type, mathematical operations, conversion to
native coefficients and the required public affine coordinate utilities.
Dataset helpers own their missing-georeference policy. Warp signatures,
resampling algorithms and output-grid suggestions retain their own contracts. The
[pixel contract](pixel-contract.md#coordinates) owns sampling coordinates and
numerical admission; the [API contract](api-contract.md) owns native status,
ownership and lifecycle guarantees. An Affine value contains neither a CRS
nor proof that a dataset has georeferencing.

## Canonical type and release policy

The required dependency interval is `affine>=3.0.1,<3.1`. The qualification
reference is the released [affine 3.0.1 package](https://pypi.org/project/affine/3.0.1/),
including its distributed Python source. This selects the 3.0 series with
`@` support and validated homogeneous matrix rows. It excludes 2.4.0's tuple
representation and different operator behavior, and does not admit a minor
release that can change operator deprecations. Qualification of a dependency
update within the interval must preserve this contract; the reference
qualification establishes 3.0.1, not an untested patch release.

`affine` is a required Python runtime dependency, including its normal declared
dependencies (`attrs>=21.3.0` for 3.0.1). Its Python requirement, `>=3.9`, fits
cugeo-raster's Python 3.11 floor. No optional import, fallback class, wrapper,
subclass or parallel legacy Affine implementation is part of this interface.

The exports must satisfy:

```python
import affine
import cugeo.raster

assert cugeo.raster.Affine is affine.Affine
assert cugeo.raster.io.Affine is affine.Affine
```

Re-exporting must preserve the upstream class's `__module__`, class identity,
pickling behavior and methods. In particular, the metadata class-normalization
loop must not assign `Affine.__module__`. Native Rust/C/C++ six-coefficient
representations and their order remain unchanged. This contract selects no
Rust geo, Eigen, GDAL or Rasterio runtime dependency.

The Python compatibility baseline is
[Rasterio 1.4.4](https://pypi.org/project/rasterio/1.4.4/), tested with affine
3.0.1. Its probed Linux x86_64 CPython 3.14 wheel links GDAL **3.10.3**.
That wheel's GDAL is separate from cugeo-raster's native fixture oracle,
**GDAL 3.8.4**. Rasterio and either GDAL build are reference infrastructure;
neither executes as a cuGeo runtime fallback. The reference's
[transform entry points](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/transform.py)
accept some coefficient sequences. cuGeo deliberately requires Affine objects
at its public transform arguments.

## Construction and mathematical operations

The following rules describe released affine 3.0.1 itself. cuGeo must expose
them without monkey-patching or translating upstream mathematical exceptions.
These operations retain the upstream mathematical behavior.

`Affine(a, b, c, d, e, f)` converts its arguments with `float()` and represents:

```text
| a b c |   | x |   | a*x + b*y + c |
| d e f | @ | y | = | d*x + e*y + f |
| 0 0 1 |   | 1 |   |       1       |
```

The attributes `a` through `f` are binary64 Python floats. The optional
constructor arguments `g`, `h`, `i` must equal `0`, `0`, `1` after float
conversion; a different bottom row raises `ValueError`. Thus
`Affine(*tuple(transform))` is explicit reconstruction from a valid nine-entry
representation. An arbitrary projective matrix must not be truncated into an
affine transform. Wrong constructor arity raises `TypeError`; float conversion
retains its upstream `TypeError` or `ValueError`.

| Operation | Released behavior |
| --- | --- |
| `Affine.identity()` | Identity map. |
| `Affine.translation(xoff, yoff)` | Adds the two offsets. |
| `Affine.scale(s)` or `Affine.scale(sx, sy)` | Uniform or independent axis scaling; negative factors reflect. |
| `Affine.rotation(angle, pivot=None)` | Counterclockwise rotation in degrees, around the origin or the supplied `(x, y)` pivot. |
| `Affine.shear(x_angle=0, y_angle=0)` | Axis shears using tangents of angles in degrees. |
| `Affine.permutation()` | Exchanges X and Y. |
| `A @ B` | Composition: apply `B` first, then `A`. |
| `A @ (x, y)` | Returns the transformed coordinate pair. |
| `A @ (x, y, 1)` | Returns a homogeneous triple; a third value different from one raises `ValueError`. Other vector lengths raise `TypeError`. |
| `A * B`, `A * (x, y)` | Composition or pair application with `PendingDeprecationWarning` in 3.0.1; use `@` in examples. |
| `~A` | Returns the inverse or raises `affine.TransformNotInvertibleError` when the computed determinant is zero. |
| `A.itransform(points)` | Replaces pairs in the caller's mutable sequence in place and returns `None`; the Affine stays immutable. |

Coordinate pairs on the left of `@` or `*` raise `TypeError`. Scalar
multiplication, addition, subtraction and ordering comparisons are unsupported
and raise `TypeError`. Augmented composition rebinds the variable; it does
not mutate an Affine's coefficients. No cuGeo array, stream or device dispatch
is implied by upstream arithmetic on Python coordinate objects.

Noncommuting composition makes the order observable:

```python
from affine import Affine

shift = Affine.translation(10, 20)
scale = Affine.scale(2, -3)
assert (shift @ scale) @ (4, 5) == (18, 5)
assert (scale @ shift) @ (4, 5) == (28, -75)
```

### Equality, hashing and iteration

Affine 3.0.1 is an immutable attrs value, not a tuple subclass. Equality between
instances of the canonical class compares coefficients exactly; a tuple of
its entries does not compare equal to the object. Equal objects have equal
hashes and can serve as dictionary keys. There is no stable cross-process or
cross-version numeric hash guarantee. Nonfinite coefficients retain ordinary
Python/upstream floating-point behavior; NaN is not a useful equality or hash
key policy for raster geometry.

`len(A)` is nine. Iteration, indexing and slicing expose
`(a, b, c, d, e, f, 0.0, 0.0, 1.0)`. Iteration never yields a native transform.
`A[:6]` is in Python constructor order, also not native order.

`A.almost_equals(B, precision)` compares absolute coefficient differences with
a strict `< precision`. Omitted, `None` or zero precision uses the upstream
global `EPSILON`, initially `1e-5` in 3.0.1. cuGeo must not change that global
setting or use it to decide raster admission. Approximate equality neither
changes exact equality/hash semantics nor proves grid validity.

Qualification compares copied finite coefficients and explicit native
serialization exactly. Small analytic computed-point and inverse examples use
`math.isclose` with `rel_tol=1e-12, abs_tol=1e-12` in the example's coordinate
units. This tolerance does not define a universal inverse error bound for
ill-conditioned maps. Pixel comparisons retain the pixel contract's own
rules; upstream `almost_equals` is not a substitute for those checks.

### Mathematical exceptions and raster admission

Upstream construction permits NaN, infinity and singular linear parts.
Its inverse uses the unscaled computed determinant `a*e-b*d`. Near-singular
maps can therefore invert upstream while failing native raster admission;
a tiny invertible matrix can underflow to a zero determinant upstream.
An inverse can contain nonfinite coefficients without an exception.
cuGeo must not strengthen the upstream object's constructor or `~` operator.
Operation-specific raster checks still apply when that object is submitted
to a raster operation.

## Coefficient conversion and coordinate meaning

Python constructor order is `(a, b, c, d, e, f)`. Native/GDAL order is
`(c, a, b, f, d, e)`. One private Python adapter authority must own admission
of transform-valued arguments and conversion in both directions:

- Python to native: require `isinstance(value, affine.Affine)`, then use
  `value.to_gdal()` to produce the six native coefficients.
- Native to Python: use `Affine.from_gdal(*native_coefficients)` on the
  existing six-field native representation, preserving its presence state.
- Public metadata, profile and plan transform attributes hold Affine values;
  numeric tuples/ctypes fields used for marshalling stay private. Internal
  callers of a public plan constructor must supply Affine values too.

The adapter must be importable by producers, facades and reusable plans
without a circular import through `io` or `_core`. It must not introduce a
second matrix implementation or duplicate native numerical validation in each
consumer. `_native_transform`, `_six_coefficients`, write-profile parsing and
inline tuple parsers must not remain competing authorities for affine input.
Non-affine uses of a generic numeric helper keep their own contracts.

An ordinary transform argument rejects raw six/nine-entry tuples, lists,
NumPy matrices, generators and lookalike records with `TypeError`, regardless
of their values or order. Do not probe their coefficients to guess an order,
convert by duck typing, or slice an arbitrary matrix. This rule also covers
advanced public Python plan transform arguments. A collection of transforms,
such as `SampleMinimumSpec.transforms`, contains Affine objects; the collection
itself is not a coefficient sequence.

Callers convert explicitly before invoking cuGeo. These reference-only
examples establish the order without using a cuGeo converter:

```python
from affine import Affine

transform = Affine(2, 3, 5, -1, 4, 7)
assert transform.to_gdal() == (5, 2, 3, 7, -1, 4)
assert Affine.from_gdal(5, 2, 3, 7, -1, 4) == transform
assert transform @ (11, 13) == (66, 48)
assert transform @ (0, 0) == (5, 7)
assert transform @ (0.5, 0.5) == (7.5, 8.5)
```

Dataset/grid transforms map pixel-corner `(column, row)` to world `(x, y)` in
the separately declared CRS units. A pixel center is `(column+0.5, row+0.5)`;
conversion inserts no half-pixel shift. Native area/point storage handling
remains with the metadata/writer owners.

`destination_to_source` in a pixel-affine warp instead maps destination
pixel-corner coordinates to source pixel-corner coordinates. It must not be
inverted merely because it is an Affine. For same-CRS grids with source
pixel-to-world map `S` and destination map `D`, the mathematical sampling map
is `(~S) @ D`. For different CRSs, the chain is destination pixel -> destination
world -> cugeo-proj coordinate operation -> source world -> source pixel.
Replacing the value type changes none of these directions.

Native absence remains distinguishable from an identity transform. Preserve
native presence flags and metadata availability independently of any ordinary
identity presentation. An identity value alone cannot prove availability or
supply a missing CRS. This contract changes no missing-georeference policy.

## Public affine coordinate utilities

The public `cugeo.raster.transform` module provides affine construction, bounds,
and host coordinate conversion. This section defines its affine forms;
RPC forms follow the [RPC contract](rpc-contract.md). GCP transforms remain
unsupported.

| Export | Signature and result |
| --- | --- |
| `Affine` | The identical upstream class exported by `cugeo.raster.Affine`. |
| `from_origin` | `(west, north, xsize, ysize)` returns `Affine(xsize, 0, west, 0, -ysize, north)`. |
| `from_bounds` | `(west, south, east, north, width, height)` returns `Affine((east-west)/width, 0, west, 0, (south-north)/height, north)`. |
| `array_bounds` | `(height, width, transform)` returns a four-float `(west, south, east, north)` tuple. |
| `xy` | `(transform, rows, cols, zs=None, offset="center", **rpc_options)` returns `(x, y)` scalars or float64 NumPy vectors; affine calls require `zs=None` and no RPC options. |
| `rowcol` | `(transform, xs, ys, zs=None, op=None, **rpc_options)` returns `(rows, cols)` scalars or NumPy vectors; affine calls require `zs=None` and no RPC options. |
| `AffineTransformer` | `(affine_transform)` captures an Affine and exposes `xy(rows, cols, *, offset="center")` and `rowcol(xs, ys, *, op=None)`. |

Transform arguments require the canonical Affine through the existing private
adapter. Raw coefficient sequences raise TypeError. Affine utilities operate
within one coordinate system; they have no CRS argument and do not call
cugeo-proj. Dataset helpers use the same primitives with the reader's stored
affine and its separate presence check. An explicit identity supplied to a
module helper needs no dataset or metadata presence flag.

### Construction and bounds

The two constructors accept finite real scalars, including signed pixel
sizes and bounds. `from_bounds` accepts finite real nonzero width and height;
zero raises ZeroDivisionError. These mathematical constructors do not impose
a dataset's positive-integer dimension admission. Nonnumeric, complex,
string and array arguments raise TypeError; nonfinite arguments raise
ValueError. Computed nonfinite coefficients raise ValueError. A finite
singular result is a valid Affine value; numerical grid admission occurs
when a coordinate operation consumes it. Construct values with the upstream
class rather than native resources or an alternative matrix type.

`array_bounds` accepts finite nonnegative real height and width. Negative or
nonfinite dimensions raise ValueError; wrong argument types raise TypeError.
The native `raster_grid::array_bounds` supplies bounds for Python `array_bounds`,
`DatasetReader.bounds` and the suggested-output bounds proxy.
The reader wraps its tuple in the existing BoundingBox; the suggestion proxy
retains its separate grid construction and validation. For zero rotation/shear
(`b == d == 0`), return `(c, f + e*height, c + a*width, f)` without sorting
reflected axes. Otherwise evaluate all four pixel corners `(0,0)`,
`(0,height)`, `(width,height)` and `(width,0)` and return their X/Y extrema.
Bounds describe the outer pixel edges and insert no half-pixel shift.
Finite singular transforms remain admissible for this metadata calculation;
nonfinite coefficients or computed bounds raise native `Error::Buffer`,
code 3, retaining the existing bounds proxy's overflow classification.
Apply that check on both the axis-aligned and rotated/sheared paths.
The shared bounds owner retains the proxy's product-first corner arithmetic;
it requires neither an inverse nor the grid determinant test.

### Coordinate conversion and rounding

The [dataset coordinate rules](dataset-metadata-contract.md#affine-coordinates)
define X/Y and row/column order, five offsets, finite real scalar/1-D host
inputs, broadcasting, empty vectors and argument errors. Module and class
`xy` follow those rules exactly. Module and class `rowcol` admit the same
scalar/vector shapes in the inverse direction; dataset `index` remains the
scalar wrapper. All conversions use native binary64 affine arithmetic.
Forward/inverse numerical admission follows the dataset coordinate rules,
including the additional representable-inverse requirement only for inverse
operations. Empty coordinate input still validates the transform, offset
and callable admission; it does not invoke `op`.

With `op=None`, module/class `rowcol` floors the computed inverse coordinates
without an epsilon. Scalar inputs return two NumPy int64 scalars; vector
inputs return two int64 arrays. A floored result outside signed 64-bit range
raises OverflowError before integer conversion. This is an explicit boundary:
Rasterio 1.4.4 defaults to int32 and can overflow outside that range. cuGeo
retains exact indexes within its admitted integer range rather than wrapping.
Dataset `index` converts each scalar result to Python int and uses the same
native inverse and floor mechanics without inheriting an array integer limit.

For an explicit callable `op`, apply it separately to each continuous row and
column scalar. Convert each result sequence with `numpy.asarray`, retaining
the callable's result dtype; return the first elements for scalar inputs.
For empty input return two empty float64 arrays. Propagate callable and NumPy
conversion exceptions. This admits `math.floor`, `math.ceil`, `round`,
`numpy.floor`, `numpy.ceil` and a callable returning the fractional coordinate.
Module/class `rowcol` does not apply Python `int()` to callable results;
dataset `index` does. Callable rounding never changes sampling's floor rule.

Coordinates outside an image are ordinary conversion results. Module and
class operations have no image bounds. Fractional, negative and outside
positions neither clamp nor trigger a source-coverage error. No implicit
coordinate transfer from CUDA arrays is admitted. Affine calls admit omitted
or None Z and reject height values, `precision` and RPC options with TypeError.
Dataset helpers accept explicit affine/RPC selection; the affine transformer
class retains its signatures above. RPC model and height semantics belong to
the RPC contract.

### Native ownership and transformer lifetime

One native owner supplies forward evaluation, checked inversion and the
exact-floor/coverage primitives. Reuse the extent-free `raster_grid::apply_transform` and
`raster_grid::inverse_transform`, which delegates checked inversion to
`warp::invert_affine_transform`. Share forward evaluation with
`GeoGrid::coordinate` instead of adding another implementation. Bounds keep
the product-first arithmetic factored from `raster_grid::bounds_proxy`;
construct no synthetic grid merely to evaluate coordinates. Dataset `xy`/`index`,
module helpers and AffineTransformer compose those primitives. Python owns
host shape normalization and callable invocation. It must not use `~Affine`
or NumPy matrix inversion as a parallel execution path. Existing upstream
Affine arithmetic retains its independent mathematical contract.

AffineTransformer captures immutable coefficients and validates forward grid
admission at construction. It checks inverse representability when an inverse
operation needs it. Repeated calls do not change the captured transform;
results own their storage and remain valid independently of later calls.
Context-manager entry returns the same object and exit releases any
call-local scratch without invalidating the immutable transformer. Calls
after context exit remain valid. The affine transformer owns no file, CUDA
context or asynchronous work and requires no public `close` operation.
Module convenience calls and reusable class calls have identical values,
shapes and error rules.

### Compatibility limits

The affine subset uses Rasterio's finite coordinate conventions with these
explicit differences. They are selected cuGeo admissions, not claims that
Rasterio rejects the same input.

| Input or behavior | Rasterio 1.4.4 | Required cuGeo behavior and reason |
| --- | --- | --- |
| Invalid offset or incompatible vector lengths | TransformError | ValueError from Python normalization; the selected ordinary error hierarchy has no TransformError. |
| Higher-dimensional coordinates | Some arrays flatten | TypeError; only scalars and 1-D host vectors have a selected shape contract. |
| Strings, complex or nonnumeric coordinates | Conversion may accept them or raise conversion-specific errors | TypeError; inputs must be real coordinates rather than coercible text or complex values. |
| Nonfinite coordinates or constructor arguments | Some calls propagate nonfinite values | ValueError; these helpers admit finite coordinates and parameters. |
| Negative array dimensions | Bounds arithmetic can return values | ValueError; array extents are nonnegative. |
| Nonfinite affine coefficients or bounds | Metadata bounds can return nonfinite values | Bounds use native Error::Buffer, code 3, preserving the existing bounds owner; coordinate evaluation uses INVALID_ARGUMENT, code 1. |
| Singular or cancellation-indistinguishable coordinate map | AffineTransformer construction and forward xy can succeed | Native INVALID_ARGUMENT, code 1, at transformer construction or coordinate-helper admission; these entry points share native grid admission. Upstream Affine construction/arithmetic and metadata bounds retain their separate rules. |
| Singular inverse | Upstream TransformNotInvertibleError | Native INVALID_ARGUMENT, code 1, from the existing inverse owner; no second Python inverse/error path. |
| Nonrepresentable inverse or computed coordinate | Can overflow or return nonfinite values | Native INVALID_ARGUMENT, code 1, before floor or a callable; integer conversion never consumes a nonfinite native coordinate. |
| Default rowcol integer width | int32 | int64 with OverflowError outside its range; no wrapping. Dataset index returns Python int. |
| Explicit NumPy ufunc op | Runs in place in float64 arrays | Applied per scalar like other callables, with NumPy result dtype inference; no special ufunc output-buffer protocol. |
| Raw transform sequences or non-Affine transformer construction | Entry-point-specific coercion or ValueError | TypeError through the canonical Affine adapter. |
| Height values, precision or RPC-option keywords on affine calls | Some are accepted or ignored on affine calls | TypeError. Omitted/None Z is admitted by shared module/dataset signatures; dataset transform selection is explicit. |

Dataset `xy()` and `index()` use the same coordinate-input and numerical limits.
Their signatures and missing-affine refusal remain in the dataset contract.
Dataset [`sample()`](dataset-metadata-contract.md#point-samples) takes a GPU
coordinate array and fills nonfinite or outside points under its separate contract.
An omitted keyword is outside the Python signature; it is not a native
unsupported-model result. A present dataset without affine metadata has a
valid admitted call that cannot execute, and raises UnsupportedError, code 2.

### Qualification boundary

Independent analytic expectations and pinned Rasterio 1.4.4 calls qualify
constructors, reflected/rotated/sheared bounds, all offsets, scalar/vector
broadcasting, empties, integer boundaries and explicit callables. Record
Rasterio's linked GDAL separately. Computed finite coordinates use stated
small tolerances; copied coefficients, integer indexes, shapes and types
are exact. Exercise int32 boundaries, repeated calls and context exit against the
reference. For int64 overflow, singular/nonfinite maps, invalid shapes/errors
and forward-only maps with unrepresentable inverses, record reference
behavior separately and assert cuGeo's selected result from the compatibility
table; these cases are expected divergences, not parity comparisons. Deliberate row/column, coefficient-order, half-pixel and biased
floor substitutions must fail. Reference probes alone establish no cuGeo
runtime parity. GDAL and Rasterio remain independent references.

## Public Python boundary inventory

Every transform-valued public input/output below uses the canonical class.
Existing optional metadata/profile positions retain their missing-value policy;
required operation arguments do not acquire an implicit identity or `None`
default. An existing identity default, such as composite output geometry, is
represented by `Affine.identity()`.

| Boundary | Required value and meaning | Delivered source authority |
| --- | --- | --- |
| `cugeo.raster.Affine`, `cugeo.raster.io.Affine` | The same upstream class. | [Exports](../cugeo/raster/__init__.py), [I/O exports](../cugeo/raster/io/__init__.py), [types](../cugeo/raster/io/_types.py). |
| `DatasetReader.transform`, `DatasetInfo.georeference.transform`, `Georeference.transform` | Present dataset pixel-to-world map; availability remains separate. Includes native TIFF, GeoJP2 and SAFE band readers. | [Reader](../cugeo/raster/io/_reader.py), [metadata conversion](../cugeo/raster/io/_metadata.py), [GeoJP2 metadata](../cugeo/raster/io/jpeg2000.py). |
| `Sentinel2Radiometry.transform` | Present band pixel-to-world map, reusable directly by reader metadata and consumers. | [Sentinel-2 metadata](../cugeo/raster/io/sentinel2.py). |
| `RasterWriteProfile.transform`; `DatasetWriter`, `open(..., mode="w", profile=...)` | Profile normalization requires Affine when present; immutable normalized profiles and writer marshalling preserve it. | [Profile](../cugeo/raster/io/_types.py), [writer](../cugeo/raster/io/_writer.py). |
| `warp_affine(..., destination_to_source)` | Destination pixel to source pixel. | [Facade](../cugeo/raster/_facade.py). |
| `warp.reproject(..., src_transform, dst_transform)` | Each grid's pixel-to-world map. | [Warp module](../cugeo/raster/warp.py). |
| `orthorectify(..., destination_transform)` | Destination pixel-to-world map; DEM metadata supplies a separate terrain map. | [Facade](../cugeo/raster/_facade.py). |
| `RpcGridProposal.transform` from `plan_rpc_grid` | Proposed destination pixel-to-world map; proposal shape/CRS/height rules are unchanged. | [RPC grid](../cugeo/raster/_rpc_grid.py). |
| `lowlevel.AffineWarp(..., destination_to_source)` and its public attribute | Destination pixel to source pixel; host and CUDA preparation share the plan. | [Warp plan](../cugeo/raster/_operations/warp.py). |
| `lowlevel.Reproject(..., source_transform, destination_transform)` | Source/destination pixel-to-world grids; prepared CUDA objects inherit these validated grids. | [Reprojection plan](../cugeo/raster/_operations/reproject.py). |
| `lowlevel.Terrain(..., transform)`, `Terrain.raster(grid={"transform": ...})` and `.transform` | Terrain pixel-to-world map. | [Terrain plan](../cugeo/raster/_operations/ortho_host.py). |
| `OrthorectificationPlan` / `lowlevel.Orthorectify(..., destination_transform)` and `.destination_transform` | Same plan class and destination pixel-to-world map; geometry/file/CUDA derivatives consume that plan rather than parse transforms again. | [Exports and facade](../cugeo/raster/_facade.py), [ortho plan](../cugeo/raster/_operations/ortho_host.py). |
| `TemporalComposite` / `lowlevel.Composite(..., transform=...)`, `output["transform"]`, `.transform` | Same class; output pixel-to-world map. | [Composite](../cugeo/raster/_operations/composite.py). |
| `cuda.SampleMinimumSpec(..., transforms)` and `.transforms` | Four Affine destination-to-source pixel maps. Preserve the existing four-source restriction. | [Sample minimum](../cugeo/raster/_sample_minimum_cuda.py). |
| `io.jpeg2000.Jpeg2000Source.prepare_affine_device(..., destination_to_source)` | Destination pixel to full-resolution source-local pixel map; reduced-resolution normalization remains native. | [JPEG 2000 preparation](../cugeo/raster/io/_jpeg2000_prepared.py). |
| `io.jpeg2000.Jpeg2000Source.affine_partition_plan(..., destination_to_source)` and `read_partitioned_affine_device_into(..., destination_to_source)` | Affine input maps destination pixels to full-resolution source-local pixels. The planner returns `(window, Affine)` lane pairs; the reader consumes those Affine values through `prepare_affine_device`. | [JPEG 2000 partitioning](../cugeo/raster/io/_jpeg2000_partition.py). |
| `surface_reflectance.SurfaceGeometryPlan(..., transform)` and `SurfaceFieldSampler(..., transform)` | Destination/common-grid pixel-to-world maps; their existing grid/CRS restrictions remain. | [Surface geometry](../extensions/sentinel2/python/_surface_geometry.py). |

The partitioned JPEG 2000 methods remain public and retain their positive
axis-aligned, full-source capability restriction: the input map has zero
translation and no rotation or shear, with positive axis scales. Other maps
raise the existing `UnsupportedError`. Each lane window is
`(x, y, width, height)` in destination pixels. For input map `T`, its returned
lane map is `T @ Affine.translation(x, y)`: lane-local pixel corners map to
the full-resolution source-local grid. Source ROI and reduced-resolution
normalization remain with their native owners. Both scalar and partitioned
[internal CUDA reader callers](../cugeo/raster/io/_reader_cuda.py) supply
Affine values to these public methods through the shared adapter contract.

Private native descriptors (`_Grid.transform`, `_WarpOptions`, metadata
`transform[6]`, and related ctypes fields) remain numeric in native order.
Raw numeric metadata from `lowlevel.RasterSource` diagnostic JSON and native
plan explanations remains diagnostic data, not a transform-valued Python
argument. Its existing serialization schema is unchanged. Rust `[f64; 6]`,
C `double[6]` and C++ arrays are native interfaces, not Python argument
exceptions. Adopting upstream Affine does not redesign those interfaces.

The separate warp/reprojection interface design consumes this type and adapter
contract for its chosen names, grid utilities and result transforms. It owns
signatures, sampling and output semantics; it must not create a competing
transform parser.

## Validation and error ownership

Type admission occurs during profile normalization or public operation/plan
argument validation, before that transform is marshalled into an FFI request.
With otherwise admissible arguments, every non-Affine transform raises
`TypeError`; an unsupported sequence representation must not be reclassified
as a malformed native six-field transform. This does not impose a new ordering
among unrelated capability, shape, CRS or file checks.

Numerical admission belongs to the raster operation, not the mathematical
value class. Preserve each existing rejection layer and code:

| Condition | Required rejection and timing |
| --- | --- |
| Nonfinite coefficients in a raster plan or georeferenced writer | Reject during the owning plan's preflight. Native `Error::InvalidArgument` maps to `CugeoRasterError` with `.code == 1`; retain binding `ValueError` where a boundary already owns the numerical check, such as `SampleMinimumSpec`'s finite check. |
| Singular or near-singular transform where the operation requires nonsingularity | Retain the owning native validation and code 1 at plan creation, using the cancellation bound only for the owners identified below. Do not substitute upstream `is_degenerate` or `almost_equals`. |
| Nonrepresentable inverse when an operation needs inversion | Reject in the owning inverse preflight with native code 1, before execution. |
| Unsupported format, CRS or missing compiled capability | Preserve that owner's unsupported classification/code; a well-formed Affine supplies no capability. |
| Resource exhaustion or execution failure | Preserve existing native classifications, receipts and partial-output rules. |

The [pixel contract's scaled cancellation bound](pixel-contract.md#coordinates)
governs [native affine sampling](../src/warp.rs),
[reprojection grids](../src/cugeo_proj/transform.rs),
[terrain grids](../src/terrain.rs) and
[writer validation](../src/tiff/writer_validate.rs). For those owners, it
rejects unresolved singular or near-singular linear parts without imposing an
isotropic minimum scale: reflections and `diag(1,1e-15)` remain admissible.
Metadata exposure alone requires neither this test nor an inverse.

Coefficient admission is finite-only for composite output metadata, the
specialized native sample-minimum specification and the orthorectification
destination grid, whose owner is
[`OrthorectifyGrid::new`](../src/ortho/ortho_model.rs). Their other dimension,
CRS and capability checks remain required. A finite singular destination map
such as `diag(0,1)` is admitted by that orthorectification grid constructor.
The type substitution must not add determinant or inverse checks to these
owners; the cancellation bound is not a blanket requirement for every Affine
consumer. The surface-geometry destination retains its
[north-up square-pixel WGS84 UTM restriction](../extensions/sentinel2/surface_reflectance/geometry.rs).

A forward-only pixel warp does not require a representable inverse, even
though its native admission requires a resolved nonsingular linear part.
Reprojection inverts its source grid; terrain lookup inverts the terrain map.
Those consumers additionally require finite representable inverse coefficients.
Reprojection's destination grid retains its nonsingularity check, but its
forward use must not inherit source-inverse restrictions.
A forward `diag(1e-310,1e-310)` illustrates the distinction: the scaled native
admission can accept it although its inverse is not representable and upstream
`~` raises after determinant underflow.

Keep validation before output mutation wherever the existing operation
requires that guarantee. This includes the writer's existing preflight and
native plan validation. The value-type change introduces no general rollback,
whole-workflow atomicity, new synchronization or stronger post-submission
output-preservation guarantee.

## Compatibility boundaries

Public transform arguments require upstream Affine values. Convert an explicit
native-order sequence with `Affine.from_gdal(*values)` before calling cuGeo;
use `to_gdal()` for explicit serialization. Sentinel-2 radiometry and dataset
metadata expose the same type. Native six-coefficient layouts remain unchanged.

Against affine 2.4.0, the selected release adds `@`, uses an attrs class rather
than a tuple subclass, rejects invalid homogeneous rows, and rejects right-hand
coordinate multiplication. It warns on `*`; 2.4.0 does not warn on left `*`
and permits deprecated right `*`. Exact tuple equality and zero-precision
`almost_equals` behavior also differ. These release distinctions must not be
hidden behind a compatibility shim.

Against Rasterio 1.4.4, the deliberate narrower boundary is Affine-only public
transform arguments. Iterability does not admit `tuple(A)` as a transform
argument. No Rasterio pixel, GPU, format or complete API compatibility follows
from selecting its upstream mathematical type.
