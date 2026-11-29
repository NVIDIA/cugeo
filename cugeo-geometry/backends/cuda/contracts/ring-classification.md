# Binary64 closed-ring location

Include `cugeo/geometry/cuda/device/ring_classification.cuh` and require the installed
component `ring_classification` to classify a probe against one raw XY ring
from CUDA device code.

`cugeo::geometry::cuda::device::classify_ring_binary64(uint64_t count, VertexAccessor
vertex, double px, double py)` returns `PointLocation`, carried by `uint8_t`:
`outside = 0`, `boundary = 1`, `interior = 2`. It tests boundary first, then
uses eastward-ray crossing parity, independently of ring orientation.

For `count >= 4`, the caller supplies a closed ring of finite XY doubles;
`count` includes the repeated closing vertex. `vertex(i)` is device-callable
for every ring-local `uint64_t` index in `[0, count)` and returns an object
with double members `x` and `y`. Reads must be repeatable, with coordinates
and any indirect lookup storage alive and ordered before the caller's kernel.
The accessor may borrow direct or indirect coordinates. No SDK geometry,
allocator or view object is required. Coordinates and probes use the same
planar CRS and units; no CRS check or transformation occurs.

Counts below four and NaN probes return `outside` without accessing vertices.
There is no NULL representation. Repeated vertices are accepted; an edge
whose translated endpoints coincide does not establish boundary. Infinite
probes, including those computed by overflowing finite-coordinate midpoint
arithmetic in a caller, follow the same binary64 comparisons.

Boundary uses translated cross products, then a segment dot-product and
squared-length interval. Crossings use a translated determinant divided by
the Y difference. Every subtraction, product, sum and division rounds
separately to nearest binary64 through `__dsub_rn`, `__dmul_rn`, `__dadd_rn`
and `__ddiv_rn`. Overflow and underflow retain their IEEE comparison behavior.
This is GDAL LinearRing's binary64 arithmetic policy, not an adaptive exact
orientation predicate; it provides no stronger numerical guarantee.

Each invocation returns one location. It borrows the accessor, allocates
nothing, launches nothing and synchronizes nothing. It performs at most two
sequential edge scans: O(count) work and O(1) local storage, excluding accessor
cost. No C ABI entry point, status or runtime capability bit is involved.
