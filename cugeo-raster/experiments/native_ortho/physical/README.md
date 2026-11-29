# Local L1B physical model

Call `PhysicalModel.open`, `plan` and `compute(band, detector)` to produce a
fresh Float64 longitude/latitude/WGS84 ellipsoidal-height lattice from raw
L1B metadata, GIPP calibration, HGT terrain and a geoid TIFF. The local
[warp interface](../WARP.md) consumes an explicit registered conversion of
longitude and latitude; height remains physical output.

The [native model](../physical_native/mod.rs) owns product inventory, typed XML
ingestion, GIPP selection and version checks, time and Earth frames, trajectory,
refining, sensor geometry, lattice planning, terrain preparation and CUDA ray
intersection. Its XML adapter consumes the existing Rust metadata parser's
binary arrays directly. The Python package binds configuration, caller-owned
arrays and result descriptors. It performs no physical numerical preprocessing,
launches no CuPy kernels and supplies no Python fallback.

Open and plan use the CPU only. Compute uses the active explicit nondefault
CuPy stream and binds the model to that context and stream. It queues the
native terrain builder and unchanged Duvenhage traversal into caller-owned
`values` of shape `(3, rows, columns)` and a u64 unresolved counter. Longitude
and latitude use degrees; height uses metres. Unresolved nodes are NaN.
The model retains output allocations until completion. `close()` drains its
submitted work before freeing scratch, and returned arrays remain owned by
the caller after close. Explicit close errors leave the native handle live.

HGT inputs contain signed big-endian nodes on one-degree cells, including
both boundaries. Missing cells, voids, malformed extents, mixed node spacing
and missing geoid coverage fail explicitly. Geoid TIFF reading uses cuGeo's
native host reader. Terrain lifting, max trees and ray intersection run in
native CUDA. Host terrain values, raw directions, pixels and row geometry are
uploaded explicitly; node exports and diagnostic scalar reads copy to the host.

Build the isolated native library and terrain adapter with
`../build_cuda.py --physical-library --erfa-prefix "$ERFA_PREFIX"` under the
shared GPU admission runner. The prefix must contain a native ERFA 2.0.1 static
build and the checked receipt produced by
[`build_erfa.py`](../physical_native/math/build_erfa.py). Source the resulting
`run.env` to set `CUGEO_PHYSICAL_MODEL_LIBRARY` and
`CUGEO_PHYSICAL_TERRAIN_LIBRARY`. The ordinary installed ABI, dependency locks
and generic warp algorithms are separate from this experimental build.

[`physical_native_tests.py`](../physical_native_tests.py) runs compact native
API controls and authentic-node exports with Python physics imports and CuPy
JIT forbidden. `--all-bands` selects the full on-demand workload.
[`physical_native_control.py`](../physical_native_control.py) generates fresh
independent controls from an explicitly supplied immutable external Python
archive. [`physical_native_compare.py`](../physical_native_compare.py) compares
all exported nodes and registrations at 1 mm ECEF. The native build also emits
`physical-standalone`, which computes authentic nodes without a Python
interpreter and checks that open/plan precede CUDA initialization.

[LICENSE](LICENSE) and [NOTICE](NOTICE) retain the adapted Sen2VM, SXGeo,
Rugged, Orekit and Hipparchus notices. Native ERFA has its own retained
license. Image codecs, resampling and radiometry are outside this model.

The metadata oracle runner `../physical_host_tests.py` requires an explicit
`--control-root` for its external test adapters. It does not add a runtime
metadata adapter to this package. `../trace_event_tests.cu` checks both native
trace-packing paths against sequential input-derived event indices, including
empty inputs and the 256/257-entry boundary. Compile it with the terrain
adapter's CUDA flags and CCCL include directory, then pass a fresh JSON result
path to the executable. `--negative` deliberately corrupts an expected index.

Explicit close reports a drain failure while keeping its handle live. Native
destruction fails stop if CUDA completion cannot be established; recovery from
a fatal CUDA failure is outside this experimental contract.
