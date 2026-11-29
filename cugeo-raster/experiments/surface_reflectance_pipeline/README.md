<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run L1B through ortho and surface reflectance

This on-demand experiment composes the source-only physical model and warp
with `cugeo.raster.extensions.sentinel2.surface_reflectance`. It calibrates one original L1B band
on its source grid, orthorectifies the Float32 TOA values, then applies a
supplied atmospheric LUT, terrain/adjacency correction and UInt16 encoding. Nearest and
bilinear results remain on the GPU until explicit export. Output selection can
omit either resampling mode, integer encoding and auxiliary diagnostics.

The physical and warp APIs are experimental. This runner does not install a
SAFE-to-L2A product processor. Its caller-selected atmosphere and unclassified corrections do not reproduce operational
ESA atmospheric processing.

Receipts retain native resource, transfer, LUT-work and warp evidence. Independent
comparisons run in dedicated qualification tools. Processing and benchmarks do
not install Python profiling or tracing callbacks.

The callable processors consume caller-decoded device arrays. Standalone file
drivers own image reads. The [shared-resource guide](SWATH.md) describes input
lifetimes, typed native host/device reuse and caller-owned LUT retention.

The on-demand CPU resource controls run with `python -m pytest` in this
directory. The admission control compiles `resource_accounting_test.cpp` with
a C++17 compiler. Set `CUGEO_TEST_PRIVATE_SURFACE_LIBRARY=1` and
`CUGEO_RASTER_LIBRARY` to the source-only session DSO to include the native
orthometric handle controls. These controls perform no CUDA initialization.
Set `CUGEO_TEST_PHYSICAL_CPU_LIBRARY` to the matching CPU physical DSO to include
the private nine-field info and explicit eviction binding controls.
`control_adapter_cpu.cpp` supplies the caller-selected terrain DSO boundary for
CPU ownership, cumulative reuse-counter and refusal-class controls. It uses
native `shared_ptr` leases and admission helpers with host payloads; it performs
no terrain numerics or CUDA work.

## Prepare the inputs

Use an extracted geotiff-corpus checkout containing the Colorado or New York
processing group, its matching L1C/L2A products, and `terrain/`. Supply the
spacecraft's original GIPP directory and an external Sen2Cor LUT. No LUT data
is bundled or downloaded. The physical model checks the GIPP names, versions
and applicability against the datastrip.

Run from `cugeo-raster/`. `REFERENCE_PROJECT` identifies a uv environment with
NumPy and GDAL 3.8.4. `prepare.py` reads product metadata, selects the destination window and records
identities of the declared HGT cells and matching L1C angle metadata. It
generates neither geometry arrays nor physical geolocation nodes.

```bash
uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/prepare.py \
  --corpus "$CORPUS" --group colorado --gipp "$S2B_GIPP" \
  --band B04 --lut "$S2B_10M_LUT" --visibility-km 40 \
  --size 256 --pixel-size 20 --output "$INPUT"
```

Use a fresh output directory. `--granule` selects one of the group's product
IDs; omission selects its first granule. All twelve surface bands are accepted;
B10 is excluded. For a non-10-metre band, the same atmospheric filename must
exist under the LUT library's `20_60` directory. The default destination is a 256 by 256 window, with
20-metre pixels, centered on that granule's metadata ground center and aligned
to the matching L2A tile. `input.json` records source identities, calibration,
comparison mean angles, atmosphere, destination and native geometry policy.

The calibration uses the L1B datastrip gain/offset and matching L1C solar
irradiance and Earth–Sun factor. Special codes are an explicit policy: zero
for nodata and 65535 for saturation. Quality components one through eight
invalidate source samples; component nine's cloud flag is retained. The
experiment performs no cloud classification or cloud removal.

## Build and run

Follow the [native ortho build recipe](../native_ortho/README.md#reproduce-the-native-builds)
from this checkout. Build the session library and native physical model,
then source both `run.env` files. The session build includes this branch's
surface-reflectance exports. Supply the matching CUDA cugeo-proj library and
nvJPEG2000 SDK at build and runtime.

Use an isolated `RUNTIME_PROJECT` containing NumPy and CuPy, with no GDAL or
Rasterio. `CUGEO_GPU_RUN` is the repository's
`cugeo-geometry/tools/gpu_run`. Calls use one explicit nondefault caller stream;
the decoder may use its own managed streams, as its read receipt records.

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --timeout 600 -- \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/run.py \
  --input "$INPUT/input.json" \
  --session-library "$CUGEO_LOCAL_SESSION_LIBRARY" \
  --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY" \
  --helper-library "$CUGEO_FULL_CAST_LIBRARY" \
  --grid-step 64 --correction sequential --output "$OUTPUT"
```

The runtime computes fresh longitude/latitude/ellipsoidal-height nodes from
raw L1B metadata, GIPP, HGT and geoid inputs. It decodes the original JP2 into
caller-owned UInt16 device storage and decodes nine quality components into
UInt8 device storage. Native calibration applies the quality
field and illumination before resampling, so invalid source contributors
remain NaN. Native warp produces ortho TOA; native LUT sampling, coefficient
normalization, terrain illumination, correction and encoding produce surface reflectance and DN.
Invalid output pixels encode as zero.

`--correction` selects `terrain`, `adjacency`, `sequential` (default),
`weak-brdf` or the `flat` control. The BRDF option is an unclassified
diagnostic. The default solar geometry is spatial, with per-band L1C mean
viewing angles. `prepare.py --viewing nodal` explicitly selects the physical
L1B detector from parsed metadata and records `geometry.viewing="nodal"` and
`geometry.detector`. Processing verifies that declaration against the opened
L1B granule; standalone geometry requires an explicit detector 1..12. Native
sampling uses only that detector's per-band grids, each with its own component
registration and NaN coverage. Viewing azimuth uses weighted unit vectors;
length <=1e-12 is undefined. Solar azimuth retains direct bilinear degrees.
Missing pairs contribute no coverage; malformed selected grids fail. Mean mode
ignores detector nodes and remains the default.

Native preparation samples the declared HGT mosaic, retains
EGM96 orthometric heights for radiometry and subtracts PROJ-defined convergence
from true solar azimuth. The physical model separately uses ellipsoidal heights.
`prepare.py --solar-geometry mean`, `--constant-altitude-m`,
`--dem-interpolation cubic_bspline` and `--gradient horn` provide explicit
comparison controls. Native geometry supplies a one-pixel destination halo for
central/Horn illumination. Atmospheric neighborhood filters still truncate at
the requested correction window; use a larger correction window when matching
an interior of full-image processing.

For a destination or halo crossing an L1C angle tile boundary, add an ordered
`l1c_neighbors` list of official product paths beside `l1c` in `input.json`.
Include each product's XML identities in `geometry.resource_sha256`.
All bands in a multiband request must declare the same ordered neighbors.
`NativeGeometry` keeps each product's own registration and selects the first
complete geometry in primary, then neighbor order. It copies all fields from
that product, including the selected band's viewing geometry, before computing
terrain illumination. Destination and halo samples without a complete field set
remain NaN with selected product index -1, including uncovered padded corners
and holes. Composition neither mixes partial field sets nor extrapolates across
gaps. Nodal coverage is selected separately for every band; B04 masks do not
stand in for another band's grids. Selection and field copying run natively on
CUDA. The NumPy selection model is only an analytic test oracle.

With `--source-solar l1c`, source calibration samples only `U*cos(SZA)` at source
pixel centers and selects the first finite illumination in primary, then
neighbor order. It evaluates no
azimuth, viewing angle, elevation or convergence. A solar-valid source outside
the UTM convergence domain remains valid for calibration. Multi-product queries
reuse one Float32 window buffer; uncovered or invalid source samples remain NaN.
Receipts include that buffer's bytes, supplemental product resources and
aggregate native staging bytes. Single-product NaN behavior is unchanged.

Geometry composition completes on its supplied stream. It enqueues candidate
kernels without a host wait per candidate and retains all
borrowed arrays until its outer completion/error drain. This includes the last
relative field from a reusable-buffer iterator. Source illumination retains
one bounded candidate buffer across products/windows; it creates no candidate
image copies. A failed drain retains owners for retry; failed finalization
aborts before uncertain storage is released. Native geometry
uploads declared angle and DEM nodes once, then computes fields on the GPU.
Source illumination is sampled at the registered L1B coordinate lattice's pixel
centers before calibration. With `--source-solar l1c`, the runner retains one full-source Float32
illumination field and fills it in default source windows of 256 rows by 1024
columns. `NativeGeometry(source_window_shape=...)` selects a different window
shape. This query evaluates solar zenith alone, without UTM convergence or
other geometry outputs. Acquisition-timed illumination instead uses the physical
lattice and nodal scratch; it retains one source illumination field. Shared prepared capacity is the larger of the declared
source window capacity and destination halo size; caller scratch is the larger
of their queried byte requirements. Source decoding, TOA storage and warping
retain their existing allocations. No prepared elevation or azimuth files are loaded.
Source quality pixels are decoded on the device. Physical preparation uploads
terrain and model arrays. Warp preparation downloads the two coarse coordinate
planes, then uploads its cell representation; it downloads inverse diagnostics
per call. Their receipts describe their copies and waits separately. Calibration,
warp and atmospheric correction have no image-pixel host round trip.

After resident completion, the runner exports fresh nodes and each mode's TOA,
status, packed validity, physical surface reflectance and encoded DN as NumPy
arrays. `receipt.json` records input/library/resource hashes, the caller
stream/context, preparation choices and stage receipts. Geometry receipts include the declared
source window shape/capacity, prepared sample capacity, allocated scratch bytes,
and each band's retained illumination bytes and actual window coverage. Source-only result
arrays remain owned after model and session closure.

## Select outputs

The source-only `run.py` interface owns frozen
`OutputDemand(resampling, materializations, diagnostics)`. `run()` and
`multiband.run_multiband()` accept it as `output_demand`. Defaults are
`("nearest", "bilinear")`, `("surface", "encoded")`, and `True`, preserving
existing diagnostic files. Installed processing APIs and generic warp defaults
are unaffected.

`resampling` and `materializations` must be tuples of strings. Modes must be
nonempty and unique, chosen from `nearest` and `bilinear`. Materializations
must be nonempty and unique, contain `surface`, and may also contain `encoded`.
Encoded-only requests are invalid. `diagnostics` must be a bool. Wrong types
raise `TypeError`; invalid choices or combinations raise `ValueError`, before
resource, CUDA or output-directory creation. Native failures retain their
native exception codes.

Both CLIs expose `--resampling`, `--materialize` and `--[no-]diagnostics`.
Ingestion requests only bilinear Float32 surface reflectance:

```python
from run import OutputDemand

demand = OutputDemand(("bilinear",), ("surface",), False)
```

Pass `output_demand=demand` to either source-only callable, or append
`--resampling bilinear --materialize surface --no-diagnostics` to either CLI.
Diagnostics never add a resampling mode or imply encoding. Surface-only
materialization invokes no integer encoder and allocates no encoding buffer.
Source UInt16 decoding remains a calibration prerequisite.

Each selected mode returns owned Float32 `surface`, UInt8 `status` and packed
`validity` arrays. Requested `encoded` adds UInt16 DN, with invalid pixels zero.
Destination correction creates fresh status/validity arrays: a sample remains
valid only when its prior status is zero, its prior validity bit is set and
its corrected Float32 value is finite. Prior nonzero statuses are preserved;
other invalid samples receive source NoData status 2 and a NaN surface.
This CUDA work uses the caller stream and leaves staged TOA/status/validity
buffers unchanged. Surface-only materialization returns these existing arrays
without allocating an export buffer.
Diagnostics add TOA, source TOA, destination geometry and applicable source
Sun/coefficient arrays; CLI diagnostics also export fresh physical nodes and,
for multiband requests, per-mode shared visibility/support and per-band
visibility. Without diagnostics, only the selected surfaces, masks and any
requested encoding are exported. `receipt.json` is always written. Callable
results also retain the owned physical grids and receipts; arrays remain valid
after internal geometry, physical and warp owners close. No result is a
borrowed view of destroyed native storage.

Neither selection nor omitted diagnostics removes TOA staging, DDV retrieval,
terrain coefficient iterations, back-projection or source inversion when the
chosen ordering requires them. `run_multiband()` returns products, per-band
grids and a root receipt; its `band_receipts` and optional
`diagnostic_visibility` retain the corresponding per-band receipts and owned
visibility results for export.

## Process multiple bands with retrieved visibility

Run `prepare.py` once per band with a separate output directory. Use identical
granule, window, pixel size, atmospheric preset and initial visibility. Include
B04, B8A and B12 for dark dense vegetation (DDV) retrieval. The multiband runner
keeps their ortho TOA planes on the device and retrieves shared visibility on
each nearest/bilinear destination grid before correcting every requested band.
Solar/elevation fields and uploaded resources are shared across bands; relative
azimuth is derived separately for each band. DDV uses B04 geometry on the common
retrieval grid. Its receipt distinguishes retrieval from the explicit
initial-value fallback.
DDV support counts and the filling mean use the supplied window. Reproducing
full-scene retrieval requires the same full retrieval domain.

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --timeout 600 -- \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/multiband.py \
  --input "$RED_INPUT/input.json" "$NIR_INPUT/input.json" "$SWIR_INPUT/input.json" \
  --session-library "$CUGEO_LOCAL_SESSION_LIBRARY" \
  --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY" \
  --helper-library "$CUGEO_FULL_CAST_LIBRARY" \
  --correction sequential --output "$MULTIBAND_OUTPUT"
```

Add other band inputs to the same command. The runner exports per-band arrays
and shared visibility/support fields. Its measured processing boundary includes
TOA staging, DDV, required coefficients and selected final correction; exports
follow completion. Staging performs no final correction or encoding.
One `GranuleSession` opens one physical model, plans all requested bands once,
and opens one warp session for the granule's detector. Its native terrain atlas
covers the union of those band footprints and stays live across their computes.
Each band retains its own viewing directions, acquisition timing, source
shape, lattice and registration. After staging, `close_physical()` drains and
releases the model and atlas. Source-first correction retains the warp session;
ortho-first closes it before DDV and correction. Returned physical grids remain
caller-owned and readable after this release. A standalone `run()` call creates
and releases this owner for its single band; a supplied owner stays caller-owned.
The session owns reusable physical and warp preparation. Each processing call
owns its temporary arrays, scratch and prepared-grid leases, including all staged
bands and DDV work. Helpers retain allocations before submitting work. Staging
scratch retires at the blocking TOA warp; source-correction scratch retires at
the blocking surface warp. Ortho-first multiband correction retains scratch for
the previous and current correction calls. After a subsequent call succeeds,
the previous call's LUT fields, workspace and mask scratch retire; the final
call's scratch retires after the existing resident-completion wait. Returned
products retain their arrays independently. Cleanup adds no success-path wait.

On failure, the operation drains the supplied stream before releasing arrays,
borrows or dependent resources. A failed drain retains them for retry. If cleanup
also fails, the processing exception remains primary, with `cleanup_error` and
`cleanup_owner`; restore the creating context/thread and call
`error.cleanup_owner.close()` to retry. Explicit session close is also retryable.
Failed finalization aborts before uncertain storage can be reclaimed.
Caller-supplied geometry, tables and granule sessions remain caller-owned.
Per-band physical reports are cumulative within the granule.
Pass `solar_sampling="row"` (the default), `"granule-midpoint"` or
`"granule-linear"` to `GranuleSession` to select per-row ERFA, one fixed
midpoint vector, or one shared midpoint position/velocity state evaluated at
each band's row times. This changes only source TOA illumination; atmospheric
correction keeps its L1C angles and LUTs. Per-band receipts record
`solar_timing.sampling` and `solar_timing.reference`; the reference is null for
row sampling and gives the anchor band and sensor line for the approximations.
Returned grids and corrected arrays stay caller-owned after
closure. A close precondition failure retains the owners for retry after restoring
their context and host thread. Shared setup time is in the multiband total and `physical_preparation`;
per-band staging times exclude that setup.

One native geometry owner uploads the declared DEM and SAFE solar nodes once
and computes destination fields on the GPU. Its terrain illumination cache is
shared across bands and nearest/bilinear correction calls for the same solar
and gradient policy when complete-field coverage is shared. Nodal coverage is
band-dependent and can require separate composed terrain. Per-band viewing
angles and relative azimuth remain separate; DDV uses B04 geometry. No prepared NumPy geometry files are consumed.
One explicit prepared-table owner serves the requested band/resolution keys.

The root `correction_preparation` records that common owner, its resource
`staging_bytes`, zero `geometry_field_h2d_bytes` and the number of terrain
illumination preparations. Per-band `spatial_geometry` records describe the same owner at
staging completion; their resource bytes are not additional uploads. Native
output-field uploads, including DDV elevation, are zero. The root
`ddv_staging_h2d_bytes` records retrieval LUT uploads separately from each
band's selected-correction LUT uploads. Physical, decoder and
warp transfers retain their own receipts. Per-band
`staging_processing_seconds` and `staging_boundary` cover physical-node calculation, decode, calibration and selected TOA; the root `processing_seconds` includes shared DDV and the selected
correction for all bands.

## Retain tables across granule observations

`run()` and `run_multiband()` accept optional `lut_resources=LutResources(tables)`
over a caller-owned `PreparedSen2CorTables`. Without it they create and close one
table owner for the call. Register configurations explicitly with
`lut_resources.register(configurations)` before passing external bindings. Each
distinct declared path/SHA-256 pair is captured and verified once while its
registration remains live. Repeated declarations use the captured snapshot;
path replacement requires a new declared digest and explicit registration.
Expired bindings require explicit registration again. Only this verified LUT
check leaves the per-granule input hash loop; all other input/resource checks run.

Table keys compare content with exact-byte collision verification, band, exact
resolution, spacecraft and CUDA context/device. Filenames select no identity or
algorithm. Sampling uses fresh geometry/visibility fields on every request.
Multiband inputs require a common preset filename; that name neither verifies
resource content nor determines reuse.
DDV borrows B04/20 m and B12/20 m from B12's explicit, manifest-verified 20/60 m
resource. The runner opens no inferred sibling LUT path. Both DDV borrows end
before any final band correction.

Defaults retain at most 2,752,512 device table bytes, with 344,064 active
nonretained bytes, 1,048,576 registered source bytes and eight source records.
Scoped borrows pin entries; idle entries are evicted. Retention-disabled work
uses the bounded active capacity; a DDV request needs two simultaneous tables.
True minimum-set exhaustion raises resource code 8. Source-record eviction also
retires idle tables holding its last captured bytes. Close on the creating
process/thread with the bound context and explicit stream live; close rejects
live borrows and preserves uncertain owners for retry. No sampled fields or
generic atmospheric tables are retained by this owner.

`prepared_tables` receipts contain before/after snapshots and actual work
deltas. Root workload totals include registration and all table uses; per-band
work and DDV work partition upload bytes. Do not sum repeated snapshots as
transfers. `operations.lut_uses` includes hits; `lut_uploads` contains only actual
completed preparations. Provenance stays request-local. Allocator reservations
are separate from live payload and may remain after close.

`iter_multigranule()` in `multigranule.py` yields one completed resident result
per manifest observation, using caller-owned `LutResources`. Each result contains
`products`, `grids`, `receipt`, `prepared_tables`, `configurations`, original
product/observation identity and `processing_seconds`. Each observation stages
raw imagery, physical geometry, calibration, DDV and correction afresh.
Processing downloads no result arrays and performs no output mask checks or
fingerprinting.
Input/resource identity verification remains part of preparation.

Use the iterator on the table owner's creating thread and supplied stream.
Keep the owner open until iteration ends or closes. Results own their arrays,
including any diagnostic visibility in the receipt, and remain valid after
iterator and table closure. The suspended iterator keeps no result reference.
Release each result and any array aliases before advancing if only one granule
should remain resident. Holding results intentionally retains device memory.
Use `contextlib.closing` when iteration can stop early:

```python
from contextlib import closing
from multigranule import iter_multigranule

with closing(iter_multigranule(
    observations, stream=stream, lut_resources=resources,
    output_demand=demand, **native_options,
)) as results:
    for result in results:
        process_resident(result["products"])
        del result
```

Here `resources` wraps a live caller-owned table owner; `native_options` contains
the same library paths, grid step, correction and ordering used by the single
call. `process_resident` is caller processing on the supplied stream. Retain all
arrays it uses until its own GPU work completes. Closing the iterator schedules
no work and leaves external table resources open. Native processing failures
retain their codes and the multiband owner's failure-drain behavior.

`check_multigranule.py` is the on-demand qualification runner. It checks every
requested output, downloads arrays, validates inventory and mask consistency,
and writes small receipts/fingerprints instead of images. Those checks and
hashes belong to its `qualification_seconds`; `processing_seconds` ends before
the result reaches the caller. Neither duration includes caller idle time
between requests. Original product IDs and distinct observation indices are
mandatory.
Create a two-observation manifest from prepared configurations, including every
intended band. Repeating a product preserves its ID and uses another index:

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python - \
  "$RED_INPUT/input.json" "$NIR_INPUT/input.json" "$SWIR_INPUT/input.json" \
  "$OBSERVATIONS_JSON" <<'PY'
import hashlib, json, sys
from pathlib import Path

paths = [Path(name) for name in sys.argv[1:-1]]
product = Path(json.loads(paths[0].read_text())["paths"]["granule"]).name
inputs = [{"path": str(path.resolve()),
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths]
observations = [{"product_id": product, "observation_index": index, "inputs": inputs}
                for index in range(2)]
Path(sys.argv[-1]).write_text(json.dumps({"observations": observations}, indent=2))
PY
```

Under the same runtime and GPU admission as above, run:

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --timeout 600 -- \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/check_multigranule.py \
  --manifest "$OBSERVATIONS_JSON" --output "$REPLAY_JSON" \
  --session-library "$CUGEO_LOCAL_SESSION_LIBRARY" \
  --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY" \
  --helper-library "$CUGEO_FULL_CAST_LIBRARY" \
  --resampling bilinear --materialize surface --no-diagnostics
```

The qualifier checks complete inventories, finite/status/validity masks and
fingerprints; it performs no independent physical numerical qualification.
`check_replay_sampling.py` explicitly iterates results inside its caller-owned
comparison scope and checks each result through its qualification provider.
Its LUT comparisons execute during processing, so its durations include that
instrumentation and are not uninstrumented benchmark evidence. Close the table
owner after iteration and qualification finish.

Geometry fields remain fresh per observation and no sampled fields are cached.
Qualification reports retain only detached JSON evidence after releasing result
arrays. Old packets retain their original source hashes and reject changed code;
never rewrite them as fresh execution. Cropped observations do not establish
complete-scene physical or surface accuracy. See
[table measurement boundaries](prepared_tables_measurement.md).

`check_lut_integration.py` is a required local source-only witness, outside
installed suites/manifests. Pass B04/B8A/B12 `--input` configurations, the three
native libraries and a fresh JSON `--output` under exclusive admission. It
checks iterator exhaustion/early close/later failure, caller-retained arrays
after table closure, default/selected transparency, cold/warm reuse, bounded nonretained
execution, minimum-set failure, partial failure/retry, immutable bindings and
independent direct-row LUT samples. It does not qualify full pipeline values.

Run [check_correction_validity.py](check_correction_validity.py) without scene
files to check final correction validity under exclusive GPU admission. It
supplies analytic geometry and radiative inputs to `correct_planes`; native
normalization, all five corrections and encoding run unchanged. A scalar model
checks both samplers, surface-only/encoded and diagnostic demands, prior error
precedence, nonfinite inputs, odd bitmap lengths and unchanged staged buffers.
Results are read again after input-provider references are released. This is
an analytic validity/ownership check, not atmospheric or physical qualification.
Set `CUGEO_RASTER_LIBRARY` and `CUGEO_PROJ_LIBRARY` to the matching native
libraries, then run from `cugeo-raster/` with a fresh report path:

```bash
PYTHONPATH="$PWD:${PYTHONPATH:-}" \
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --quiet --timeout 300 -- \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/check_correction_validity.py \
  --gpu-run "$CUGEO_GPU_RUN" --report "$REPORT"
```

Run its CPU oracle controls with
`python -m unittest discover -s experiments/surface_reflectance_pipeline -p test_correction_validity.py`
through the same uv project. These CPU controls execute no correction kernels.

`check_replay.py --manifest ... --result ... --mode compatible --output ...`
checks nonempty manifest/output populations, once-while-retained work, bounds
and cleanup. `--mode transition` checks two different spacecraft and idle
eviction; `--mode bypass` checks retention-disabled work. Optional `--trace`
accepts an Nsight SQLite export and compares actual correlated table-copy
events inside `sen2cor/prepare` ranges. These local checks establish execution
and accounting contracts, not independent numerical values.

## Check the result

This experiment has no independent pixel reference for TOA, physical nodes,
atmospheric coefficients, DDV or surface reflectance. The checks below cover
request admission, receipts, accounting, source windows and sampled azimuth;
they do not qualify radiometric or physical numerics.

Run the mandatory multiband CLI preflight from `cugeo-raster` in the isolated
runtime environment before GPU processing:

```bash
PYTHONPATH="$PWD" uv run --project "$RUNTIME_PROJECT" --offline --no-sync python \
  experiments/surface_reflectance_pipeline/check_multiband_preflight.py -v
```

Run the CPU receipt checks in the reference environment:

```bash
uv run --project "$REFERENCE_PROJECT" --offline --no-sync python \
  experiments/surface_reflectance_pipeline/check_receipts.py -v
uv run --project "$REFERENCE_PROJECT" --offline --no-sync python \
  experiments/surface_reflectance_pipeline/test_lut_receipts.py -v
```

These CPU checks exercise resource receipts and table-work partitions. Run
`python -m pytest experiments/surface_reflectance_pipeline` in the same
environment for the independent raw-LUT model, missing/corrupt evidence controls,
provider admission and allocation-free surface-only materialization. These checks
establish no native numerical or CUDA completion acceptance.

`check_demand.py --request-only --output REPORT.json` checks request admission
without a device. Under exclusive GPU admission, supply `--input`, the three
native libraries and a fresh `--output` to check selected inventories, masks,
materialization allocation, native errors and arrays after owner closure.
`check_granule.py` exercises shared/separate owners, the real multiband CLI,
provider failure after submission and mismatched session admission. Its
`--checks` option selects these on-demand witnesses.

`check_replay_sampling.py --manifest MANIFEST.json --output REPORT.json`, with
the three native libraries under exclusive admission, supplies a qualification
LUT provider through the runner's existing `lut_resources` interface. It compares
all six completed sample fields against original XDR and checks both live DDV
table payloads and bounded wrapper inputs. Queries are inputs to this comparison,
not independent physical truth; internal DDV search and complete surface values
remain unqualified. The tool owns its serial comparison scope; processing has
no validation hook. It rejects empty, partial and missing comparison populations. Provider reuse
counts and call order do not establish output demand.

Run `check_windows.py` in the reference environment to check the pipeline's
source-window orchestration against GDAL and ndimage, default native capacity,
and retained illumination allocation. It uses the shared synthetic SAFE/DEM
fixture producer in `python_tests/surface_geometry_fixtures.py` and needs no
scene inputs. From the library directory, run:

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --timeout 600 -- \
  uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/check_windows.py
```

Pass check method names to select individual cases. Missing reference or CUDA
dependencies exit 77 with a skip reason; zero cases or unknown names fail.
These pipeline checks run separately from ordinary library tests.

### Check adjacent geometry

Run [check_adjacent_geometry.py](check_adjacent_geometry.py) in the reference
environment with matching native raster and projection libraries. The default
on-demand checks generate synthetic SAFE/DEM inputs with three registrations,
invalid solar nodes and a 359°/1° product seam. A scalar hat-basis oracle checks
all six halo fields, per-band mean and explicit detector-nodal viewing,
declared precedence and uncovered NaN samples. Nodal cases include overlapping
detectors with different values, per-band coverage differences, independent
component steps, NaN contributors and periodic 359°/1° interpolation. Independent scalar illumination and terrain models check source
windows and central/Horn consumers. Actual native owners are observed through
identity/inventory and malformed-selected-grid construction failures, pending caller-stream work and idempotent close; returned
arrays are read after closure. These analytic fixtures establish no official
product or corrected-image acceptance. The independent serial geometry oracle
reads each declared product separately, selects complete rows with a scalar
host scan, then computes terrain from the selected halo. Its dedicated source
illumination scan demands only finite solar illumination. A gated CUDA-stream
control checks that composition submissions return while prerequisite work is
pending, that borrowed inputs remain live, and that success/provider-error
scope exit drains before release. It covers complete seven-field tuples,
two-field selection reuse and one-field illumination. Its watchdog breaks a
blocking-mutant deadlock; it does not measure throughput.

From `cugeo-raster/`, use a fresh report path and a SHM temporary/cache directory:

```bash
export PYTHONPATH="$PWD"
uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --quiet --timeout 240 -- \
  uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/check_adjacent_geometry.py \
  --report "$REPORT"
```

Pass check method names to select cases. Add `--official --input INPUT.json`
for a caller-supplied original L1C XML/DEM inventory and boundary destination
in the pipeline input format. That branch verifies resource identities, runs
B04/B8A/B12 geometry and terrain, and fingerprints nonempty results. It does not
supply an independent corrected-image oracle. `--official` without an existing
input exits 77 after the analytic checks run; the analytic run needs no external
scene. Missing runtime dependencies also exit 77. Numerical, resource and
lifetime failures return nonzero.

### Check corrected pixels across an original tile boundary

Run [check_adjacent_boundary.py](check_adjacent_boundary.py) with an original
input JSON, ordered original L1C products and matching native libraries. It
checks default mean viewing and explicit detector-nodal viewing. Each reference
candidate comes from a separate native single-product plan over the full scene
and halo. A scalar NumPy scan selects complete seven-field rows before native
terrain and correction primitives consume that halo. Both corrections keep the
same full domain, including the neighborhood means. This checks composition;
it supplies no independent interpolation, physical or atmospheric truth.

The control requires spatial solar, L1B source illumination and a common
product/destination CRS. Supply a physical detector ID matching the original L1B
XML and a projected boundary coordinate matching an original primary image
edge. Nearest and bilinear outputs are compared over the entire domain, with
nonempty accepted pixels on both sides and immediately beside the seam.
Status, encoded values and live validity bits are exact; unused bitmap padding
is unspecified. Float comparisons use rtol=0 and atol=1e-6, with 5e-5 degrees
for angular fields and 2e-7 for geometry illumination. Actual geometry owners
close before comparisons. The check blocks GDAL, Rasterio, SciPy and Python
ERFA imports; its explicit scalar reference transfers selected fields back to
the GPU and records their bytes.
Each path independently requires finite surface, zero status and a set live
validity bit to identify exactly the same pixels.
Rejected pixels must have NaN surface and encoded NoData zero.

Use fresh report/work paths; retained arrays can include large source
auxiliaries, so use private SHM work and cache directories.
Supply the physical-model, physical-terrain and projection libraries through
`CUGEO_PHYSICAL_MODEL_LIBRARY`, `CUGEO_PHYSICAL_TERRAIN_LIBRARY` and
`CUGEO_PROJ_LIBRARY`. From `cugeo-raster/`:

```bash
export PYTHONPATH="$PWD:$PWD/experiments/native_ortho:${PYTHONPATH:-}"
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --quiet --timeout 900 -- \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/check_adjacent_boundary.py \
  --input "$INPUT" --session-library "$CUGEO_LOCAL_SESSION_LIBRARY" \
  --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY" \
  --helper-library "$CUGEO_FULL_CAST_LIBRARY" --grid-step 64 \
  --detector "$DETECTOR" --boundary-axis "$AXIS" \
  --boundary-coordinate "$BOUNDARY" --gpu-run "$CUGEO_GPU_RUN" \
  --work-dir "$WORK" --report "$REPORT"
```

To check unchanged default mean results against an explicitly archived
committed run, also pass `--baseline-arrays`, `--baseline-report`,
`--baseline-input` and `--baseline-receipt`. The report must identify the source
commit, matching destination/product order, full correction context and closed
owners. The input closure, physical registration and archived array hashes
must match. Without these options, the report marks that regression comparison
as not supplied. Missing input files or optional runtime dependencies exit 77;
comparison and provenance failures return nonzero. Reports retain failures and
record source, library and supplied-resource hashes. GPU admission exit 86
invalidates the run even if a body report exists.

Run its CPU oracle/negative controls separately:

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python -m unittest \
  discover -s experiments/surface_reflectance_pipeline -p test_adjacent_boundary.py
```

### Check sampled azimuth

Run [check_azimuth.py](check_azimuth.py) to compare native sampled azimuth with
an analytic Float32 field and independent PROJ convergence. Its default run
covers interpolation cells with 0.5° node spacing, near-wrap values, invalid
nodes and registration/coverage edges.
Computed azimuth comparisons use an absolute tolerance of `5e-5` degrees;
finite masks remain exact. The registered `python_tests.test_surface_geometry`
module also checks those angular bases across cells and coverage edges. The reference environment
needs NumPy, CuPy, GDAL 3.8.4 and PROJ 9.4. From `cugeo-raster/`, run:

```bash
export PYTHONPATH="$PWD"
export CUGEO_RASTER_LIBRARY="$CUGEO_LOCAL_SESSION_LIBRARY"
uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --timeout 600 -- \
  uv run --project "$REFERENCE_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/check_azimuth.py --report "$REPORT"
```

Supply a fresh `--report` path. Add `--input INPUT --site ROW COLUMN` to check
a declared physical location and its easting perturbations; `--physical-only`
omits the synthetic cases. `--negative` corrupts an expected sample and must
fail. The command verifies existing exclusive admission; it does not acquire
it. Exit 0 means the requested work ran and passed; 77 reports a missing
optional dependency or CUDA device; invalid CLI arguments return 2. Numerical
or runtime failures return nonzero, normally 1.

## Source solar geometry and correction ordering

Source calibration uses L1B acquisition timing by default. Native ERFA supplies
row-wise ITRS Sun vectors; the native illumination operation evaluates observer
geometry on the physical lattice and samples `U*cos(SZA)` onto raw pixels.
`prepare.py --source-solar l1c` selects the matching L1C solar-grid comparison.
`--solar-geometry mean` retains the explicit constant-angle comparison control.
Destination correction still uses the matching L1C spatial solar grids and
per-band mean viewing angles.

Pass `--ordering source-first --correction terrain` to `multiband.py` to retrieve
DDV on provisional common-grid TOA, prepare terrain coefficient maps, sample
them back onto raw source pixels, correct source TOA and perform the final
warp. The default `--ordering ortho-first` applies correction after the warp.
The single-band `run.py` also accepts source-first flat and terrain correction.
Source-first execution branches before final correction. It retains provisional
TOA for DDV and terrain coefficient iteration, samples coefficient maps onto
the source grid, inverts source TOA and warps the resulting surface. It performs
no discarded ortho-first surface correction. Each band and requested mode
uploads one coefficient-map LUT; shared DDV uploads its two retrieval LUTs
separately. Standalone ortho-first correction shares one LUT across its modes.
Receipts record actual table uploads and samples and include final native warp
receipts. They do not count correction or encoding provider calls.
The three retained source coefficient fields are allocated once per correction
and filled through the same source-window planner as L1C illumination. The
coefficient sampler prepares only the declared window capacity and reuses
bounded scratch, including at nonzero source origins and edge windows.
Source decoding, TOA and retained correction fields still scale with the source
image; this workflow does not stream the complete image pipeline.
Source-first adjacency and BRDF are unsupported. Coefficient maps have finite coverage; raw queries beyond their
nodal footprint become NaN. Provide a surrounding common-grid window when
comparing an interior region.

The runtime uses no pyerfa, GDAL or Rasterio. Native ERFA is part of the
isolated physical provider. Diagnostic NumPy outputs include the small Sun-vector table,
calibrated source TOA and common-grid coefficient maps; none is a runtime input.

## Check granule ownership

`check_granule.py` drives the real `multiband.py` entry point with the native
providers and checks exported output inventories, nonempty arrays and
finite/status/validity consistency. Its direct-owner checks compare complete
arrays from separate and shared sessions, verify closed native handles and
released grid arrays, and check pool usage after failure cleanup. Pass
explicit prepared `--input` files and the three library arguments above, plus a
fresh `--output`. The default selects B04/B8A/B12; `--all-bands` checks every
supplied band. `--ordering source-first` selects that caller path.

The lifetime witness succeeds on earlier bands, then injects LUT borrow and
partial-sample failures after real staging. `--ordering` selects the ordering
for these requests. The provider queues a CUDA completion marker and raises
`IO_ERROR`; the partial-sample case also submits writes to helper-local outputs.
The witness checks that those outputs stay live at the supplied-stream wait,
the error code survives and the stream completes inside the still-open session.
Source-first also checks completion before prepared-grid release; ortho-first
grids close before failure injection. It reads every earlier grid and output after
close and allocation churn. Admission checks reject each physical resource
identity, band, stream, step, context and host-thread mismatch before compute,
and reject staging after physical closure. Direct-owner comparisons remain
supplementary. Use `--checks multiband`, `--checks lifetime admission`,
or `--checks direct` to select a focused subset. `--physical-only` omits the
multiband/correction witnesses; it does not establish their guarantees.

These source-only checks run under exclusive admission and are required local
pre-merge checks, outside the installed test suites and lanes. Missing exported
products fail the real-caller witness; releasing a prepared grid with pending
work fails the source-first in-session completion witness. They establish no
independent numerical acceptance.

The on-demand CPU `test_operation.py` controls use weak references and injected
provider failures to check helper-local storage, partial submission, failed
drain, retry, setup rollback and caller-owned outputs in both orderings.
They establish no CUDA completion or numerical acceptance.

## Measure physical setup and the complete workflow

`benchmark_physical.py` records first-owner, warm-up and three warm repetitions
for separate/shared owners. Its report identifies sources, libraries, build
receipts, grid step, GPU, UUID and driver. The clock includes open/plan, warp
setup, direct grids, Sun vectors, report/wait and close. Full exports, equality
checks, imagery and correction follow or are excluded. First-owner timing does
not imply a cold OS cache.

Capture the same benchmark with Nsight and attribute its completed NVTX ranges
with `benchmark_profile.py`. Attribution checks matching identities and inputs,
then records actual CUPTI H2D/D2H/D2D copy counts and bytes inside each physical
stage, including native uploads and report scalars. Full grid exports occur
outside those ranges. Missing ranges or empty copy populations fail. The JSON
before attribution contains only measured Python report bytes, not a complete
native transfer measurement.

From the library directory, supply fresh output paths and all intended band
inputs (include the ten workload bands for a ten-band comparison):

```bash
INPUTS=("$RED_INPUT/input.json" "$NIR_INPUT/input.json" "$SWIR_INPUT/input.json")
LIBRARIES=(--session-library "$CUGEO_LOCAL_SESSION_LIBRARY"
           --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY"
           --helper-library "$CUGEO_FULL_CAST_LIBRARY")
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --quiet --timeout 600 -- \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/benchmark_physical.py \
  --input "${INPUTS[@]}" "${LIBRARIES[@]}" --grid-step 64 --repeats 3 \
  --output "$BENCHMARK_JSON"
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --quiet --timeout 600 -- \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --wait=primary --resolve-symbols=false --cuda-memory-usage=true \
  --output "$CAPTURE_PREFIX" \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/benchmark_physical.py \
  --input "${INPUTS[@]}" "${LIBRARIES[@]}" --grid-step 64 --repeats 3 \
  --output "$CAPTURE_JSON"
nsys export --type sqlite --output "$CAPTURE_SQLITE" "$CAPTURE_PREFIX.nsys-rep"
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/benchmark_profile.py \
  --benchmark "$BENCHMARK_JSON" --capture "$CAPTURE_JSON" --sqlite "$CAPTURE_SQLITE"
```

Memory fields in the benchmark are sampled live-device deltas and process
high-water RSS, not true stage peaks. Nsight allocation traces have their own
scope and exclude untraced context/driver memory; copy totals do not establish
allocation peaks. Report these scopes separately.

Measure the complete workflow independently, using its resident-completion
receipt for processing time and the trace for copies and allocations:

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  "$CUGEO_GPU_RUN" --exclusive --quiet --timeout 600 -- \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --wait=primary --resolve-symbols=false --cuda-memory-usage=true \
  --output "$WORKFLOW_CAPTURE" \
  uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  experiments/surface_reflectance_pipeline/multiband.py \
  --input "${INPUTS[@]}" "${LIBRARIES[@]}" --grid-step 64 \
  --correction terrain --output "$MULTIBAND_OUTPUT"
```

Use destinations covering the complete source footprint for whole-granule
claims. The default 256 by 256 destination is a window even when the decoder
reads a whole source. Do not infer full-workflow speedup from physical setup.

## Check output demand

`check_demand.py --request-only --output "$REPORT"` checks immutable request
validation without a device. The GPU form takes one prepared `--input`, the
three native library arguments and a fresh JSON `--output`, under exclusive
admission. It covers flat/terrain, source/ortho-first, selected modes and
encoding separately, then reads returned arrays after owner closure.
`--selected-only` selects the ingestion request for bounded mutation and
sanitizer runs. `--correction` and `--ordering` restrict focused checks;
`--default-only` retains the default demand for the selected paths.

These on-demand witnesses check requested output inventories, dtypes, masks
and retained LUT-work, transfer, terrain and warp receipts. A focused check
uses the supported CuPy allocator boundary to reject any allocation during
surface-only materialization and verifies that it returns the existing
surface/status/validity arrays. The witnesses do not count correction,
inversion, encoding or prepared-grid provider calls. The demand witness also
checks that malformed LUT data returns `INVALID_ARGUMENT` with the supplied
stream completed; this is separate from the granule witness's injected
provider failure. These checks establish no independent numerical answers.
Complete-granule qualification requires a destination covering the entire original ten-band
granule and its correction domain, rather than the default cropped window.
