# Host read conversion fixtures

`reference.json` lists every pair of the six native scalar types, the
source-typed ramp and selected-overview workflows, small/vector-sized NaN
observations and bounded/boundless fill observations. Pair and sampling NumPy
archives contain source samples, independent expected arrays and unmodified
GDAL observations. Fill archives retain source samples and masks. Sampling
expectations apply the exact conversion model to GDAL's source-typed sampled values, retained as
`sampled_source`; every integer observation is classified against that model.
`defects` records only proven inexact half-unit additions and the two precise
Float32 NaN exceptions; the product
always uses the independent model value. Identity expectations preserve sample
bits, including signed zero and a noncanonical NaN payload.

`environment.json` identifies the source-built Rasterio 1.4.4, GDAL 3.8.4 and
NumPy 2.2.6 reference, dependency artifacts, Python ABI, extensions, loaded
native libraries and private PROJ data. The external evidence bundle includes
the build command, flags, compiler/link logs and successful dependency check.
The generator validates that bundle and the effective private PROJ search
path before reading pixels. Neither Rasterio nor GDAL is a product dependency.

From the raster directory, with `REFERENCE_EVIDENCE` naming that private bundle:

```console
PROJ_NETWORK=OFF PROJ_DATA="$REFERENCE_EVIDENCE/proj-data" \
UV_PROJECT_ENVIRONMENT="$REFERENCE_EVIDENCE/venv" \
uv run --no-sync python -m scripts.generate_read_conversion \
  --reference-evidence "$REFERENCE_EVIDENCE"
```

Append `--check` to regenerate and compare without writing. The generator
owns `manifest.json`, `SOURCE_MANIFEST.json`, the encoded sources, archives,
reference observations and `native.rs`. Public Python and Rust tests consume
the same complete pair set. Offline hash/schema verification requires no
reference installation or GPU. Empty allocating output additionally runs on
demand under GPU admission with `CUGEO_RASTER_RUN_DTYPE_ALLOCATION_GPU=1`.
