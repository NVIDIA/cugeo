# GeoPackage oracle and fixtures

`oracle.py` uses GDAL to create GeoPackage files and read independent complete
rows. Production decoding is part of the ordinary native library. The
[native source contract](../../contracts/geopackage.md) and
[input-format reference](../../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md#file-and-layer-lookup)
describe its admitted scope.

From `cugeo-geometry`, regenerate the checked-in Python/CLI corpus with a
Python environment that exposes GDAL's bindings:

```bash
uv run --no-sync python backends/cudf/tests/geopackage/oracle.py   freeze tests/fixtures/geopackage
```

The manifest records full typed GDAL rows, geometry point counts, CRS and
file checksums. Native merge-tier entries generate their own larger corpus,
covering 512-byte, 4 KiB and 64 KiB pages, noncontiguous leaves and overflow
geometry/text/blob payloads. Capability checks remain separate from corrupt
record, header, WKB and page controls.

Run the normal native source and sanitizer entries through GPU admission:

```bash
tools/gpu_run --slots 1 -- build/native/env/bin/ctest   --test-dir build/native/cugeo-geometry-cudf-build --output-on-failure   -R '^cugeo_geometry_cudf_geopackage_'
```

Python and CLI coverage runs in the ordinary Python API suite. The source
profiling events `geopackage_open` and `geopackage_read` report host planning,
completed transfer and decode wall intervals; disable profiling for ordinary
end-to-end measurements. KvikIO compatibility mode reports staged transport;
a GDS request without transport verification makes no GDS claim.
