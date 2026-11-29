<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Capability and performance characterization

The checked-in [GeoTIFF corpus manifest](../benchmarks/data/geotiff-corpus.json)
pins a public Element 84 Sentinel-2 L2A B02 COG. Download that file once,
then characterize it offline:

```console
mkdir -p /tmp/geotiff-corpus/rasters
cp benchmarks/data/geotiff-corpus.json /tmp/geotiff-corpus/manifest.json
curl -fL "$(python3 -c 'import json; print(json.load(open("benchmarks/data/geotiff-corpus.json"))["files"][0]["url"])')" \
  -o /tmp/geotiff-corpus/rasters/B02.tif
PYTHONPATH=. python3 scripts/characterize_geotiff_corpus.py \
  /tmp/geotiff-corpus --output /tmp/cugeo-raster-geotiff-corpus.json
```

The command checks every manifest entry's size and SHA-256 before probing
any raster. It records native parser and one-pixel portable read/write
outcomes. The directory contains `manifest.json` and `rasters/`. A manifest
is a JSON object with `format` set to `cugeo-geotiff-corpus` and a nonempty
`files` list. Each entry supplies a unique plain `filename`, its `bytes`, and
its `sha256`. Record identities from verified source files before adding
entries. The command refuses to probe any raster if an identity is missing or
mismatched.

The command emits ordinary JSON. Its writer check is an exact one-pixel
roundtrip of the source sample type and band count with a synthetic
gray-plus-undefined color profile. It does not read source pixels or establish
source metadata or image equivalence. It does not qualify nvTIFF or make the
corpus a release gate.

Run the focused exact oracle on the same pinned file:

```console
PYTHONPATH=. python3 tools/check-element84-sentinel2-cog.py \
  /path/to/B02.tif --output /tmp/cugeo-raster-element84-check.json
```

On 2026-09-23, the verified file passed native metadata checks and three
UInt16 windows totaling 7,894 exact pixels against GDAL. The native portable
Deflate reader reported no fallback. A one-pixel write preserved the value,
EPSG:32752 grid, nodata, scale, and offset when independently reopened with
GDAL. This focused exact-oracle check covers one provider profile; it does not
qualify a direct nvTIFF cell.

On 2026-09-28, `--device` read the same file through the ordinary reader into
caller-owned CUDA memory using nvTIFF 0.8.0.82 and nvCOMP 5.3.0.16 in an
evidence-only build. The full image and odd, tile-crossing, and edge
windows matched GDAL exactly in tight and pitched output with padding intact.
nvTIFF does not verify this profile's bitstream integrity and can report
success for corrupt Deflate tiles ([tiled C1 cell](nvtiff-qualification.md)).

Complete calls to a ready CuPy array with a warm page cache, release build,
RTX 6000 Ada, nvTIFF 0.8.0.82, nvCOMP 5.3.0.16, and Rasterio 1.5.1 with GDAL
3.12.4 (median of seven):

| Window | direct nvTIFF | cugeo-raster host Deflate + H2D | Rasterio + H2D |
| --- | --- | --- | --- |
| full 10980 x 10980 | 185 ms | 920 ms | 586 ms |
| 1024 x 1024, tile-aligned | 112 ms | 7.5 ms | 4.8 ms |
| 512 x 512 at (1000, 3001) | 121 ms | 26.6 ms | 16.1 ms |
| 64 x 64 inside one tile | 108 ms | 6.8 ms | 4.5 ms |

Nsight Systems shows that a 64 x 64 read copies about 1.2 MB host to device
and spends about 106 ms in one nvCOMP `inflate_kernel` launch for the single
1024 x 1024 tile. Full-image decode overlaps 121 tiles. Direct nvTIFF is faster
only when many tiles decode together, so this evidence does not support
automatic selection.

The [batched nvCOMP Deflate reader](nvcomp-deflate-tiff.md) reads the same
profile with every tile's zlib header, nvCOMP status, size, and Adler-32
verified. It matched GDAL exactly for the full image; the odd, tile-crossing,
edge, and one-pixel windows; and overviews 1 to 3, in tight and pitched output.
Six single-tile corruptions of a checked-in fixture, including a valid stream
that inflates to four times the tile size, each failed closed with
the failed destination unchanged.

`benchmarks/benchmark_nvcomp_deflate_tiff.py` compared it with Rasterio on
2026-09-28. Each run read from eight independently opened handles of the
pinned file with a warm page cache. Every run ended with all pixels in CuPy
device arrays. cugeo-raster used two readers on two streams, with eight host read
threads each. Rasterio used a 32-thread pool with one dataset per thread,
followed by one host-to-device copy per window. The release build ran on an
RTX 6000 Ada with nvCOMP 5.3.0.16, Rasterio 1.5.1, GDAL 3.12.4, and CuPy 14.2.
Another process shared the GPU during the runs.

| Workload (median of seven, p90 in parentheses) | cugeo-raster nvCOMP | Rasterio, GDAL 1 thread | Rasterio, GDAL all CPUs |
| --- | --- | --- | --- |
| 8 full images, 968 tiles, 964 MP | 288 ms (306) | 1,011 ms (1,126) | 514 ms (1,083) |
| 2,048 random 256 x 256 windows, seed 20260928 | 391 ms (406) | 810 ms (1,134) | 885 ms (1,527) |

In the full-image run, each reader call read 584 MB from files in 37 ms and
spent 199 ms on the GPU for 484 tiles. Nsight Systems attributes about 90% of
GPU time to nvCOMP's `inflate_kernel`. Verification, predictor, and window
copies take the rest. A call's latency is bounded below by one 1024 x 1024
tile's inflate time, which is more than 100 ms. Splitting the same 2,048
windows into calls of 256 raised the median to 1,299 ms. Use this reader for
large batches, not single interactive windows.

For host metadata and planning latency, run the focused offline comparison
against a pinned partial L1C SAFE directory and an RPC GeoTIFF crop:

```console
CUGEO_RASTER_LIBRARY=/path/to/orthorect/libcugeo_raster.so \
  python3 benchmarks/benchmark_product_planning.py \
  --safe /path/to/partial-product.SAFE --rpc /path/to/rpc-crop.tif \
  --output /tmp/cugeo-raster-product-planning-benchmark.json
```

It checks the fixture hashes and geometry before timing, then alternates
cugeo-raster and GDAL calls after warmup. It measures SAFE product metadata
discovery, B02 JP2 open/close, and a 108-point RPC boundary proposal without
pixel decode, transfer, or GPU work. The GDAL SAFE metadata view advertises
missing spectral bands in a partial extraction while the native catalog reports them;
its time is context, not an equivalent-function speedup. The same-grid RPC
inverse comparison is the closest matched workload. Automatic UTM planning
has no GDAL lane in this packet.

`scripts/characterize.py` is the single characterization entry point. It
reconciles the checked-in capability manifest with the loaded native
artifact, executes selected registered runners, validates every common packet,
and writes a capability ledger plus one consolidated Markdown/HTML scorecard. A
timing result qualifies a capability only after its independent correctness
evidence passes and its receipt reports no fallback.

`--data-root` names the volume that holds the corpora and results; it has no
default. Machine-local corpora and results are not tracked. Use `/tmp` for schema/smoke bring-up:

```console
python3 scripts/characterize.py --profile smoke \
  --data-root /tmp/cugeo-raster-characterization-data \
  --results-root /tmp/cugeo-raster-characterization-results
```

The command emits one run directory containing `capability-ledger.json`, one
versioned JSON file per performance or unmeasured row under `packets/`, the raw
registered-runner documents, `scorecard.md`, `scorecard.html`,
`comparisons.json` containing the complete matched matrix, and a final
`run.json`. Smoke timings are descriptive schema evidence only; they have no
performance threshold.

The scorecard is a single operation-by-approach matrix: each exact operation
contract is one row and every measured implementation is a column. Each cell
reports the first-execution wall time (`cold_wall_seconds`), the warm median
with p10/p90 and sample count, decoded or logical GiB/s, and compact memory
evidence. Unsupported, unmeasured, failed, fallback, and correctness-failing
entries are omitted from the human report rather than rendered as empty rows.
“Cold” means the first execution after that lane's construction/open step; it
is not a storage-cold claim unless the packet's cache policy explicitly says
pages were dropped.

A comparison is emitted only when cugeo-raster and a reference implementation
share an explicit `comparison_group`, the exact timing-boundary string, and
passing correctness/fallback evidence. Each comparison shows both absolute
wall times, a plainly worded faster/slower factor, both throughputs, and the
throughput ratio. The same factors appear inside the cugeo-raster matrix cell so
the absolute values and relative result can be read together. Direct
`osgeo.gdal`, Rasterio, and NumPy are standard, separately identified reference
lanes. Rasterio is not used as a synonym for GDAL: it measures Rasterio's
Python-facing path over GDAL, while the direct lane calls GDAL itself.
Correctness-only or differently bounded references remain in raw evidence but
are not shown or compared.

The direct benchmark reports `gdal-direct-python`. The packet normalizer maps
the historical `gdal-python-rasterio` spelling to that identity when reading
retained raw results; it does not rewrite those source artifacts. Native GPU
oracle programs additionally require `gdal-config` and GDAL development
headers; absence of that toolchain marks only the linked native rail untested,
not the direct Python GDAL or separately provisioned Rasterio rails.

Use `--dry-run` to inspect the runner selection without creating a run, and
`--only capabilities,io,layout,affine,reproject,orthorect,temporal,annual` to
select areas. `--features` declares features expected in the loaded artifact;
generation fails if the runtime capability receipt contradicts that request.

The general I/O fixture matrix uses the same external-root policy:

```console
python3 scripts/generate_benchmark_matrix.py --data-root DATA_ROOT --dry-run
python3 scripts/generate_benchmark_matrix.py --data-root DATA_ROOT
```

Its default publication path is a deterministic recipe directory below
`DATA_ROOT/corpus/io`, its default reserve is 1 TiB, and the retained corpus
plus results cap is 400 GiB. `--output` remains available for isolated tests;
an existing target is reused only after exact recipe and file-hash validation.

The independent-stream nvTIFF lane is opt-in because it requires a matching
CUDA/nvTIFF artifact and exact UInt16 C3 inputs. Repeat `--nvtiff-input`, give
the declared dimensions with `--nvtiff-width` and `--nvtiff-height`, and use
`--nvtiff-benchmark-binary` when the runner was built separately. Its GDAL
oracles run before the GPU timing. A missing or busy GPU emits
`unsupported`/`deferred-contended`; forcing the low-level suite with
`--allow-contended` emits `contaminated` even when decoded hashes pass.

The existing Rust qualification harness can be attached to the standard
temporal spine with `--qualification-binary` and, when needed,
`--qualification-library-path`. The orchestrator then runs the isolated
cugeo-raster/NumPy reducer matrix and promotes only the cugeo-raster rows whose output,
validity, status, count, and provenance receipts match.
When the loaded artifact itself reports host orthorectification support, the
same binary also contributes the analytic RPC/DEM host packet. Start the
orchestrator with `CUGEO_RASTER_LIBRARY` and the required loader path so the
capability ledger and qualification packet describe the same feature-enabled
artifact; a differently built binary is never used to upgrade an unsupported
loaded artifact.

## Annual-state workload

Corpus creation is explicit and atomic. A dry run reports the exact recipe,
publication path, and conservative byte estimate:

```console
python3 scripts/generate_annual_state.py --data-root DATA_ROOT \
  --profile standard --geometry aligned --dry-run
python3 scripts/generate_annual_state.py --data-root DATA_ROOT \
  --profile standard --geometry affine --dry-run
```

Actual generation checks that the target is writable, the retained corpus and
results remain below 400 GiB, and at least 1 TiB remains free after the
estimate. It writes into a temporary sibling, validates every TIFF and hash,
then renames the complete recipe into place. An existing directory is reused
only when its manifest and all hashes match; a different or incomplete corpus
is never overwritten.

Pass generated manifests to the orchestrator to run isolated cugeo-raster and
Rasterio/NumPy lanes:

```console
python3 scripts/characterize.py --data-root DATA_ROOT --profile smoke \
  --only annual,capabilities \
  --annual-manifest DATA_ROOT/corpus/state-aligned/RECIPE/manifest.json \
  --annual-manifest DATA_ROOT/corpus/state-affine/RECIPE/manifest.json \
  --extras-path /path/to/benchmark-only/site-packages
```

Both lanes stream one scene tile at a time and hash tile outputs instead of
writing a GeoTIFF. Mosaic, packed validity, status, valid-observation count,
scene ID, acquisition timestamp, and scene ordinal must all agree before any
timing becomes accepted evidence. The affine lane reads planned source ROIs;
the Rasterio comparator uses a matching nearest-neighbor `WarpedVRT`.

To generate missing annual corpora as part of an explicit campaign, add
`--prepare-data`. The 1 TiB reserve remains active unless deliberately changed
with `--minimum-free-bytes`. Because two xlarge stacks would exceed the initial
400 GiB retained-data cap, xlarge preparation also requires an explicit
`--annual-geometry aligned` or `--annual-geometry affine`; it never expands to
both implicitly.

## Safe cleanup

Cleanup first lists one exact subtree and its size. Deletion requires the
printed absolute path verbatim:

```console
python3 scripts/cleanup_characterization.py DATA_ROOT/scratch/RUN \
  --data-root DATA_ROOT
python3 scripts/cleanup_characterization.py DATA_ROOT/scratch/RUN \
  --data-root DATA_ROOT --confirm /absolute/DATA_ROOT/scratch/RUN
```

The cleanup tool accepts only descendants of `corpus`, `results`, or
`scratch`; it refuses the data root itself. Filesystem deletion is not
recoverable.

## Interpretation

- `supported`, `experimental`, and `unsupported` describe the exact loaded
  artifact and contract row.
- `declared`, `fixture-qualified`, `runtime-qualified`,
  `performance-characterized`, and `unmeasured` are independent evidence
  states.
- GDAL, Rasterio, NumPy, tifffile, NPP, and nvTIFF comparator lanes remain
  explicit routes. None is a hidden cugeo-raster fallback.
- Unlike timing boundaries are rejected by the scorecard aggregator. Raw cold
  wall time, warm samples, median, p10/p90, MAD, bytes, memory, stage timing,
  environment, comparison contract, implementation, and route evidence remain
  available in each packet.
- Publish a tracked baseline only after deliberately selecting a stable clean
  run. Ordinary local output stays under the ignored/external data root.

Compare two or more deliberately retained clean captures with:

```console
python3 scripts/compare_characterizations.py RUN_A RUN_B RUN_C \
  --output DATA_ROOT/results/trend.json
```

Only packets with identical fixtures, semantic parameters, routes, timing
boundaries, configurations, Cargo lock/build features, and stable environment
identity are grouped. Dynamic free-space, utilization, clock, and power
observations remain recorded but do not split otherwise identical captures.
The report establishes no regression threshold until at least three compatible
captures exist, and even then reports observed variance without imposing a
development gate.
