<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-raster

Raster I/O and processing on NVIDIA GPUs. cugeo-raster reads and writes
GeoTIFF, COG and JPEG 2000, decodes into NumPy or CuPy arrays, and runs
resampling, reprojection, orthorectification and temporal compositing in
device memory. The Python API follows Rasterio conventions; a Rust core sits
underneath, with a C ABI and a header-only C++20 API.

![cugeo-raster data flow: native planning selects a host or explicit GPU path into caller-owned arrays](docs/assets/cugeo-raster-overview.svg)

cugeo-raster is unreleased. It supports fewer formats and profiles than GDAL
and is not a drop-in Rasterio replacement. Check the
[capability matrix](docs/capabilities.md) for the formats, data types and
layouts each path accepts.

Python imagery uses CHW (`bands, height, width`) and stacked batches use NCHW.
Allocating file reads return CuPy on the current device and stream. On host-only
builds, ordinary `DatasetReader.read()` allocates NumPy when no CUDA context,
stream or device codec is requested. A NumPy `out` selects a supported host
route on all builds. Packing comes from strides, and returned
views may be noncontiguous. See [the array contract](docs/array-contract.md)
for rank, completion, residency and caller non-overlap obligations.

Host TIFF and direct CUDA TIFF/JPEG2000 output accept fractional/clipped windows
and integer boundless nearest reads. Host TIFF converts into any of the six
native destination dtypes; CUDA reads retain source dtype. Fractional/clipped bilinear supports equal-size
and upsampling grids on both axes. The [read reference](docs/python-api.md#bands-windows-output-shape-and-resampling)
describes fills, independent host masks and differences from ordinary RasterIO
filters. `read_masks()` and `dataset_mask()` write separate uint8 arrays.
TIFF host masks accept NumPy output. TIFF nearest CUDA pixels and masks require
`cuda,nvtiff`; supported validity includes nodata, alpha, external byte codecs
and uncompressed internal bits. The `cuda` native feature builds the common
mask kernels; JPEG2000/SAFE nodata masks also require `nvjpeg2k`.
The [JPEG2000 mask reference](docs/python-api.md#jpeg2000-and-safe-masks) describes
native nodata/all-valid device masks and their limits. `masked=True` and
MaskedArray output are unsupported.

## Affine sampling evidence

The [affine compute measurement record](docs/readme-performance.md) identifies
the host and CUDA builds, a UInt16 three-band nearest-sampling workload, and
its exact pixel, status, and validity checks. Its measured boundary covers
sampling compute with reused plans and buffers. It excludes file I/O, decode,
transfers, and end-to-end orthorectification; use the record's machine identity
and protocol when interpreting its results.

## Requirements and installation

cugeo-raster builds from source. The host build needs:

- Linux;
- Python 3.11 or newer, with NumPy 2 or newer and affine 3.0.1 through the
  3.0 release series;
- the local cugeo-proj package, PROJ 9.4 or newer and matching libtiff/database;
- Rust 1.85.1 with Cargo, a C11 compiler (`CC`, default `cc`) and `ar`.

From `cugeo-raster/`, build cugeo-proj from this checkout into the environment
first, then build Raster in the same environment:

```console
uv venv
uv pip install --python .venv/bin/python 'setuptools>=77' wheel 'numpy>=2' 'affine>=3.0.1,<3.1'
uv pip install --python .venv/bin/python --no-deps --no-index --no-build-isolation ../cugeo-proj
uv run ../tools/proj_install.py install .venv/bin/python .
```

The first install provisions the build and runtime requirements of both
packages from your configured index. The second builds the sibling
cugeo-proj, which is not on a package index. `proj_install.py install` checks
that the environment holds cugeo-proj installed from this checkout and
selecting a native library inside it, and only then builds Raster with
`--no-deps --no-index --no-build-isolation`. Raster's build imports cugeo-proj,
so it runs in the environment that holds it, and no step resolves the
`cugeo-proj` name from an index. Without the checkout's cugeo-proj the command
fails before building. Isolated builds are unsupported.
`uv sync` and `uv build` in a checkout resolve cugeo-proj from the sibling path
through `tool.uv.sources`.

This build includes portable TIFF and core SAFE ingestion, plus the optional
Sentinel-2 surface-reflectance processing extension. It enables no CUDA and
uses no GDAL runtime. Select processing independently with
`CUGEO_RASTER_BUILD_EXTENSIONS=all`, `none`, or `sentinel2`; unset selects `all`.
Empty, unknown, duplicate and mixed `all`/`none` lists fail the build. Python
extras install dependencies and do not select processing extensions.

The corresponding Cargo selections are the defaults,
`--no-default-features`, and
`--no-default-features --features extension-sentinel2`. SAFE catalogs,
metadata and groups remain available in every selection. Raw SAFE pixels
require the separately selected JPEG2000 backend and an admitted file profile.
`extensions.sentinel2` reports processing inclusion only.

To package a native library you already built, set
`CUGEO_RASTER_PREBUILT_LIBRARY` to its absolute path and set the same extension
and backend switches used to build it. The builder rejects a native capability
mismatch. See the [processing extension contract](docs/reference/extensions.md)
for installed namespaces, omitted-operation status codes and source archives.

### GPU features

GPU support is compiled in by feature. Each feature needs a compatible NVIDIA
driver and CUDA toolkit, plus the libraries in the table. Install CuPy
separately.

| Feature | Enables | Needs |
| --- | --- | --- |
| `cuda` | CUDA kernels and device operations | CUDA toolkit, runtime and driver |
| `nvjpeg2k` | JPEG 2000 decode and write on the GPU | nvJPEG2000 0.12.0.58 |
| `nvtiff` | TIFF decode and GeoTIFF write on the GPU | nvTIFF 0.9; nvCOMP 6 for Deflate |
| `nvcomp` | Batched Deflate TIFF reads with integrity checks | nvCOMP 6 |
| `nvimagecodec` | nvImageCodec decoder, for comparison | nvImageCodec 0.9.0.20 |
| `orthorect` | RPC orthorectification | cugeo-proj, PROJ and database; CUDA-enabled cugeo-proj for CUDA operations |
| `gds`, `npp`, `rmm` | GPUDirect Storage, NPP and RMM integrations | The matching NVIDIA library |

Select backend features with `CUGEO_RASTER_BUILD_<FEATURE>=1`. For example, to build
with JPEG 2000 decode, point `NVJPEG2K_ROOT` at the `nvidia/nvjpeg2k`
directory of the `nvidia-nvjpeg2k-cu13==0.12.0.58` package:

```console
uv pip install --python .venv/bin/python 'cuda-python>=13' nvidia-nvjpeg2k-cu13==0.12.0.58
NVJPEG2K_ROOT=/path/to/nvidia/nvjpeg2k \
CUGEO_RASTER_BUILD_NVJPEG2K=1 \
uv run ../tools/proj_install.py install .venv/bin/python .
```

For the CuPy GeoTIFF tutorials, build cugeo-raster with nvTIFF as in the CUDA 13
recipe below. It installs the CUDA-enabled cugeo-proj into the Raster environment,
the only cugeo-proj that the build and the runtime use. Do not set
`CUGEO_PROJ_LIBRARY`: the check rejects a library the installed cugeo-proj does
not record.

For allocating TIFF reads on CUDA 13, start with a fresh environment from
`cugeo-raster/`. The cugeo-proj `cu13` extra supplies a matching CuPy allocator.
CUDA Raster requires cugeo-proj's CUDA native payload. Install the codec
dependencies before building Raster so their headers and libraries are available:

```console
uv venv .venv-cuda
uv pip install --python .venv-cuda/bin/python 'setuptools>=77' wheel 'affine>=3.0.1,<3.1'
CUGEO_PROJ_BUILD_CUDA=1 CUGEO_PROJ_CUDA_MAJOR=13 \
  uv pip install --python .venv-cuda/bin/python --no-build-isolation '../cugeo-proj[cu13]'
uv pip install --python .venv-cuda/bin/python 'cuda-python>=13' \
  nvidia-nvtiff-cu13==0.9.0.86 nvidia-libnvcomp-cu13==6.0.0.12
export NVTIFF_ROOT=$(.venv-cuda/bin/python -c 'from importlib.metadata import distribution; print(distribution("nvidia-nvtiff-cu13").locate_file("nvidia/nvtiff"))')
uv run ../tools/proj_install.py check .venv-cuda/bin/python
CUGEO_RASTER_BUILD_CUDA=1 CUGEO_RASTER_BUILD_NVTIFF=1 \
  uv build --python .venv-cuda/bin/python --wheel --no-build-isolation --out-dir dist-cuda
uv pip install --python .venv-cuda/bin/python --no-deps --no-index dist-cuda/*.whl
```

Set `CUDA_HOME` and `CUDACXX` when the CUDA 13 toolkit is outside the default
compiler search path. The `cuda,nvtiff` Python extras supply dependencies;
the explicit `CUGEO_RASTER_BUILD_*` switches compile native support.
`reader.read()` without `out` allocates CuPy output. Inspect capabilities and
check the input profile before reading your file.

The on-demand installation check builds this route from a clean committed
source archive and compares allocating GPU reads with the pinned GDAL TIFF
oracle. From `cugeo-raster/`, use a fresh evidence directory. The check acquires
repository GPU admission for its installed-device reads:

```console
tools/test-wheel.sh --cuda /tmp/raster-cuda-install-evidence
```

The check retains its fresh environment, wheel, source revision and archive
hash, native library hashes, dependency versions, commands, logs and complete
pixel-window receipts. It requires network access or cached dependencies and
fixture data. Missing inputs or failed comparisons fail the check. This
qualifies the local source installation and TIFF read; it establishes no
portable wheel or package-index release.

Check which features the installed library was built with:

```python
import cugeo.raster

print(cugeo.raster.diagnostics.capabilities())
```

The capability dictionary reports compiled backend flags, including `nvjpeg2k`
and `nvcomp`, and processing inclusion through `extensions.sentinel2`. Build
inclusion does not establish runtime readiness or file-profile qualification.

The [installation guide](docs/how-to/install.md) covers prebuilt libraries,
package conflicts and missing-feature errors. The
[production build contract](config/production-build.txt) lists every build
switch and the default CUDA architectures. To consume the library from CMake,
follow the [C++20 API guide](docs/cpp-api.md).

## Read a raster

Open a file, then read a window into a NumPy array. Band indexes start at one,
and imagery uses `(bands, rows, columns)` axes. Supply NumPy output for a host
read; allocating reads return CuPy on the current device and stream:

```python
import numpy as np
import cugeo.raster
from cugeo.raster.windows import Window

with cugeo.raster.open("tests/data/portable_tiff/lzw_strip_little_p1.tif") as src:
    print(src.width, src.height, src.count)   # 19 17 3
    pixels = np.empty((src.count, 2, 3), dtype=src.dtypes[0])
    src.read(window=Window(2, 4, 3, 2), out=pixels)

print(pixels.shape)  # (3, 2, 3)
```

To decode on the GPU, pass a CuPy array as `out`. This JPEG 2000 read needs
the `nvjpeg2k` feature:

```python
import cupy as cp
import cugeo.raster

with cugeo.raster.open("image.jp2") as src:
    out = cp.empty((src.height, src.width, src.count), dtype=src.dtypes[0]).transpose(2, 0, 1)
    src.read(out=out)
```

cugeo-raster writes into the array you pass and returns it. It rejects an
output whose shape, strides or dtype it cannot write; it does not copy into a
new array. A GPU read never falls back to decoding on the CPU. The
[read guide](docs/how-to/read.md) covers TIFF on the GPU, streams and
batched chip reads.

## Write GeoTIFF, COG and JPEG 2000

Describe the file with a `RasterWriteProfile`, then pass the array:

```python
import numpy as np
import cugeo.raster

image = np.zeros((3, 512, 512), dtype=np.uint16)

profile = cugeo.raster.RasterWriteProfile(
    driver="COG",
    width=512, height=512, count=3, dtype="uint16",
    transform=cugeo.raster.transform.from_origin(500000, 4200000, 10, 10),
    crs=cugeo.raster.CRS.from_epsg(32631),
    pixel_interpretation="area",
    nodata=0,
    colorinterp=("red", "green", "blue"),
    compression="lzw",
    block_shape=(256, 256),
    overview_factors=(2, 4),
    overview_resampling=cugeo.raster.enums.Resampling.nearest,
)
with cugeo.raster.open("result.tif", "w", profile=profile) as dst:
    dst.write(image)
assert dst.receipt.reopened and dst.receipt.atomically_published
```

The writer rejects a profile it cannot write in full. It never drops a field.
[Raster writing](docs/raster-writing.md) lists the supported data types,
compressions and metadata.

## Orthorectify an RPC image

`cugeo.raster.orthorectify` maps an image with RPC00B metadata onto a
destination grid, using a DEM for terrain heights. CUDA execution needs the
`cuda` and `orthorect` features and the CUDA-enabled cugeo-proj installed in the
Raster environment, as in the CUDA 13 recipe above. In that environment:

```console
CUGEO_RASTER_BUILD_CUDA=1 \
CUGEO_RASTER_BUILD_ORTHORECT=1 \
uv run ../tools/proj_install.py install .venv-cuda/bin/python .
```

This example uses the DEM's grid as the destination grid:

```python
import cupy as cp
import cugeo.raster

with (
    cugeo.raster.open("rpc-image.tif") as image,
    cugeo.raster.open("dem.tif") as dem,
    cp.cuda.Stream(non_blocking=True) as stream,
):
    georeference = dem.metadata.georeference
    if georeference.transform is None or georeference.crs is None:
        raise ValueError("the DEM must define its grid and CRS")

    # Align the orthorectified image to the DEM's stored grid.
    out = cp.empty((dem.height, dem.width), dtype=image.metadata.images[0].dtype.value)
    result = cugeo.raster.orthorectify(
        image,
        dem,
        out=out,
        destination_transform=georeference.transform,
        destination_crs=georeference.crs,
        terrain_vertical_reference="wgs84_ellipsoid",
        stream=stream,
        memory_budget_bytes=512 * 1024 * 1024,
        return_receipt=True,
    )

assert result.data is out
assert result.receipt.fallback is False
print(result.receipt.route, result.receipt.host_to_device_bytes)
```

The image must be an uncompressed UInt16, single-band TIFF with RPC00B
metadata. The single-band DEM must be an uncompressed TIFF with an affine
transform and interpretable CRS. The required `terrain_vertical_reference` argument
declares its heights; cugeo-raster does not infer a vertical datum. This example
uses WGS84 ellipsoidal heights. For NAVD88 DEMs, declare the compound CRS and a
PROJ grid directory instead; the
[NAVD88 example](examples/orthorectify_navd88.py) converts each sampled point
through GEOID18 and the NAD83(2011) -> WGS84 frame change with cugeo-proj. The current file workflow decodes bounded image and terrain ROIs
with native TIFF on the host, transfers them explicitly to the device, and runs cugeo-proj-backed geometry plus cugeo-raster sampling on CUDA. The
receipt exposes that staging; neither GDAL nor Rasterio is used as a fallback.

To propose a north-up grid from the RPC model instead of using the DEM's, call
`cugeo.raster.plan_rpc_grid`. The [Python API guide](docs/python-api.md)
covers reusable plans and asynchronous execution.

RPC metadata is available as detached `dataset.rpcs` values and through
`tags(ns="RPC")`. Use `transform.RPCTransformer` for repeated point transforms,
or select `TransformMethod.rpcs` in dataset coordinate helpers. The
[coordinate reference](docs/python-api.md#dataset-coordinates) describes DEM
snapshots, bounded one-shot reads and pixel conventions. For image-plane
corrections and explicit covariance/LE90/CE90 estimates, see the
[RPC correction and uncertainty contract](docs/rpc-contract.md#image-plane-correction-and-uncertainty).

## Execution receipts

Pass `return_receipt=True` to a read or an operation to get a receipt along
with the result. A writer exposes `receipt` after successful close. A receipt
reports the backend that ran, host-device copies, allocations and
synchronization. Use it to confirm
that data stayed on the GPU.

## Documentation

- [Read a file](docs/tutorials/first-read.md): open a GeoTIFF and read its pixels into CuPy.
- [Reproject an image](docs/tutorials/reproject.md): find longitude and latitude and change the pixel grid.
- [Calculate statistics over valid pixels](docs/tutorials/valid-pixels.md): use validity masks in CuPy calculations.
- [Write a file](docs/tutorials/write-file.md): create synthetic GPU data and save a GeoTIFF.
- [Rasterio compatibility](docs/explanation/rasterio-compatibility.md)
- [Python API](docs/python-api.md)
- [C++20 API](docs/cpp-api.md) and [C ABI](docs/api-contract.md)
- [Capability matrix](docs/capabilities.md)
- [Memory layouts](docs/memory-layout.md): BIP, BIL, BSQ and strides.
- [Architecture](docs/architecture.md)
- [Compose a processing extension](docs/how-to/author-extension.md): use installed public raster operations from Rust, C++ and Python.
- [Development checks](docs/development.md)

## Development checks

Follow [Run the development checks](docs/development.md) for host, packaging,
GPU and sanitizer commands, prerequisites and CI coverage.

## Contributing

cuGeo does not accept external code contributions. There is no contributor
sign-off requirement. Ideas, bug reports and feature requests are welcome as
issues in this repository's issue tracker; the maintainers implement the
changes.

## License

Apache-2.0. See the [third-party notices](THIRD_PARTY_NOTICES.md) for bundled
and optional dependencies.
