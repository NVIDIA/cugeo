<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Writer mask qualification

The Rust helper/source tests and public host tests are merge tier. CUDA tests
are on demand through GPU admission. Public tests write through the native
Session and compare pixels and validity separately with independent input
models, GDAL 3.8.4 and Rasterio 1.4.4. Native reader checks supply NumPy output.

From `cugeo-raster/`, set `CUGEO_RASTER_LIBRARY` and `CUGEO_PROJ_LIBRARY` to
matching builds. Set `CUGEO_GDAL_REFERENCE_PYTHON` to the pinned GDAL interpreter,
`CUGEO_RASTER_RASTERIO_PYTHON` to the separate pinned Rasterio interpreter and
`CUGEO_RASTER_NATIVE_PYTHON` to an existing NumPy interpreter. Run host cases:

```bash
bash tests/writer_masks/run_public_host.sh
```

For public CUDA cases, also set `CUGEO_RASTER_PUBLIC_MASK_PYTHON` to an existing
CuPy interpreter. Set `CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER` to an output
`.so` path and build the real allocation/dependency observer:

```bash
c++ -std=c++20 -Wall -Wextra -Werror -shared -fPIC -pthread \
  -I"$CUDA_HOME/include" tests/writer_masks/workspace_observer.cpp \
  -L"$CUDA_HOME/lib64" -lcudart -ldl \
  -o "$CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER"
uv run --no-project python ../cugeo-geometry/tools/gpu_run --timeout 300 -- \
  bash tests/writer_masks/run_public_gpu.sh
```

The runner checks Python and native library origins before test bodies. The
observer gates real producer or encoded-download work with CUDA host callbacks.
A caller event join releases producer work. For the completion event recorded
after the gated copy, the first query returns its genuine pending status before
releasing the gate. Waiting on that event or its consumer stream also releases
it; unrelated event waits do not. This makes missing-dependency controls independent of timing and sleeps. Boolean fill
operations run before a callback holds their stream. The callbacks change
only the test schedule; production packing and completion remain native.

For private/native CUDA cases, `run_gpu.sh` additionally requires a matching
`CUGEO_RASTER_WRITER_MASKS_TEST_BINARY` and the existing shared
`CUGEO_RASTER_MASK_WAIT_OBSERVER`. It retains every helper case. Invoke it through
the same GPU admission command. `CUGEO_RASTER_WRITER_MASKS_SANITIZER=memcheck` or
`initcheck` enables the corresponding sanitizer in either CUDA runner. Missing
hardware, dependencies or codecs are incomplete qualification, never success.
