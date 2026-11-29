---
name: cugeo-raster-issue-writing
description: cugeo-raster's extension of cugeo-issue-writing - its area labels and the paths each one owns. Load together with cugeo-issue-writing before writing, splitting, relabeling or triaging a cugeo-raster issue, and when one arrives as your implementation brief.
---

# cuGeo raster issue writing

This skill extends [cugeo-issue-writing](../../../../.agents/skills/cugeo-issue-writing/SKILL.md),
whose sections, rules, lifecycle, labels and tiers apply unchanged. A
cugeo-raster issue carries `lib::raster`. Evidence and Read first paths
start at the repository root, so they begin with `cugeo-raster/`.

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

## Area labels

An issue carries the area of every path its change touches. Paths are
relative to `cugeo-raster/`; where two rows match a path, the more specific
one wins. A change that adds declarations to `include/cugeo/raster/raster.h`
carries its domain's area and `area:raster-runtime`.

| Label | Paths |
| --- | --- |
| `area:raster-codecs` | `src/nvtiff/`, `src/nvimagecodec/`, `src/nvcomp_deflate/`, `src/jpeg2000*`, `src/nvjpeg2k*`, `src/codec_compute_qualification.rs`, `src/decode_affine_benchmark.rs`, `src/ffi/codecs/`, `kernels/io/`, `include/cugeo/raster/jpeg2000.hpp` |
| `area:raster-io` | `src/io.rs`, `src/tiff/`, `src/read_batch/`, `src/device_read/`, `src/window.rs`, `src/band_selection.rs`, `src/ffi/io/`, `src/ffi/codecs/device_read.rs`, `kernels/io/cufile*`, `include/cugeo/raster/{io,dataset,read}.hpp` |
| `area:raster-sentinel2` | `src/sentinel2.rs`, `src/ffi/sentinel2.rs`, `cugeo/raster/io/sentinel2.py` |
| `area:raster-processing` | `src/warp.rs`, `src/cugeo_proj.rs`, `src/ortho*`, `src/composite*`, `src/reducer/`, `src/scene.rs`, `src/sensor.rs`, `src/rpc.rs`, `src/terrain.rs`, `src/sample_minimum_cuda.rs`, `src/pipeline.rs`; `src/ffi/{warp,warp_host,reproject,ortho,composite,composite_receipt,sample_minimum}.rs`; `kernels/cuda/{warp,orthorectify,composite*,sample_minimum,npp}.*`; `include/cugeo/raster/{warp,ortho,composite}.hpp`, `include/cugeo/raster/{orthorect_cuda,composite_cuda,sample_minimum_cuda}.h`; `experiments/` |
| `area:raster-runtime` | `src/{lib,error,raster,memory,memory_resource,scheduler,runtime_facts,diagnostics,layout_copy,layout_cuda}.rs`, `src/layout_copy/`, `src/cuda/`; `src/ffi/{mod,common,descriptors,capabilities}.rs`, `src/ffi/{memory,layout,tests}/`; `kernels/cuda/{layout,memory_resource,rmm_adapter}.cu`; `include/cugeo/raster/{raster.h,raster.hpp,buffers.hpp,cuda.h,cuda.hpp,cuda_driver.hpp,error.hpp,memory.hpp,layout_cuda_internal.h,detail/}`; the build: `build.rs`, `build_support/`, `config/`, `CMakeLists.txt`, `cmake/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` |
| `area:raster-python` | `cugeo/raster/`, `python_tests/`, `pyproject.toml`, `setup.py`, `MANIFEST.in`, `examples/product/` |
| `area:tools` | `tests/`, `tools/`, `scripts/`, `benchmarks/` |
| `area:docs-site` | `docs/`, `README.md`, `examples/` |
