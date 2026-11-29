<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Velox and cuDF patches

[`manifest.json`](manifest.json) pins the Velox commit, the order of the Velox
patches, the cuDF base (commit, cugeo-geometry-cudf base patch ids and the base source
inventory hash) and the order of the cuDF patches, each with its SHA-256.
[`tools/prepare-velox.py`](../tools/prepare-velox.py) applies both series from
it and refuses a missing, unlisted or changed patch:

```bash
uv run python backends/velox/tools/prepare-velox.py velox --source <velox-clone> --output <new-dir>
uv run python backends/velox/tools/prepare-velox.py cudf --source <cudf-base-tree>
uv run python backends/velox/tools/prepare-velox.py refresh
uv run python backends/velox/tools/prepare-velox.py verify
uv run python backends/velox/tools/prepare-velox.py check --velox-source <dir> --cudf-identity <file>
```

`velox` writes `<new-dir>.identity.json` with the commit, the patch hashes and
the patched tree's inventory digest; `cudf` writes
`<cudf-base-tree>.identity.json` with the base and the patch hashes. `check`
compares either or both with this manifest and with the snapshot's current
files; the adapter's configure runs it, so a snapshot or a cuDF closure from
another manifest, or a snapshot edited after it was prepared, stops the
configure.
After adding a listed patch or changing one, `refresh` recomputes the SHA-256
entries of all listed patches. Review the manifest diff, then run `verify`.

The cuDF base tree is cuDF at the manifest's commit with `base_patch_ids`
applied, as in the
[patched libcudf build](../../cudf/patches/build-patched-libcudf.md#3-apply-the-seven-patches). No Velox patch
has been filed upstream. The first five cuDF defect reports are drafted and
not yet filed; the concatenate and scalar replacement defect reports are not drafted.

| Patch | Upstream defect | Upstream | Removal condition |
| --- | --- | --- | --- |
| `velox-minimal-build` | Velox builds `exec/rpc` without FBThrift, `velox_process` misses its xsimd link, and `Findre2` links `RE2_LDFLAGS`, which drops the private prefix's library paths. | not filed | Velox guards `rpc` by `VELOX_NEEDS_FBTHRIFT`, links xsimd and uses `RE2_LINK_LIBRARIES`. |
| `velox-cudf-minimal-build` | `velox_cudf_exec` links `velox_test_util`, a test library, into production. | not filed | The link is dropped upstream. |
| `velox-rmm-default-stream` | `CudfVector` compares against `rmm::cuda_stream_default`, which the pinned RMM does not declare transitively. | not filed | The pinned Velox includes the null-handle comparison from its later RMM update. |
| `velox-cudf-bridge-scope` | `CudfNestedLoopJoinBridgeTranslator::toJoinBridge` returns a nested-loop bridge for every plan node, capturing cuGeo's spatial join bridge. | not filed | The translator returns `nullptr` for nodes other than `NestedLoopJoinNode`. |
| `velox-cudf-worker-device-check` | `ensureCudaContextForThread` writes the registration device from every worker thread, a data race. | not filed | Workers compare their device with the recorded one instead of writing it. |
| `velox-cudf-resource-restoration` | Registration discards the owning prior per-device RMM resource and leaves its current-resource pool installed during unregistration. | not filed | Velox retains the setter's returned owner and installation device, restores that entry on unregister or a post-install registration failure, and drops its resource copies on that device. |
| `velox-arrow-package-registry` | Velox's Arrow `ExternalProject` configures independently and can find RapidJSON through a foreign CMake user package registry entry. | not filed | Velox forwards user registry controls to Arrow's configure. |
| `cudf-26.12-arrow-mask-initialization` | Memory safety. Arrow host import of a slice copies `ceil((offset % 8 + length) / 8)` bytes into `num_bitmask_words(length)` words (BOOL8 data) or `bitmask_allocation_size_bytes(length)` bytes (validity), so the copy overruns whenever the first exceeds the second, as for BOOL8 length 32 offset 1 or validity length 510 offset 3. The copy fails with `cudaErrorInvalidValue` on an exact-size allocation and writes past the end of a pooled one; the shift and null-count kernels read the unwritten word tail. | draft: pending filing | Remove when the cuDF minimum includes the fix PR (draft: pending filing). |
| `cudf-26.12-mask-copy-padding` | Initcheck cleanliness. `copy_bitmask` copies the whole padded allocation, reading padding no producer wrote, and leaves its own padding unwritten on offset copies; the BOOL8 Arrow export copies the padded size of `bools_to_mask`. cuDF leaves mask padding unspecified, so no value a caller relies on changes. | draft: pending filing | Remove when the cuDF minimum includes the fix PR (draft: pending filing). |
| `cudf-26.12-parquet-scan-initialization` | Initcheck cleanliness. The Parquet page-count exclusive scan reads one terminal input that `reduce_by_key` never writes and no output depends on. | draft: pending filing | Remove when the cuDF minimum includes the fix PR (draft: pending filing). |
| `cudf-26.12-parquet-page-descriptor-initialization` | Initcheck cleanliness. `sort_pages` gathers page descriptors member by member, so their padding is unwritten when the descriptors are copied to the host. rapidsai/cudf#22957 (in 26.08.00) zeroes the source descriptors, not the gathered ones. | draft: pending filing | Remove when the cuDF minimum includes the fix PR (draft: pending filing). |
| `cudf-26.12-arrow-null-payload-export` | Initcheck cleanliness and hardening. `to_arrow_host` copies the unwritten payload under NULL rows to the host; Arrow leaves that payload unspecified. The patch exports `T{}` there. | draft: pending filing | Remove when the cuDF minimum includes the fix PR (draft: pending filing). |
| `cudf-26.12-mask-host-pointer-upload` | Sanitizer and lifetime workaround, no cuDF defect found. The upload of the host mask-pointer array goes through `cudaMemcpyBatchAsync`, whose writes Compute Sanitizer before 2026.3 does not record and 2026.3 intermittently does not record, and whose source read is deferred to stream order. | none filed; related rapidsai/cudf#23517 (open) | Remove when every initcheck validation runs Compute Sanitizer 2026.3 or later, and rapidsai/cudf#23517 (late host-source reads on GH200 and GB300) is fixed in the pinned cuDF or a GB300 run of the adapter checks without the patch is clean. |
| `cudf-26.12-arrow-string-host-upload` | As `cudf-26.12-mask-host-pointer-upload`, for the Arrow string character upload. | none filed; related rapidsai/cudf#23517 (open) | As `cudf-26.12-mask-host-pointer-upload`. |
| `cudf-26.12-typed-host-upload-direction` | As `cudf-26.12-mask-host-pointer-upload`, for every `cuda_memcpy_async` from a typed host span; on GH200 and GB300 it probably also masks the rapidsai/cudf#23517 reads of host vectors their callers have already destroyed. For pinned spans it replaces cuDF's small-copy kernel with `cudaMemcpyAsync`, a performance change. | none filed; related rapidsai/cudf#23517 (open) | As `cudf-26.12-mask-host-pointer-upload`, and the small-copy kernel change for pinned spans is acknowledged in the removal. |
| `cudf-26.12-arrow-host-upload-direction` | As `cudf-26.12-mask-host-pointer-upload`, for Arrow host mask and fixed-width uploads. | none filed; related rapidsai/cudf#23517 (open) | As `cudf-26.12-mask-host-pointer-upload`. |
| `cudf-26.12-concatenate-null-payload-load` | Initcheck cleanliness. `fused_concatenate_kernel` reads unspecified payloads under NULL rows before checking validity. The patch checks validity first, skips invalid payload loads and reuses the validity bit for its ballot and count. Valid values, row order, NULL flags and duplicates are preserved; the invalid output receives `T{}` without imposing a producer initialization requirement. | not drafted | Remove when the cuDF minimum includes the fix and [`cugeo_geometry_cudf_libcudf_defect_concatenate-null-payload`](../../cudf/tests/libcudf_defect_reproducers.sanitizer.cmake) detects its absence without this patch. |
| `cudf-26.12-strict-and-null-payload-load` | Initcheck cleanliness. The compiled strict `LOGICAL_AND` consumer loads operand payloads before consulting its precomputed output validity. The patch skips invalid output rows before either operand accessor, in both common-type and mixed-type dispatch, for column/column and both scalar/column directions. Valid-row conversions and the distinct null-dependent/Kleene operators retain their existing behavior; NULL payload storage remains unspecified. | not drafted | Remove when the pinned cuDF includes validity-before-load handling for strict AND and the Boolean cases in [`cugeo_geometry_velox_cudf_functions`](../examples/cudf_functions.cpp) pass initcheck without this patch. |
| `cudf-26.12-scalar-replace-null-payload-load` | Scalar `replace_nulls` receives fixed-width input payloads by value before consulting validity. The patch passes row indices through the existing transform and loads input only for valid rows. Valid values, scalar replacement, sliced offsets, NULL replacement, empty inputs and stream/resource ownership retain their contracts; NULL payload storage remains unspecified. | not drafted | Remove when the cuDF minimum includes validity-before-load scalar replacement and [`cugeo_geometry_cudf_libcudf_defect_scalar-replace-null-payload`](../../cudf/tests/libcudf_defect_reproducers.sanitizer.cmake) detects its absence without this patch. |

The first five `cudf-26.12-*` rows describe code present in cuDF 26.08.00,
26.10.00 and main at `4f4de11b87d5`. cugeo-geometry-velox accepts cuDF 26.08 and later
(`backends/velox/CMakeLists.txt`), so those five patches cannot be
removed. The concatenate patch corrects validity/load ordering in the
pinned cuDF source.

The cugeo-geometry-cudf ctests `cugeo_geometry_cudf_libcudf_defect_<defect>`
(`backends/cudf/tests/libcudf_defect_reproducers.cpp` driven by
`libcudf_defect_check.py`) check the defects below against the libcudf the
merge gate links, which carries none of this series:

| Entry | Patch | Observed by |
| --- | --- | --- |
| `arrow-slice-bounds` | `arrow-mask-initialization` | an import that writes into a guard past its allocation or fails with a CUDA error |
| `copy-bitmask` | `mask-copy-padding` | initcheck Host API reports under `copy_bitmask` or `to_arrow_host` |
| `to-arrow-host-null-payload` | `arrow-null-payload-export` | initcheck Host API reports under `to_arrow_host` |
| `parquet-page-count-scan` | `parquet-scan-initialization` | initcheck kernel reports under `decode_page_headers_impl` |
| `parquet-page-descriptor` | `parquet-page-descriptor-initialization` | initcheck Host API reports on the page descriptor copies |
| `concatenate-null-payload` | `concatenate-null-payload-load` | initcheck kernel reports under `fused_concatenate_kernel` |
| `scalar-replace-null-payload` | `scalar-replace-null-payload-load` | initcheck kernel reports in the transform using `replace_nulls_functor` |

An entry passes while the defect is present. It fails with "libcudf no longer
shows" once the linked libcudf fixes it, which is the signal to remove the
patch when the cuDF minimum includes the fix. A libcudf built with this
series lists the defects in `CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS`, and the
entries then expect them absent. An entry also fails, with "no observation",
when it cannot decide: the initcheck entries need a compute-sanitizer of
2026.3 or newer (`CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER`), the binary must complete
its own case, and every initcheck report must be counted in the summary and
attributed to the case. Initcheck runs under
`backends/cuda/cmake/run_compute_sanitizer.sh`, so a run that failed
to attach to the device runs once more and only the repeat is graded; two
such runs are no observation. On a GB300 (sm_103) initcheck records none
of the page-offset scan's writes, reports every read of its output under
`get_page_span_by_column`, and reports none of the scan's reads of its
input; the check attributes those reports to initcheck, and
`parquet-page-count-scan` exits 77 (skipped) when they appear without one
of its own reports. The entries run on libcudf's default stream,
where libcudf copies through `cudaMemcpyAsync`; on another stream initcheck
2026.3 intermittently reports reads after `cudaMemcpyBatchAsync` copies. The
four upload patches have no entry: they change no libcudf result, and their
lifetime effect needs a GH200 or GB300.

`velox_arrow_bitmap_contract` and `velox_cudf_file_composition` validate the
Arrow and Parquet patches through the adapter under Compute Sanitizer
initcheck. Compute Sanitizer before 2026.3 does not track initialization by
CUDA batched copies and reports reads after such copies as uninitialized
([release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html));
2026.3 does so intermittently.
