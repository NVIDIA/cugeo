<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native package helpers

These modules serve the cugeo-geometry-cuda SDK test tree and package and native
dependency manifests. The table names what reaches
each module from outside this directory:

| Module | Reached from |
| --- | --- |
| `native_suite.py` | `tools/test_membership.py preflight`, which applies its command-form refusals (`native_suite.tree_problems`) to the SDK tree's ctest listing |
| `source_inventory.py` | `backends/cudf/CMakeLists.txt`, `backends/cudf/tools/generate_phase0_manifest.py`, `backends/velox/tools/prepare-velox.py` and `record-closure.py` |
| `source_closure_identity.py` | cugeo-geometry-cudf's public-DSO evidence tool; it reads canonical source/build metadata and derives evidence schema identities |
| `prebuilt_package_manifest.py` | `tools/build_native.sh` and `backends/cudf/cmake/VerifyNativeDependencies.cmake` |
| `prepare_native_dev_manifest.py` | the retained-closure workflow of [backends/cudf/README.md](../../backends/cudf/README.md) |

The helper tests are in `tests/qualification/` and run in the
`python-qualification` suite.

Evidence outputs carry a content-derived `schema` identity. The identity hashes the sorted owning writer/reader source
paths and the SHA-256 of each definition after CRLF-to-LF normalization, framed
as `cugeo/evidence-schema\n` followed by `file=<path>:<sha256>\n` records.
Readers reject a missing or different identity before comparing result fields.
Build metadata carries the SHA-256 of its owning
`cmake/build-identity.json.in` template.

The tracked classification, proximity and row fixtures are historical fixtures: the
pinned PostGIS's answers, stored as a binary and a JSON receipt each, sealed by
the receipt's manifest fields (see [`tools/oracle_manifest.py`](../oracle_manifest.py)).
Native readers check a fixture's kind and 32-byte schema digest before reading
counts; the digest binds the sorted source definitions in
`backends/cuda/tests/classification/*.sources`. They accept a
historical fixture only after comparing its entire bytes with the independently
pinned fixture in
[the frozen inventory](../../backends/cuda/tests/classification/frozen-captures.json),
which records the receipt and binary hashes and the canonical corpus digest of
each.
