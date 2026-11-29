<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# libcudf defect contracts

These contracts explain dependency defects that affect builders and embedders.
The [patch inventory](../../../backends/cudf/patches/README.md) owns
patch selection and removal conditions. The files here describe the failure
mechanisms and link standalone reproducers; they do not qualify a dependency
build.

- [Streaming groupby descriptor ownership](streaming-groupby-descriptor-ownership.md)
- [Minmax allocation-failure cleanup](minmax-allocation-failure-cleanup.md)
- [Pinned-host pool lifetime](pinned-host-pool-process-lifetime.md)
- [Validity-mask copy padding](validity-mask-copy-initcheck.md)
- [Arrow BOOL temporary resource](arrow-bool-temporary-resource-routing.md)
- [Binary equality resource and validity constraints](binary-equality-resource-routing.md)
