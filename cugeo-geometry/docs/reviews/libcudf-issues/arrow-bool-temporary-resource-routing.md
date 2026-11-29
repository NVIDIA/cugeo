<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Arrow BOOL temporary resource routing

`cudf::to_arrow_device(table_view, stream, mr)` packs libcudf's byte-per-value
`BOOL8` into an Arrow bitmap. In libcudf 26.08.00 commit
`ff5b362d7c06ae5837fd7a7337e2ae20895f324d`, `bools_to_mask` calls `valid_if`,
whose returned bitmap uses `mr` but whose count scalar uses the current resource.
The 26.12 patch preimage has separate output and temporary resources; implicit
conversion from one resource selects the current resource for temporaries.

An explicit output resource alone therefore cannot account for or cap this
conversion's temporary allocation. Replacing the process-current resource is
unsuitable for concurrent independently managed clients. The
[patch inventory](../../../backends/cudf/patches/README.md) identifies
the correction, which routes the counter through the export resource as well.

For this patched libcudf conversion, the peak device reservation for `N`
nonempty Boolean output occurrences is the retained packed bitmap total plus
one temporally reused scalar:

```text
N * bitmask_allocation_size_bytes(rows) + sizeof(cudf::size_type)
```

Zero-row columns allocate nothing. This bound describes the named conversion,
not the complete backend export. The current
[native Arrow export](../../../backends/cudf/src/native_arrow_export.cpp)
admits nonempty BOOL in stock mode, where current-resource temporaries are
already permitted. Strict routing requires the authorized BOOL patch digest;
otherwise export refuses before conversion. The
[interop boundary](../../../backends/cudf/src/native_arrow_interop.cpp)
calls libcudf’s conversion.
Patch presence alone establishes neither export lifetime safety nor concurrent
resource isolation.
