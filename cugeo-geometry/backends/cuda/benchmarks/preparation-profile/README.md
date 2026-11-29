<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Packed-XY import header

`packed_xy_import.hpp` is the source of the packed-XY transform experiment: a
scoped pack of the XY slots of a prepared index, in a full pageable mode and a
two-buffer pinned mode, with a rebuilt four-slot control. It is not built,
included or run from this tree.

`../preparation-metadata-overlap/analyze.py` copies it into the evidence bundle
as `packing-import.hpp`, and
`../preparation-metadata-overlap/remaining-opportunities.md` lists it as a
source.
