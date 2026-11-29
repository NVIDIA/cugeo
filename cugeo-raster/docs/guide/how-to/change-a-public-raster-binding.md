---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Change a public Raster binding

A binding change is complete when a consumer can find the intended declaration and use its contract through the public interface.

## Trace the changed declaration

| Surface | Change and check |
| --- | --- |
| Python | Update the canonical declaration, the intended root export or friendly alias, and the literal export sets. Check that both spellings resolve to the same object. Refresh the affected inventory from those sets, then verify operation admission separately. |
| Rust | Check that a root re-export such as `Dataset` or `Window` resolves to its module type. Exercise the changed public interface through that re-export. |
| C | Update the public header and the affected mirror entry. Compile the C consumer and exercise the changed layout. |
| C++ | Compile the installed-header consumer against the affected facade type or ownership interface. |

The {repo}`public API inventory <cugeo-raster/tests/api/README.md>` describes the inventory checks. The {repo}`ABI checks <cugeo-raster/tests/abi/README.md>` and {repo}`mirror entries <cugeo-raster/tests/abi/mirrors.json>` identify the C boundary to update.

## Check the field the consumer reads

A struct can retain its name while a field moves, so a comparison of name sets can still pass. Make the layout probe check the changed field’s layout as well as the struct’s presence, and exercise that field through the compiled consumer.

A change to ownership or to destination state after failure needs a direct behavioral check. Arrange the relevant lifetime or failure, then verify the state observed by the consumer.
