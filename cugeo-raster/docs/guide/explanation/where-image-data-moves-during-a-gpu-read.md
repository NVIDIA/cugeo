---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Where image data moves during a GPU read

A device array’s address tells you where the final samples reside. To account for a transfer, trace the stage that produced those samples: the same device destination can be reached by different routes.

## Where did decoding happen?

In a host-decoded read, data follows this path.

```{code-block} text
:class: docs-illustrative-diagram-of-data-movement

file bytes → host decoder → decoded samples copied to the device array
```

A prepared device reader checks the policy, request, and destination before submission. The result or receipt identifies the route and completion. A build flag alone does not establish that a particular request was eligible for that route.

## What changes when the tile is compressed?

Keep the device destination fixed and compare two TIFF tiles.

- On Linux with GDS enabled, an uncompressed tile can qualify for direct storage access when its sample type, layout, extent, and alignment meet the tile contract.
- Changing only the compression rules out that direct storage route. Prepared nvTIFF has its own admission checks.

A declined GDS request establishes the refusal. Evidence of a subsequent read is needed to identify any route that served it. To check your tile against the detailed profiles, see [Input formats and execution routes](../../capabilities.html).

## What can call count and completion tell me?

An ordered batch can cross the native boundary once, while its decode and copy history still depends on the route.

Submission timing matters for the destination. A GDS failure after submission can leave it modified. Discard or reinitialize it before use.
