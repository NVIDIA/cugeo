---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Write georeferenced point tiles to OpenUSD

Build the optional adapter separately with CMake 3.24 or later, using the pinned USD Exchange and OpenUSD dependencies. Set `CUGEO_PROJ_USD_ENABLE_CUDA` for device inputs. The dependency lock and build procedure are in {repo}`docs/usd-adapter.md`.

Choose the exporter path for your source coordinates: use the linear path for a plan with a linear projected target, or the geocentric path for a supported geodetic-to-geocentric plan. Set the invalid-row policy before interpreting accepted counts. Keep device storage live through the exporter’s use.

## Check two tiles in a shared local frame

Use the geocentric path with a WGS84 geodetic anchor and ellipsoidal heights. Set the shared origin to longitude 0°, latitude 0°, ellipsoidal height 0 m. Export the following one-point tiles with matching origin and height policies.

| Tile | Longitude | Latitude | Ellipsoidal height |
| --- | --- | --- | --- |
| First | 0° | 0° | 0 m |
| Second | 0° | 0° | 10 m |

Print each accepted count and check that it is one. Assemble the tile files with `assemblePointTiles`, reopen the asset, apply the stage transforms and convert stage units to metres. Print both positions in the shared local frame: the first should be at the origin and the second displaced 10 m along local up. Use the stage’s axis convention to identify the up component.

## Publish a package

If the deliverable is a package, use `publishPointTilePackage` and reopen the package before cleaning up temporary files. For the exact return fields, ownership and cleanup rules for a tile, assembled asset or package, see [OpenUSD tile and asset API](../reference/openusd-tile-and-asset-api.html).
