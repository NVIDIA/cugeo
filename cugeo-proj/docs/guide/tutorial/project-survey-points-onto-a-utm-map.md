---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Project survey points onto a UTM map

cuGeo helps GIS developers run vector analysis, raster processing, and coordinate transformations on NVIDIA GPUs, accelerating analytics and making new analytics possible at larger world-scale. In this lesson, you’ll project two survey points into the map coordinates of an EPSG:32631 imagery layer, ready to plot them on that layer.

## Predict the first map position

The inputs are float64 WGS 84 longitude `[3.0, 6.0]` and latitude `[0.0, 45.0]`, in degrees. The example creates a transformer with `Transformer.from_crs(4326, 32631, always_xy=True)`: `always_xy=True` means you supply longitude first and latitude second.

The first point is at 3°E on the equator. Expect an easting of 500,000 m and a northing of 0 m. The second point is farther east and north.

## Project both points

Use a CUDA-enabled Python environment with cuGeo Proj, matching CuPy, NumPy, and pyproj installed. If you need to choose the CuPy extra and native CUDA build, see [Install Proj for your CUDA version](../how-to/install-proj-for-your-cuda-version.html).

From the repository root, run the example with the selected Python
environment active.

```{code-block} bash
:class: docs-illustrative-shell-command-uses-the-readers-installed-environment

python -I cugeo-proj/examples/device.py
```

The script uses a nondefault stream to copy both arrays to the GPU. It waits
for the result, then copies the coordinates and statuses back for checking.

```{literalinclude} ../../../examples/device.py
:language: python
:class: docs-example-proj-device
```

## Read the two positions

The coordinate lines are approximate. The last line also reports pyproj’s PROJ version.

```{code-block} text
:class: docs-illustrative-rounded-output-version-depends-on-the-environment

easting (m): [500000.         736446.02610121]
northing (m): [      0.         4987329.50469891]
status: ['OK', 'OK']
Checked against pyproj PROJ 9.8.1: max error <= 1e-6 m
```

Read the easting, northing, and status at the same index. The first pair matches the prediction, and the second is about 736,446 m easting and 4,987,330 m northing. For each point, the file checks that the status is `OK` and that the distance from the pyproj position is finite and at most `1e-6` m. You now have two checked positions to plot on the UTM layer.
