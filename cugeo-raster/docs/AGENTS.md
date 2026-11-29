# Raster documentation

Use the shared [cugeo-docs-writing skill](../../.agents/skills/cugeo-docs-writing/SKILL.md)
and its [raster extension](../.agents/skills/cugeo-raster-docs-writing/SKILL.md).

The [tutorials](tutorials/index.md) display captured CuPy REPL sessions.
Run changed commands through the raster uv project under GPU admission, using
native libraries from the same checkout, and capture return values from
execution. Download the read sample with the tutorial snippet and compare its
decoded pixels with GDAL. For the write tutorial, reopen the output and check
its pixels and georeferencing with GDAL. Compare validity
masks with GDAL, reprojection with GDAL on the same output grid, and coordinate
transforms with an independent PROJ invocation.

Build recipes belong in the [library README](../README.md).

The tutorial previews come from the downloaded read sample and the GeoTIFF
saved by the write tutorial. The generator runs the reprojection on the GPU
using the tutorial grid. After running the write session,
set `SAMPLE_PATH` to the downloaded TIFF's absolute path while its temporary
directory still exists, and regenerate the assets under GPU admission with
`uv run --project cugeo-raster --no-sync python cugeo-raster/scripts/generate_quickstart_previews.py --sample "$SAMPLE_PATH"`
from the repository root. The generator verifies the source and independent
GDAL pixel digests and checks the synthetic pixels.
It also renders the source mask, the reprojection and the georeferencing
diagram from the sample metadata.
