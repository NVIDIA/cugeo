<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Registered geolocation planning oracle

`scripts/generate_geolocation_planning.py` owns these inputs and observations.
It calls the installed GDAL 3.8.4 geolocation transformer and
`GDALSuggestedWarpOutput2` with options zero. It uses temporary, task-owned
VSIMEM coordinate datasets, removes them on completion, and downloads nothing.
GDAL is oracle infrastructure, not a raster runtime dependency.

Each case retains raw coordinate bits, source dimensions, registration,
coordinate types, dense/separable form, point flags and results, and the
suggested grid. Source equations independently check the affine and bilinear
forward coordinates, including extrapolated points. Inverse observations fix
the reference branch choice. `fixed_inverse` supplies independently encoded
world queries from the input equations, separately from inverse queries of
reference forward results. Their finite seed-domain flags can differ by one
input quantum at an exterior edge; neither population substitutes for the other.
Successful finite rows of the unambiguous equation cases also compare to their
input-derived source coordinates.

The cases include sparse and oversampled fields, Float32/Float64 with strided
input, signed unequal steps, offsets, half-lattice-step centers, non-affine
planes, a fold, X nodata, nonfinite Y and degenerate extents. The 13 by 7
examples retain the 14 by 4 suggestions and registration-dependent scale
adjustments. The transformer's exterior coordinates do not establish that
pixels are sampleable there.

The pinned reference can report success with negative dimensions and NaN
transform coefficients for unmarked nonfinite Y. The raw observation is
retained with `usable=false`; it is a reference defect, not a valid expected
grid. A hole case also records a successful inverse with NaN Y and a finite
returned point that fails substitution into the input geometry. Those are
reference defects; the bounded native classifier must not manufacture a finite
certificate from them. Transformer creation failures, usable suggestion grids
and invalid inverse observations remain separate. The corpus validator rejects empty or changed populations, changed
input registration, missing coordinates and disagreement with independent
equations. No product comparison is implied by corpus generation alone.

From the library directory, using the existing GDAL 3.8.4 environment:

```console
uv run python -m scripts.generate_geolocation_planning
uv run python -m scripts.generate_geolocation_planning --check
tools/test-native.sh --geolocation-planning
```

The generator owns `cases.json` and `manifest.json`; edit inputs or reference
calls there and regenerate. The merge-tier tests are
`python_tests/test_geolocation_planning.py`. Source hashes and artifact
populations are recorded in the manifest. Public execution and pixel oracles
have separate acceptance checks.
