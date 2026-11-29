<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Check a change before review

Identify the revision and paths you intend to review. Run the checks for the libraries and interfaces those paths affect.

```bash
git rev-parse HEAD
git diff --check BASE HEAD
git diff --name-only BASE HEAD
```

Replace `BASE` and `HEAD` with the revisions you want to compare. Use the library guides to select the relevant checks.

- {repo}`Geometry development checks <cugeo-geometry/docs/implementation/development-checks.md>`
- {repo}`Proj development checks <cugeo-proj/CONTRIBUTING.md#routine-development-checks>`
- {repo}`Raster development checks <cugeo-raster/docs/development.md>`
- {repo}`Documentation build <docs/site/README.md#build-and-validate>`

Record the full commit, the test commands and their outcomes. Record the build and GPU test outcomes separately when both apply. Include the GPU, driver and toolchain where they affect the result. Note unavailable or skipped checks with their reasons.

Continue with [Take a validated change through review](take-a-validated-change-through-review.md).
