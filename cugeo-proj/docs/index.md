<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-proj

Transform coordinates between coordinate reference systems (CRSs) with
`cugeo.proj.Transformer`. CuPy arrays run on CUDA. NumPy arrays run through
PROJ on the host, including when a CUDA extra is installed.

cugeo-proj is distributed as source at version 0.1.0. Its APIs and C application
binary interface are provisional. CUDA implementations are
`implemented-unqualified`; running an example does not qualify an artifact or
GPU. See [Build capabilities and qualification records](guide/reference/build-capabilities-and-qualification-records.md)
for evidence on the exercised environments.

````{grid} 1 1 2 2
:gutter: 3

```{grid-item-card} [Tutorials](guide/tutorial/index.md)

Transform coordinates and check the result of each point.

- [Project survey points onto a UTM map](guide/tutorial/project-survey-points-onto-a-utm-map.md)
- [Keep track of points outside a projection’s domain](guide/tutorial/keep-track-of-points-outside-a-projections-domain.md)
```

```{grid-item-card} [How-to guides](guide/how-to/index.md)

Choose an operation and run it where your data lives.

- [Install Proj for your CUDA version](guide/how-to/install-proj-for-your-cuda-version.md)
- [Transform coordinate columns already in memory](guide/how-to/transform-coordinate-columns-already-in-memory.md)
```

```{grid-item-card} [Reference](guide/reference/index.md)

Look up coordinate operations, interfaces and runtime status.

- [Supported coordinate operations](guide/reference/supported-coordinate-operations.md)
- [Errors and per-point statuses](guide/reference/errors-and-per-point-statuses.md)
```

```{grid-item-card} [Explanation](guide/explanation/index.md)

Understand operation selection and where a coordinate batch runs.

- [How a CRS pair becomes an executable operation](guide/explanation/how-a-crs-pair-becomes-an-executable-operation.md)
- [Where a batch runs and when its output is ready](guide/explanation/where-a-batch-runs-and-when-its-output-is-ready.md)
```
````

The [OpenUSD guide](guide/how-to/write-georeferenced-point-tiles-to-openusd.md)
uses a separate adapter build. The {repo}`Rust SIMT experiment <docs/rust-simt.md>`
is outside the default package.

For cross-library development and review, see
<a href="../guide/index.html">Contributing across cuGeo</a>.

```{toctree}
:maxdepth: 1
:hidden:

guide/index
```
