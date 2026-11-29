# cugeo-proj

Transform batches of coordinates between coordinate reference systems on NVIDIA GPUs. Use Python with CuPy arrays or call the native interfaces from your application. NumPy inputs run on the host through PROJ.

## What it does

- Transform coordinate batches using supported projection, geocentric, Helmert, and frame operations.
- Interpret and compare coordinate reference systems, and inspect the operation selected for a transformation.
- Return a status for each coordinate so callers can identify failed or out-of-domain points.

Support depends on the selected operation, its direction, parameters, and domain; cugeo-proj does not implement every PROJ pipeline. Check the [supported operations](https://nvidia.github.io/cugeo/proj/guide/reference/supported-coordinate-operations.html) for a specific transformation.

## How it fits together

PROJ resolves the source and target coordinate reference systems on the host. cugeo-proj checks the selected operation against its supported profiles and prepares an execution path. NumPy inputs use the host PROJ executor; CuPy inputs use CUDA when the selected operation has a supported GPU implementation.

```text
Source and target CRS
        |
        v
PROJ operation selection → cugeo-proj plan
                                  |
                       +----------+----------+
                       v                     v
                Host execution        CUDA preparation
                through PROJ          and GPU execution
```

[Proj architecture](https://nvidia.github.io/cugeo/proj/guide/explanation/how-a-crs-pair-becomes-an-executable-operation.html)

## Example

Transform longitude and latitude to UTM coordinates on the GPU:

```python
import cupy as cp
from cugeo.proj import Transformer

with Transformer.from_crs(4326, 32631, always_xy=True) as transformer:
    east, north, status = transformer.transform_device(
        cp.asarray([3.0, 6.0]), cp.asarray([0.0, 45.0]), return_status=True
    )
    print(east, north, status)
```

## Get started

- [Install Proj](https://nvidia.github.io/cugeo/proj/guide/how-to/install-proj-for-your-cuda-version.html), or run the `onboard` skill from the repository checkout.
- [Run your first GPU transform](https://nvidia.github.io/cugeo/proj/guide/tutorial/project-survey-points-onto-a-utm-map.html).
- [Supported operations](https://nvidia.github.io/cugeo/proj/guide/reference/supported-coordinate-operations.html) and [documentation](https://nvidia.github.io/cugeo/proj/): operation limits, statuses, and native interfaces.

cugeo-proj is a developer preview distributed as source. Its CUDA implementations are implemented but unqualified; see [build capabilities and qualification records](https://nvidia.github.io/cugeo/proj/guide/reference/build-capabilities-and-qualification-records.html).

## Contributing and license

Ideas, bug reports, and feature requests are welcome. cuGeo can not currently accept external code contributions.

Licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE) for third-party material.
