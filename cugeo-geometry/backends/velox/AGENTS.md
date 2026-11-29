# cugeo-velox

`cugeo-velox` embeds cuGeo spatial execution in native Velox plans. Velox and
cuDF own tables and relational operators; the adapter inserts spatial nodes,
adapts values and errors, and drives the recipes selected by the Rust core.
The spatial-cuda SDK owns spatial computation.

Read the [README](README.md) for the supported scope and
[DEVELOPMENT.md](DEVELOPMENT.md) for builds and focused checks.
[Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-velox)
maps production code, tests, fixtures and tools.

## Boundaries

- Spatial meaning and admission belong to `spatial-plan` and
  `spatial-execution`; the fragment bridge belongs to
  `crates/execution-c`. The adapter refuses a shape it cannot express
  in that bridge, while Select decides fragment capabilities and limits,
  including predicate, join kind and operand families.
- [cudf-interop](../cudf-interop/AGENTS.md) owns SDK sessions, the allocator
  bridge, WKB decode and export, and pair gathers. The adapter owns their
  Velox value and error adaptation and binding Velox-cuDF's output resource.
  `common/metadata` owns GeoParquet footer interpretation.
- Follow [adapter-layers.toml](adapter-layers.toml): assign each covered
  handwritten source to a layer and respect its dependency and size rules.
  Contracts stay engine-free, and operation drivers do not import other
  operations. The SDK boundary uses its installed `spatial_cuda/api.h`,
  `api.hpp`, `cuda_interop.h` and `arrow_c_device.h` headers.
  [DEVELOPMENT.md](DEVELOPMENT.md) gives the layer check; passing it alone
  does not establish GPU behavior.

## Adapter contracts

- Insert spatial nodes from frontend-bound identities and declared evaluation
  demand, not names alone. Preserve the rows on which expressions are
  evaluated; refuse a rewrite that changes demand. See
  [rewrite.h](include/cugeo/geometry/velox/registration/rewrite.h).
- Register Velox-cuDF before `registerCuGeo`. Production cuDF allocations use
  `cudf_velox::get_output_mr()` and SDK sessions use the bound
  `engineResource()` through `openSession()`. Open each session with the
  recipe's profile and configured limits, and give each geometry identity its
  declared assurance. Managed resources are refused at session creation.
  Use a pooled device resource for ordinary embeddings and measurements;
  tests of resource behavior may deliberately select other resources.
  See [resource.h](include/cugeo/geometry/velox/runtime/resource.h) and
  [columns.h](include/cugeo/geometry/velox/interop/columns.h).
- Raise refusals by class and check fragment and SDK statuses through the
  helpers in [errors.h](include/cugeo/geometry/velox/errors/errors.h). Use
  `checkDecode` for caller geometry decode and `checkSpatial` for other SDK
  calls; use `EngineFailure` where cudf-interop requires a failure policy.
  Distinguish evaluation errors and data-contract violations from refusals.
  Invalid execution configuration, including zero limits or undefined
  declaration codes, is the embedding's invalid argument. A size bound is a
  resource limit. The CPU-only
  [refusal contract](examples/refusal_contract.cpp) checks status mappings.
- Change a patch, its entry in [manifest.json](patches/manifest.json) and its
  [patch description](patches/README.md) together. Use
  [prepare-velox.py](tools/prepare-velox.py) to prepare and verify snapshots.

## GPU validation

Before changing device interop, resource handling or streams, load the
[cugeo-geometry-gpu-engineering skill](../../.agents/skills/cugeo-geometry-gpu-engineering/SKILL.md).
Follow the [spatial-cuda validation gate](../cuda/AGENTS.md#validation-gate):
the adapter's focused checks are in
[DEVELOPMENT.md](DEVELOPMENT.md#focused-checks), and interop buffers such as
validity masks and padding also get `initcheck`.
