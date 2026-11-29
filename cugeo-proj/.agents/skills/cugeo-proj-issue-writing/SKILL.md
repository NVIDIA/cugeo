---
name: cugeo-proj-issue-writing
description: cugeo-proj's extension of cugeo-issue-writing - its area labels and the paths each one owns. Load together with cugeo-issue-writing before writing, splitting, relabeling or triaging a cugeo-proj issue, and when one arrives as your implementation brief.
---

# cuGeo proj issue writing

This skill extends [cugeo-issue-writing](../../../../.agents/skills/cugeo-issue-writing/SKILL.md),
whose sections, rules, lifecycle, labels and tiers apply unchanged. A
cugeo-proj issue carries `lib::proj`. Evidence and Read first paths start at
the repository root, so they begin with `cugeo-proj/`.

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

## Area labels

An issue carries the area of every path its change touches. Paths are
relative to `cugeo-proj/`; where two rows match a path, the more specific one
wins.

| Label | Paths |
| --- | --- |
| `area:proj-core` | `src/registry/`, `src/resolution/`, `src/grid/`, `src/ffi/`, `src/bin/`, `src/*.rs`, `registry/operations.json`, `registry/contract-fields.json`, `include/`, `build.rs`, `CMakeLists.txt`, `cmake/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` |
| `area:proj-cuda` | `kernels/`, `src/cuda/`, `src/cuda_arguments/`, `src/generated/`, `src/lowering/`, `src/qualification_telemetry.rs`, `registry/cuda_argument_layouts.json`, `include/cugeo/proj/experimental/`, `include/cugeo/proj/*_experimental.h`, `artifacts/cuda/`, `config/`, `experiments/` |
| `area:proj-python` | `cugeo/proj/`, `python_tests/`, `pyproject.toml`, `setup.py`, `MANIFEST.in`, `uv.lock` |
| `area:proj-usd` | `integrations/usd/`, `python_tests/test_usd_*` |
| `area:tools` | `tests/`, `tools/`, `schemas/`, `evidence/` |
| `area:docs-site` | `docs/`, `README.md`, `CONTRIBUTING.md`, `examples/` |
