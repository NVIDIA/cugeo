# tools

`tools/` owns infrastructure shared by cuGeo libraries. A tool used by only
one library belongs in that library until another needs it. The geometry gate,
test membership, hooks and geometry-specific checks are in
[cugeo-geometry's tools](../cugeo-geometry/tools/AGENTS.md).

Run root Python entry points from the repository root with
`uv run tools/<name>.py`. Most use only the standard library; the
documentation tools use their documented build environments. Read a tool's
module docstring and `--help` for its interface, outputs and refusals before
changing or running it. Root-tool tests are in cugeo-geometry's Python
qualification suite.

## Issues

[`markdown_issues.py`](markdown_issues.py) reads and updates the Markdown issue
tracker under `.planning/issues/`. Every write is a dry run until `--apply`.
The [tracker guide](../docs/site/markdown-issues.md) describes the file format,
and the [issue-writing skill](../.agents/skills/cugeo-issue-writing/SKILL.md)
describes issue sections, labels and status.

## SPDX headers

[`spdx_headers.py`](spdx_headers.py) checks that every tracked source file
carries NVIDIA's two-line SPDX header, in the file's comment syntax, and adds
it to a file that lacks it:

```bash
uv run tools/spdx_headers.py check
uv run tools/spdx_headers.py fix [PATH ...]
```

`check` lists each failing file and exits 1. The pre-commit hook runs `fix` on
the staged files in scope and stages the result; a staged file that also has
unstaged changes fails the commit instead. `fix` leaves a malformed header
alone.

The script's `EXCLUDED` table lists, with the origin of each entry, the
third-party and mixed-origin files that keep their upstream notices, upstream
query text and test inputs. Every other source file, script and TOML file
carries the header, `build-requirements.in` and `CMakeLists.txt` included.
Files git classifies as binary, documentation, serialized and text data, YAML,
`.txt` files, ignore and attribute files, lock files, patches and the files a
fixture manifest pins by SHA-256 are out of scope: they pass with or without a
header, and `fix` adds none. A text file with no comment syntax in the script
fails the check until the script maps it or excludes it. The module docstring
owns the rest.

## Documentation examples

[Documentation example validation](../docs/site/example-validation.md)
describes `docs_examples.py` and `docs_inventory.py`, their outputs and
classification rules. `docs_sphinx.py` runs a registered page group's Sphinx
doctests and records their counters. The tools use isolated package builds and
the locked Sphinx documentation environment described in the
[site README](../docs/site/README.md).

## GPU test results

[`gpu_results.py`](gpu_results.py) is a pytest plugin that requires a terminal
outcome for every collected GPU test and writes a strict result record. Load
it with `CUGEO_GPU_PYTEST_RECORD` naming a fresh result file. The caller holds
GPU admission and owns the test selection and build prerequisites.
