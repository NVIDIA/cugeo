# cuGeo contributor guide

cuGeo is a family of CUDA-native geospatial libraries in one repository.
Each library plans and executes work on NVIDIA GPUs across datacenter
and workstation systems.

Mission: to be the fastest geospatial library for all users with NVIDIA hardware.
Vision: spatial analytics are fundamentally GPU-friendly; cuGeo fuses existing and
new techniques to accelerate the end-to-end workflow.

A reference engine defines each library's semantics, not its algorithms. A
library returns its reference's results, NULL and empty behavior, error codes
and edge cases, and builds its algorithms natively for NVIDIA GPUs from the
contract and the GPU's execution model. The exception is a boolean predicate
answer: it is exact, and where the reference's floating arithmetic disagrees
with the exact answer, the library returns the exact answer. Each library's
README names its reference.

Read this guide and the README and development documentation of the
library you change.

## Libraries

| Library | Owns | Guide |
| --- | --- | --- |
| `cugeo-geometry` | End-to-end OGC vector geometry | [README](cugeo-geometry/README.md) |
| `cugeo-proj` | Coordinate transformation | [README](cugeo-proj/README.md) |
| `cugeo-raster` | Raster I/O, raster processing and terrain | [README](cugeo-raster/README.md) |

A library leaves a concern another library owns to that library: coordinate
transformation to cugeo-proj, raster and terrain to cugeo-raster. A library's
paths and commands are relative to its directory, which its own tools find
from their location, never from the working directory. Paths and commands in
this guide and in `tools/` are relative to the repository root.

The repository root holds what the libraries share:

| Path | Owns | Guide |
| --- | --- | --- |
| `tools` | Shared checks, documentation tools and the Markdown issue tracker | [Tracker](docs/site/markdown-issues.md) |
| `.agents/skills` | The shared skills | [Skills](#skills) |
| `docs/site` | The root of the documentation site, with one section per library | [README](docs/site/README.md) |

`.planning/issues/` holds tracker records. Use separate worktrees for
independent changes and scratch files for draft reports.

## Start here

Read the library README, the files you will touch, their interfaces and the
associated tests. The library documentation supplies build and test recipes.
Use the [Markdown issue tracker](docs/site/markdown-issues.md) through
`python3 tools/markdown_issues.py`. Milestones and issues hold plans and notes.

### Skills

| Shared skill | Use it to |
| --- | --- |
| [cugeo-code-review](.agents/skills/cugeo-code-review/SKILL.md) | Review a change, verify a fix round, receive findings |
| [cugeo-test-writing](.agents/skills/cugeo-test-writing/SKILL.md) | Write, tier or review a test |
| [cugeo-docs-review](.agents/skills/cugeo-docs-review/SKILL.md) | Review human documentation for correctness, readability, placement and reader need |
| [cugeo-docs-writing](.agents/skills/cugeo-docs-writing/SKILL.md) | Write or revise user and contributor documentation |
| [cugeo-issue-writing](.agents/skills/cugeo-issue-writing/SKILL.md) | Write, split, label and triage issues, and read an issue you implement |
| [cugeo-orchestration](.agents/skills/cugeo-orchestration/SKILL.md) | Run implementer and reviewer sessions from a ready issue through maintainer handoff |

## Key concepts

- **Refusal class**: unsupported meaning, missing capability or resource limit,
  raised by the layer that owns the decision.

## Architecture rules

- **Keep it simple.** Every line of code is a line of maintenance. cuGeo is
  v0.1 software: build what the task needs now, the simplest way that works,
  and delete what nothing uses. Break and rework freely.
- **Dispatch on meaning.** Dispatch reads the types and facts of the data;
  names, fixtures, benchmark parameters and expression placement play no part.
- **Generalize performance; never fit a benchmark.** A performance change
  serves a class of workloads defined by data, semantics or hardware
  properties, and admits every workload of that class. No fast path, fused
  stage, specialization, constant, threshold or admission rule exists because
  one benchmark query, case, dataset or scale has its shape, and none reads a
  benchmark's names. Show the gain on a workload of the class from outside
  the benchmark that motivated it. A slower published result is better than
  one a benchmark-shaped path produces.
- **Dispatch on hardware properties, never device identity.** Where a choice
  depends on the GPU, it reads general properties queried at run time, such
  as compute capability, SM count, memory bandwidth, cache size and memory
  model, through a coarse model validated across architectures. No device
  name, PCI ID or per-card table plays a part: two devices with the same
  properties get the same choice, and a device nobody measured is served by
  the same model. Keep the model to few properties and few constants.
  Running correctly on every supported GPU comes before the best choice on
  any one.
- **Preserve meaning.** Every rewrite and fast path preserves NULL and empty
  behavior, multiplicity, boundaries, CRS and units, ordering, numerics,
  errors, ownership, evaluation domains, guards and demand.
- **The reference defines semantics, not the engine.** Its engine (planner
  order, costs, plan shape, evaluation strategy) does not shape cuGeo's
  engine. A row-level error is raised only when the result depends
  on the erroring value: cuGeo evaluates in any order, and absorbs an error
  on a row that another conjunct, a CASE arm, a filter or a LIMIT has
  already decided. A difference that comes only from the reference engine's
  evaluation order is a reference divergence, not a defect. Semantics are
  NULL and EMPTY behavior, errors, units, edge cases and what each function
  means; boolean predicate answers follow "Exact predicates" below.
- **Exact predicates.** A boolean predicate answer (contains, intersects,
  touches, relate and the like) is the exact answer for the input
  coordinates, not the reference's rounded one. Where the reference's floating
  arithmetic reports a point strictly inside or outside as on the boundary,
  or the reverse, the library returns the exact answer. The oracle stores that
  answer from an independent exact model, records the row as a reference
  divergence, and the library's docs state it.
- **Use the hardware.** Run all work the hardware can do and fail only on real
  resource exhaustion. When a fast path declines, the generic CUDA path runs.
  Every refusal names its class.
- **Classify by code.** Callers decide on status codes, error kinds and
  rejection layers, never on message text.
- **One authority per concern.** Each concern has one owner; many strategies
  may sit behind one owner. Extend a shared helper instead of adding a case to
  each consumer.
- **Keep every accelerator.** Add index, layout and kernel strategies beside the
  existing ones. Use CCCL wherever it supplies the capability.
- **Arrow carries data.** Invent no persisted format where Arrow, GeoArrow,
  Parquet or WKB can carry the data; reading an existing format is not one.
- **Change interfaces directly.** Change an ABI, signature, enum or record layout
  to what it needs to be, and in the same change update every caller, mirror and
  binding and regenerate every pin. Show that the regenerated pins differ only by
  the intended change. Write no deprecations, shims, migration code or parallel
  legacy paths, and delete compatibility machinery your change touches, or flag
  it. A guard that rejects mismatched serialized artifacts stays a guard.
- **Build the required guarantee.** Implement the guarantee the task needs. A
  stronger one, such as per-query attribution, run-to-run determinism or
  isolation, is a design decision to raise first, not a default.
- **Name things as they are**, without version suffixes such as `_v1` or `_new`.
- **Regenerate generated files.** Support matrices, pins, oracles and fixtures
  come from their generators, in the same change as the code that moves them.
  Resolve a conflict in a generated file by regenerating it on the merged code.
- **Fresh-clone references.** Every path and link in code, docs, commits and
  errors resolves in a fresh clone of this repository or is an external link.
- **Self-contained files.** A tracked file links to no issue, merge request
  or milestone of this project's tracker and carries no bare `#IID`
  reference; it states the gap or reason itself. Tracker data that tracker
  tools and their tests read and write is the exception
  ([`tracker_references.py`](cugeo-geometry/tools/tracker_references.py)
  states the boundary and the gate checks it).

## Comments

Doc comments and docstrings (Rust `///` and `//!`, C and C++ API comments in
headers, Python docstrings) state the contract densely: inputs and outputs,
units and CRS, NULL and EMPTY behavior, ownership and lifetime, stream
semantics, status and error codes, and complexity where it matters. A module
doc comment states the module's contract (units, NULL and EMPTY, ordering,
bounds, lifetime) only where the code does not make it obvious. Doc comments
carry no padding, narrative or history.

Most code has no inline comments and reads without them. An inline comment
states a reason the code cannot express: an invariant, a numerical subtlety, a
proof obligation, a hardware or ABI constraint, or a workaround for an external
bug with its upstream link and removal condition. Remove a workaround when its
cause is fixed. Reasoning narratives, history, task or review references and
restated code belong in commits and reviews.

Test each comment you write: would it still be true and useful to someone who
never sees this change? If not, it belongs in the commit message. Comments never
contain commit hashes, dates, task, lane, train, review or finding identifiers,
rule numbers, untracked planning paths, "previously", "now", "no longer", "fixed",
or an account of what was tried. When you change code, delete or correct every
comment the change makes untrue, and add none that only describe the change.
Reviews treat comment noise as a finding.

## Correctness

- **Independent oracles.** Expected values come from the library's pinned
  reference or another independent engine or model. PostgreSQL and PostGIS
  expected values come from their stored outputs: no tool in the repository
  runs them, and new values are produced outside the repository and committed
  as data with their manifest.
- **Compare by contract.** Compare exactly where the contract is exact;
  otherwise state the tolerance, order and tie rules.
- **Match closely; never chase the last bit.** Computed coordinates
  (constructions, crossings, buffers, overlays) are compared within a stated
  small tolerance, not bit for bit. The rule covers constructed coordinates,
not boolean predicate answers, which are exact. Match the reference as closely as the
  kernel's natural arithmetic allows; never shape a kernel to reproduce the
  reference's rounding. A difference within the stated tolerance is not a
  defect. Copied inputs, integers, text, counts, NULL and EMPTY, and types
  stay exact.
- **Reference from the first query.** A new frontend or engine adapter runs the
  independent reference in its first end-to-end harness; where that reference
  is PostgreSQL or PostGIS, it compares against their stored outputs.
- **Oracles decide.** A failing oracle is a defect. Reproduce a sanitizer
  report on a minimal CUDA-only program, then fix it or declare an external
  defect whose reproducer is kept outside the repository; never suppress it.
- **Reference defects.** Where the reference crashes, reads out of bounds or
  returns a result that violates the function's own definition, such as a
  non-convex convex hull, or a boolean predicate answer that is not the exact
  answer, the library returns the correct answer. The oracle
  records the case as a reference defect with its expected value from an
  independent exact model, and the library's docs state the divergence. No
  row is refused because the reference misbehaves on it, and no
  bug-compatible emulation costs GPU parallelism.
- **Fail closed.** A check, guard or gate fails when its input is missing, when
  it compared nothing, or when it does not recognize the output. Run it once
  against a deliberate violation and show that it fails.
- **Invalid is not unsupported.** Keep tests of invalid semantics apart from
  capability-gap tests, and update gap expectations as support grows.
- **Report what was checked.** A result note or commit message names, for each
  claim, the command and the build it came from, or says "reasoned" when
  nothing ran. No doc or comment claims more than those commands showed. A
  test that did not run reports skipped.

## Performance

- **Optimize for users' workflows.** Judge performance end to end. Kernel
  measurements explain a result; they do not decide one. A small, measured
  cost beside a real end-to-end gain is fine; record it.

## Toolchain

- Run library Python commands in the library's `uv` project. Its README
  gives the toolchain requirements. Run the Markdown tracker with Python 3.
- Add a new external dependency only with the maintainer's approval
  ([maintainer list](docs/site/agent-workflow.md#maintainer-list)): a
  third-party library, a Python or Rust package, a system or CI-image package,
  or a container image. A version bump of an existing dependency needs no
  approval unless it raises a toolchain floor.

## Boundaries

- Edit the `cudf`, `rmm` or `cccl` checkouts beside this repository's checkout
  only when the task scopes it. Build against isolated installs, never their
  checkout headers.
