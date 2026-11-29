---
name: cugeo-geometry-issue-writing
description: cugeo-geometry's extension of cugeo-issue-writing - its area labels, reference, codes, contract files, evidence measurements and a worked example. Load together with cugeo-issue-writing before writing, splitting, relabeling or triaging a cugeo-geometry issue, and when one arrives as your implementation brief.
---

# cuGeo geometry issue writing

This skill extends [cugeo-issue-writing](../../../../.agents/skills/cugeo-issue-writing/SKILL.md),
whose sections, rules, lifecycle, labels and tiers apply unchanged. A
cugeo-geometry issue carries `lib::geometry`. Evidence and Read first paths
start at the repository root, so they begin with `cugeo-geometry/`.

## Sections

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- **Evidence.** A measurement follows "Measuring" in
  [cugeo-geometry-gpu-engineering](../cugeo-geometry-gpu-engineering/SKILL.md#measuring).
- **Validation.** The reference is PostgreSQL/PostGIS, through its stored
  outputs ([rule](../../../../AGENTS.md#correctness)); the build that produced
  them is in `cugeo-geometry/tests/fixtures/reference-environment.json`; the tiers are in
  [test tiers](../../../tools/AGENTS.md#test-tiers).
- **Read first.** The contract files, here and in the implementer tier's
  engine-contract test, are those under
  `cugeo-geometry/backends/cuda/contracts/` and
  `cugeo-geometry/docs/implementation/`.

## Codes

The refusal classes are `UnsupportedMeaning`, `MissingCapability` and
`ResourceLimit`, in `cugeo-geometry/crates/execution/src/failure.rs`;
the native statuses are the taxonomy in
[backends/cudf/AGENTS.md](../../../backends/cudf/AGENTS.md#key-concepts);
the reference's codes are the SQLSTATEs PostgreSQL records. Invalid
semantics means PostgreSQL rejects the query or data; a capability gap means
cuGeo refuses what PostGIS answers.

## Area labels

| Label | Value | Meaning |
| --- | --- | --- |
| `area:` | `cudf-interop` | Shared cuDF-to-SDK layer for engine adapters |
| | `cugeo-sirius` | Sirius engine adapter |
| | `cugeo-velox` | Velox engine adapter |
| | `python` | Python SQL and file-source API, and everything under `cugeo-geometry/python/` |
| | `spatial-cases` | CPU planning and admission tests, program pins |
| | `spatial-cuda` | CUDA spatial SDK, C ABI and geometry engine |
| | `spatial-cudf` | Native admission and dataframe composition over libcudf |
| | `spatial-execution` | Physical planning, Select, runtime driving, and the `spatial-execution-c` and `spatial-execution-python` crates |
| | `spatial-metadata` | Host-only GeoParquet metadata interpretation |
| | `spatial-plan` | Operation meaning: catalog, binder, canonical plans |
| | `spatial-sql` | PostgreSQL/PostGIS SQL frontend |

## Example

Title: Read KNN ranked page boundaries once per batch

Labels: `area:spatial-cudf`, `lib::geometry`, `priority::P2`, `status::ready`,
`type::perf`, `impl::middle`.

````markdown
## Problem

A KNN join ranked with NULL distances last (PostgreSQL's LATERAL
`ORDER BY <-> LIMIT k`) emits each cursor batch in steps of query rows. Each
step blocks the host on a one-value read to find where the step ends in the
batch, so a batch of P steps stalls the stream P times, and small page
capacities make P large.

## Evidence (at BASE_SHA)

- `cugeo-geometry/backends/cudf/src/stage_plan/stage_knn_join.cpp:445-454`:
  `first_at_least` builds a one-row needle column, runs `cudf::lower_bound`
  and reads the one result to the host with `get_element` and `value`.
- `cugeo-geometry/backends/cudf/src/stage_plan/stage_knn_join.cpp:529-538`:
  `KnnJoinState::Impl::emit_ranked` steps by `page / fill_k` query rows and
  calls `first_at_least` for every step before `until`, after one call at
  :497 for the batch's closing row.

## Decision

`emit_ranked` builds the column of all step ends of a batch, finds every
boundary with one `cudf::lower_bound` over it, and reads the boundaries to
the host in one copy per batch. The emitted pages and their row order do not
change.

## Done when

- [ ] Under nsys, the `ranked` section makes fewer `cudaStreamSynchronize`
      calls than at BASE_SHA, on the same GPU; the result note records both
      counts.
- [ ] Every KNN_JOIN oracle case the test runs passes at page capacities 0,
      1 and 3, in every residency it runs.

## Not now

None.

## Validation

- Box 1: `nsys profile -t cuda --stats=true -o knn_ranked <spatial-cudf build>/spatial_cudf_live_stage_knn_join_test ranked`,
  before and after, reading `cudaStreamSynchronize` from the `cuda_api_sum`
  report. On demand.
- Box 2: `ctest --test-dir <spatial-cudf build> --output-on-failure -R '^spatial_cudf_live_stage_knn_join_test_(ordered|tie_order|faults|rest)$'`.
  The test compares full rows with the PostGIS stage oracle
  (`cugeo-geometry/backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc`). Merge.

## Read first

- `cugeo-geometry/backends/cudf/AGENTS.md` and
  `cugeo-geometry/backends/cudf/contracts/knn-join.md` ("KNN_JOIN").
- `cugeo-geometry/.agents/skills/cugeo-geometry-gpu-engineering/SKILL.md`: "Batched readback" and
  "Measuring".
- `.agents/skills/cugeo-test-writing/SKILL.md` and
  `cugeo-geometry/.agents/skills/cugeo-geometry-test-writing/SKILL.md` before
  changing the test.

## Depends on

None.

## Filed as

`triage`: a design, one boundary search per batch in place of one per step.
````

The example was filed in `triage` because its Decision is a design, and it
carries `status::ready` because a lead decision settled it. It is
`impl::middle`: host code calling an
existing libcudf search, a full-row PostGIS oracle at the page capacities
that matter, and no contract change. Every call stays on the stage's one
stream, so removing reads changes no ordering. Moving the search into a new
kernel would make it `impl::strong_medium`.
