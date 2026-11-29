---
name: cugeo-code-review
description: Review cuGeo branches and fix rounds against repository rules in any library, or receive and act on review findings.
---

# cuGeo code review

A review checks reference behavior, component ownership, reuse, GPU
performance, and tests. Follow the repository's
[AGENTS.md](../../../AGENTS.md) and the touched library's README and
development documentation. Apply
[cugeo-test-writing](../cugeo-test-writing/SKILL.md) to tests and
[cugeo-docs-review](../cugeo-docs-review/SKILL.md) to human documentation.

## Scope

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../AGENTS.md#architecture-rules), "Keep it simple")
- **Scaled to the change.** Report defects and unguarded gaps in what the
  change does: something wrong, or something a test or contract fails to
  guard. Taste, naming you would have chosen differently and refactors the
  change does not need are not findings. Ask for no stronger guarantee, wider
  test matrix or extra feature than the issue needs.
- **Depth and rounds.** This section owns the review depth and round policy;
  other skills and docs link here. Depth follows what a change can let reach
  main.
  - Use a fresh, independent reviewer for each round. Prefer the other
    harness when both are available. Give the reviewer access to the same
    relevant checks and GPU access as the implementer. A tool or
    documentation change is `review::standard` unless it touches a
    [gate decision](#deep-paths).
  - One round policy holds at every depth; `review::light` keeps the quick fix
    below. A required change is a blocker or major finding.
    - **Round 1** is required: a full review at every severity.
    - **Round 2** runs only when round 1 produced required changes. It
      reviews the fix range at the blocker-or-major bar.
    - **Round 3** runs only when round 2 produced required changes. It
      reviews the fix range at the blocker bar.
    - **Verify** runs only when round 3 produced required changes. It checks
      that each blocker round 3 named is fixed, and nothing else: it reports
      no new finding and has no other scope. A verify that finds a named
      blocker unfixed goes to the maintainer.
    - A minor or nit never starts a round or a verify; it follows
      [Receiving findings](#receiving-findings). "Verify" names only this
      last step.
  - A small documentation, skill, comment or tooling fix can use
    `review::light` when it changes no library behavior or gate decision.
    The lead reads the whole diff and records the review in the owning issue.
  - A change to a [deep path](#deep-paths) can let a wrong result reach main.
    It gets the rounds above and mutations of the tests that guard its
    Done-when items. Every other change, tooling outside the deep paths
    (developer tools, reports, docs checks, manifests) included, gets the
    rounds without mutations.
  - A fix round fixes every site of a reported class, not only the
    reported line.
  - Review later behavior changes on their new commit range. A lead can
    record a read of non-behavioral changes, such as regenerated fixtures
    and comment-only changes, after checking the complete diff.
  - Evidence is proportional to risk: an incremental build and the affected
    tests for a small change; fresh builds, the full focused suites and the
    sanitizers the component requires for a deep path.
  - Each finding the rounds leave unfixed, and each tooling leftover,
    becomes its own issue in Backlog or the milestone that owns the work.
- **Read-only.** Edit and commit nothing in the reviewed worktree. Plant
  mutations and probes in a scratch copy, such as a `git archive` of the
  branch in your scratch directory.
- **Pre-existing defects** found while probing go to issues, listed apart from
  the findings, unless the change relies on them or makes them reachable.

## Deep paths

A change is deep when it touches code in one of these classes. The class
decides; the library's examples can illustrate these classes.
Tests of that code, test kernels, device or host code that moves or
allocates data without choosing it, instrumentation, code moved without a
behavior change, manifest maintenance, report formatting and the rest of the
tools are standard.

- **Engine contracts:** every C ABI declaration and every mirror of one, the
  checks that tie them, and the contracts that specify them.
- **Wrong results:** device or host code whose change can alter a result
  value, multiplicity, row identity or NULL behavior: admission, selection,
  predicates, joins, aggregation and the kernels that compute them, and the
  oracles that check admission.
- **Gate decision:** any code whose result decides whether the test gate
  passes, and its oracle: the gate runner, test tiers, the membership check,
  the reference pin, and test tier and sanitizer registration.

## Review results

Write one review note per round. Start with `Reviewed range: BASE..HEAD`
using full commit SHAs, and `Verdict: clean` or `Verdict: findings`.
A clean verdict has no blocker or major finding. Use the
[findings format](#findings-format) and record the checks and skips.

From the checkout that holds the issue, record the result with the
[Markdown tracker](../../../docs/site/markdown-issues.md). Set `issue` to
the numeric issue ID and `head` to the full SHA of the reviewed commit.

```bash
python3 tools/markdown_issues.py note "$issue" --body-file review.md \
  --author reviewer --kind review --commit "$head" --apply
```

At every depth, the review results together cover the proposed diff from the
merge base through the final head. Keep the findings and their dispositions
with that issue. Ask the maintainer to resolve any disputed blocker that
independent review and the lead cannot settle.

## Method

0. **Mark the review.** The contributor records the review reference on the
   issue with `update ISSUE --review REF --apply` and runs `sync --apply`.
   Reviewers stay read-only.
1. **Read the issue.** Its Problem, Decision, Done when and Validation.
   Check each Done-when item and raise disagreements with the recorded
   Decision as a design question.
2. **Read the implementer's claims**, in the report or the commit messages,
   as hypotheses: "pins differ only by the kNN entries", "covers streamed
   delivery", "all tests pass". Check the claims the merge depends on.
3. **Read the diff and the code around it.** Read every caller of a changed
   function, every consumer of a changed status, code or enum (`grep` the
   name), every mirror and binding, and the paths the hunks do not show:
   exception unwinding, streamed and partitioned delivery, the other adapters.
4. **Run what the change can break.** Set the depth from
   [Deep paths](#deep-paths), and choose from this list by what the diff
   touches. A fresh build is for an ABI header or the native dependency
   closure; an incremental build serves the rest.
   - The tests the change adds or touches, and the focused checks in the
     touched components' development documentation.
   - `check` for each generator whose inputs or outputs changed; regenerate
     the matrices and pins the change moves and diff them against the
     checked-in files and the base.
   - The library's structure checks when files moved, and `git diff --check`.
   - On a deep path, mutations for the tests that guard a Done-when item or a
     blocker-class behavior: break the guarded line and see the test fail. A surviving
     mutation is a finding. Run cheap ones (cargo, Python); one that needs a
     native rebuild may be reasoned and marked so.
   - When results or errors change, the checked-in oracles: reason from their
     stored answers, and report an answer a case needs that none stores.
   - On a shared GPU, keep runs short and focused, through the library's GPU
     admission.
5. **Separate what you ran from what you reasoned**, and list what you did not
   establish.

## What to check

### Correctness against the reference

- NULL, EMPTY (including nested EMPTY), duplicates and multiplicity,
  boundaries, CRS and units, ordering, numerics (±0, NaN, overflow to NULL,
  last bits where the contract is exact), and errors with the code the
  reference raises.
- Every delivery mode the work can take. A rewrite or fast path keeps
  evaluation demand: a row-level error is raised only when the result
  depends on the erroring value.
- A difference from the reference that comes only from its planner order,
  costs or plan shape is not a finding. Record it as a reference divergence.
- Compare full results, with payload, duplicates and NULLs, before counts.
- A difference the operation's contract documents is not a defect; a
  topology difference always is.
- A difference within the stated tolerance is not a finding. Do not ask to
  tighten a tolerance unless a real defect hides under it: a wrong row, a
  wrong topology, a wrong NULL or EMPTY.
- An invariant the change relies on holds on every path that reaches the
  code, or is stated and guarded. A path that breaks it is a latent finding,
  minor until a query can reach it.

### Meaning and refusals

- Invalid is not unsupported: input the reference accepts is never refused as
  invalid; a capability gap is refused as unsupported.
- The refusal names its class (unsupported meaning, missing capability,
  resource limit) and comes from the layer that owns the decision. A resource
  limit stays retryable; a value-domain error is never retried.
- Callers decide on codes, never on message text or `Debug` strings. A new
  code gets its class in the same change.

### Architecture and ownership

- The change sits in the component and layer that own the concern (the
  library development and architecture documentation).
- A stronger guarantee than the task needs (a device-wide synchronize,
  determinism, isolation) is a design decision to raise, not a default.
- A tool that re-derives what a compiler, build system or language runtime
  reports (ctest, CMake, CPython) raises a design question first: can that
  system's own output answer it?
- Every changed file stays within its budget (the layer tables and per-file
  budgets), and the change adds no god file and mixes no unrelated concerns
  ([Claims, worktrees and result notes](../../../docs/site/agent-workflow.md#claims-worktrees-and-result-notes)).
  Its line count alone is no finding.

### Duplication and reuse

- A second owner, a second entry point or copied logic for an existing
  capability is a finding. Before accepting a new helper, search for the
  existing one (`grep` the operation and its synonyms across components).
- A new strategy behind the same owner and interface is not duplication when
  a test shows it gives the same answers as the existing one.
- When the change needs logic that exists privately elsewhere, ask for it to
  be extracted into a shared helper with its owner (the component documentation names it), in this change or in a move-only change before it. Never accept
  copy and paste.
- A hand-kept copy of a table (status codes, constants, case lists) needs a
  check that ties it to its source, or derivation from it.

### Interfaces

- An ABI, signature, enum or record layout changes directly, with every
  caller, mirror, binding, layout probe and example in the same change, as
  the owning development guide lists them. No shims, deprecations or parallel
  paths; compatibility code the change touches is deleted or flagged.
- Output handles are written on every return path as the header documents,
  and exceptions stop at the C boundary.
- Regenerated pins differ from the base only by the intended change: map the
  change back and check that every other entry is identical.

### Performance

- The work runs on the GPU when the hardware can do it; a fast path that
  declines falls back to the generic CUDA path.
- Structural costs are findings by reading: a host synchronization or
  device-to-host read per page, tile or row (`cudaStreamSynchronize`, a
  one-value read inside a loop), `cudaMalloc` or `cudaFree` in a loop, a scan
  where an index exists, sizes from constants rather than measured memory.
  One host read per batch is the budget. Check resource-limit behavior
  (spill, repartition, retry) and CCCL use too.
- A claimed speedup or slowdown needs a measurement with its hardware and
  configuration. A slowdown on a benchmark the issue names, or a new gate
  timeout, is a finding; the unmeasured size of a structural cost goes under
  "Not established".

### Device code

- Ownership and lifetimes on exception paths, stream ordering, warp
  collectives with all lanes, races on repeated row ids, initialized buffers,
  numerics envelopes and the fixed floating-point model.
- The sanitizer run matches the change class the component's development documentation specifies; a sanitizer report is a defect.

### Tests

- Apply the cugeo-test-writing review checklist, with its severities. Common
  findings: a non-independent or hand-written oracle, hand-maintained case
  counts, a skip that reports pass (`SKIP <reason>` and exit 77, never exit
  0), a case no registered entry runs, a test that survives the mutation it
  should catch, invalid semantics mixed with capability-gap tests.

### Generated files, layers and toolchain

- Matrices, pins, oracles and fixtures change only through their generators,
  in the same change, with manifests and per-file hashes, and every new
  file in its library's layer table.
- Nothing raises the toolchain floor or a dependency range without updating
  the library documentation that states the requirement.

### Docs and comments

- Comments follow the repository `AGENTS.md` "Comments" rules: contracts, not
  history, task references or "now"; a comment the change made untrue is a
  finding.
- Docs and test comments claim no more than the tests check: "resident and
  streamed" needs a streamed run, not CPU admission.
- Update a fact in each guide that states it. Every path resolves in a fresh clone.

## Severity

| Severity | Consequence | Examples |
| --- | --- | --- |
| Blocker | A wrong result, a crash, or a check that cannot catch one; holds the merge | A wrong result against the reference, including accepting input the reference rejects or refusing input it accepts as invalid; a crash or abort; a gate-decision runner or guard that fails open; a test that cannot fail |
| Major | Breaks a contract or rule a consumer relies on | A refusal in the wrong class or layer; two admission paths disagreeing; an interface change without its mirrors; a second owner or copied logic, including hand-written code for a step CCCL or an existing primitive supplies with no comment naming why; a measured regression; a host round trip per page, loop iteration or tree level |
| Minor | A gap that lets a later defect through | A latent invariant; a stale or overclaiming comment or doc; a hand-kept table with no check; a developer tool or docs check that fails open |
| Nit | Cost of reading only | Wording or wrapping that slows a reader |

Test findings take the cugeo-test-writing severities. A fix round fixes
every blocker and major, or rejects it with a reason recorded as
[Receiving findings](#receiving-findings) says. A minor or nit becomes a
follow-up issue, as [Receiving findings](#receiving-findings) says. Report at most a few nits; they are optional. A blocker
holds the merge until it is fixed or rejected with evidence. When the
implementer rejects a blocker and the reviewer does not accept the rejection,
the dispute is settled as the
[agent workflow](../../../docs/site/agent-workflow.md#reviews-and-merging)
says; the implementer cannot dismiss it alone.

## Findings format

Write review notes in the
[terse style](../../../docs/site/agent-workflow.md#terse-tracker-text). Order
findings by severity. Each gives:

- severity, `file:line` at the reviewed commit with the enclosing symbol, and
  the defect in one sentence;
- **Breaks:** the Done-when box, reference behavior, contract or measured
  performance baseline the finding violates;
- a failure scenario: the inputs or state that lead to a wrong output, crash
  or regression;
- the fix;
- **Ran** or **Reasoned**, with what was run.

Then **What I ran**: each command, test or probe, what it ran on (GPU model,
reference version, build) and its result, skips included. Then **Not
established**. With no findings, say "No findings" and list what you checked.

## Receiving findings

A finding is a claim, whoever reports it. A blocker or major is fixed in
the implementation branch. A minor or nit becomes a follow-up issue by default: it
never starts a commit, a round or a verify, and agents lean toward fixing more
than the change needs, so filing is the default. The implementer may ask the
lead to fix one in the implementation branch when that costs cuGeo less than an issue.
The lead approves only a change of a few lines with no change of behavior. The
fix starts no review pass, and the fix-round record names it in one line:
`Quick fix: <finding>, <file:line>`. A finding that names nothing it breaks is
at most minor. Use this skill's severity for every finding. Confirm the
finding before acting. Where practical, add a test that fails before the fix
and passes afterward. Describe the fixed finding in the commit message.
Record a rejected finding with the reason and evidence in a note on the issue.
Search the touched code for other instances of the same defect and fix them.
File a separate issue for a site outside the change.
