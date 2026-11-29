---
name: cugeo-test-writing
description: Rules and review checklist for cuGeo tests in every library. Load before writing, changing, or tiering a test in any suite, and before reviewing a change that adds or edits tests, oracles, fixtures or test registration.
---

# cuGeo test writing

A test fails when a change breaks a result, contract or guarantee that a user
or host engine relies on, and passes on every change that does not. The
repository's [AGENTS.md](../../../AGENTS.md#correctness) "Correctness" rules
apply as well.

Read the library's development and test documentation for its reference,
supported surfaces, inputs, error codes, test registration and tiers.

## Writing checklist

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../AGENTS.md#architecture-rules), "Keep it simple")
- **Surface.** Drive the highest public surface that reaches the behavior.
  Unit-test an algorithm only against an independent oracle, and never
  unit-test wiring.
- **Oracle.** Expected values follow the
  [independent-oracles rule](../../../AGENTS.md#correctness); a brute force or
  model computed from the inputs may also run inside the test. Checked-in
  expectations change only through their generator, or as the rule's stored
  data. A model of the code under test, or one that reads the same
  intermediate state (the same built index), is not independent of that state:
  pair it with an oracle computed from the inputs.
- **Fakes.** Run the real runtime and libraries. Fake only a boundary the
  product exposes and a test cannot otherwise provoke, such as an injected
  provider failure or an allocator the API accepts. Assert the documented
  outcome of each failure: a rollback releases everything; a quarantine keeps
  the buffers, references and pending host state it must keep until
  recovery, and releases them after it. Assert ordering invariants that
  matter for safety (no destroy before the synchronization after the last
  launch), never an exact call sequence.
- **Inputs.** Cover NULL and EMPTY of each accepted kind, duplicates,
  boundaries, degenerate and mixed shapes, and the sizes that switch code
  paths. Run each case through its delivery modes. Force a size-dependent
  path with a budget or option, not with an input that grows with the GPU; a
  memory-gated test must fit the gate GPU. Toy inputs only isolate a failure.
- **Assertions.** Each one names the user-visible result, documented contract
  or guarantee it protects. Compare full results, with payload, duplicates
  and NULLs, before counts. No exact internal counts, hook counters, call
  orders, layouts, plan or selection strings, profile events, telemetry,
  timing or retain counts unless a contract documents them; then cite it in
  the test. A path-reached guard is `!= 0`. No hand-maintained case counts:
  the manifest's check owns completeness, and the test runs every case the
  manifest lists. Assert only what the producer guarantees: never
  the payload under a NULL row or a mask's padding bytes; leave their
  initialization to `compute-sanitizer --tool initcheck`.
- **Determinism.** Compare unordered results as bags. Accept any
  tie-completing set under a limit. Compare floats with the contract's
  stated tolerance, exactly where the contract is exact; an oracle of
  computed coordinates states a small tolerance and never demands the
  reference's last bits. Fix random seeds or
  print them. No wall-clock assertions. An intermittent failure is a defect;
  a gate's retry after a timeout does not excuse it.
- **Lifetimes.** Assert what a caller relies on: values stay readable after
  the caller releases its handles; after the last release each owner ran once
  and the accounted memory is back to its baseline. Leave unasserted what the
  API leaves unspecified, such as when an owner runs while a result is live.
- **Streams.** Write device inputs on the stream the call waits on, or
  record an event after the writes and pass it to the call. A pageable
  `cudaMemcpy` or a `cudaMemset` runs on the legacy default stream, which a
  non-blocking stream does not wait for.
- **Errors.** Decide the outcome by code: status, error kind, stage, layer or
  refusal class, never by a phrase. Then check what the diagnostic must name,
  derived from the input and the library's contract, as named items. For
  parity with the reference compare with the code or message recorded from
  it, never a hand-written string. An internal-failure status
  is never expected. Keep invalid-semantics tests apart from capability-gap
  tests.
- **Documentation.** A documentation test runs the docs' code blocks, the
  examples a reader copies and runs. No test asserts what the prose says:
  its wording, terms, required sentences or where a name may appear. People
  and the docs-review skill judge the prose; the Sphinx build with `-W` and
  its internal link check catch broken markup, references and links. A page
  rendered by a generator is tested through the generator, against the code
  that is its authority.
- **Can fail.** Change at least one expected row and see the test fail. On a
  [deep path](../cugeo-code-review/SKILL.md#deep-paths), also mutate the lines
  the tests of each Done-when item guard and explain each survivor; break by
  hand what the mutation tool cannot reach (flip a boundary, drop NULL
  handling, return one row fewer), and report each mutation and its result. A
  missing optional service prints `SKIP <reason>` and exits 77, and a runner
  reports it as a skip, never a pass. Never `|| true`. Grade every route
  against the reference, not against another route of the library, unless the
  contract is transparency and the base route has its own oracle check. Every
  case a binary defines runs in some registered entry, or is deleted with any
  claim that it covers something. Name skipped tests in your report. A test
  that may skip, and an entry that needs a host tool, is registered as the
  library's test membership requires.
- **Rewrites.** A rewritten test keeps every check of the behavior it exists
  for (order contracts, row identity, cross-mode equality); it drops only the
  assertions on internals.
- **Tier.** State the tier: every merge, nightly or on demand. Sweeps,
  repeats, full fault-injection matrices and performance checks go nightly
  with a small representative case in the merge tier. Undeclared is merge.

## Review checklist

Apply to every change that adds or edits a test, oracle, fixture generator or
test registration. Report each finding with file:line, the item it breaks and
a fix, ranked blocker, major, minor:

- **Blocker:** a test that cannot fail, or that passes when it skipped.
- **Major:** a wrong or non-independent oracle, an assertion on internals or
  on documentation prose, a
  rewrite that drops a check of the behavior the test exists for, a flaky
  comparison.
- **Minor:** a missing tier, input class or delivery mode, or a missing
  contract citation.

1. The test drives a public surface that a gate suite runs, or a unit with an
   independent oracle.
2. Expected values come from the reference, another independent engine, or a
   brute force or model computed from the inputs. Where the change alters
   checked-in expectations, their generator was rerun and its `check` passes, or
   the new stored data came with its manifest.
   Nothing compares the library with itself where a reference exists.
3. Every fake sits at a boundary the product exposes and the test cannot
   otherwise provoke. Failure cases assert their documented outcome, rollback
   or quarantine; no assertion reads an exact call sequence.
4. Inputs include NULL, EMPTY, duplicates, boundaries and degenerate shapes
   where the operation accepts them, and the sizes that select other paths.
5. Cases run through the delivery modes the work can take.
6. Each assertion protects a result, documented contract or guarantee; any
   assertion on a count, telemetry, layout, plan string, profile, timing or
   lifetime cites the contract that states it.
7. Ordering, ties and floats follow the determinism rules: bags where
   unordered, the tie rule under a limit, the contract's tolerance, fixed
   seeds, no timing.
8. Outcomes are classified by status, error kind, stage, layer or refusal
   class. Message text is checked only for items the library's contract
   requires the diagnostic to name, derived from the input, or for parity
   with text recorded from the reference. Invalid-semantics tests stay apart
   from capability-gap tests.
9. The test fails when the behavior breaks: no skip that reports pass, no
   `|| true`, no exit 0 on a missing service, no registered-but-unrun case.
10. The tier is stated, and a slow, repeated or exhaustive check has a merge
    tier representative and its full form in nightly.
11. The change runs the test it adds, and its report names what ran and what
    skipped.
