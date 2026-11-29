---
name: cugeo-issue-writing
description: Format, labels, status lifecycle and implementer tier for cuGeo Markdown issues in every library. Load before writing, splitting, relabeling or triaging an issue, and when an issue arrives as your implementation brief.
---

# cuGeo issue writing

An issue is a brief: the implementer, usually an agent, starts from it with no
other context. It states one deliverable, the evidence for it, the outcome that
closes it and how that outcome is checked. Write it in the
[cugeo-docs-writing](../cugeo-docs-writing/SKILL.md) style: say what happens,
which component does it and when. Use
[`python3 tools/markdown_issues.py`](../../../docs/site/markdown-issues.md).
Every write previews its changes until `--apply`. Create an issue with
`python3 tools/markdown_issues.py create --title T --body-file F --label L --apply`.
Repeat `--label` for each label.

## Sections

The body holds these sections, in this order; leave out Decision, Design and
Options when they do not apply.

- **Problem.** The defect or gap and why it matters, in user-visible terms:
  the query, operation or workflow, what cuGeo does, and what the reference
  or the user needs. For a refusal, name its class and code.
- **Evidence.** The heading names the commit the issue was written at:
  `## Evidence (at BASE_SHA)`. Then `path:line` or `path:start-end`
  references, from the repository root, that resolve in a fresh clone at that
  commit, each with the symbol and what it does there. A measurement states
  the GPU, whether it was idle or shared, the tool, the configuration that
  sets the result (budget, page capacity, scale factor) and what it counts or
  times; it supports only the cause it attributes.
- **Decision** or **Design.** A decision already made, stated as the rule the
  implementer follows, with the reason that settles it, so that the
  implementation does not reopen it. Design holds the interface and component
  changes the decision implies.
- **Options.** Only while a decision is open: each option with its
  consequences.
- **Done when.** Checkboxes, each one testable and naming one outcome: a test
  that passes, a measurement that reaches a stated value, a contract file that
  states a rule. No "investigate", "improve" or "either X or Y"; an either/or
  is an open decision and belongs under Options. A performance box names the
  end-to-end outcome; a guard on other rows tolerates small fixed costs
  ([AGENTS.md](../../../AGENTS.md#performance)).
- **Not now.** What the issue deliberately does not build, such as generality,
  hardening, options or inputs nobody sends yet, each with the follow-up it
  would need; `None.` when nothing is left out.
- **Validation.** The command or suite that checks each box, the independent
  oracle (the library's reference, for PostgreSQL and PostGIS its stored
  outputs; a generator built on it; another engine or a model computed from the
  inputs), and the tier (`merge`,
  `nightly` or `on-demand`).
- **Read first.** The files that prime the implementer for this issue and
  nothing else: the contributor guide and READMEs for the components it touches, the contract
  files it changes or relies on, and the skills that apply, each with the
  section that matters.
- **Depends on.** Issue numbers, each with what it supplies, or `None.` Each
  one is also an "is blocked by" link on the issue:
  `python3 tools/markdown_issues.py link <iid> --blocked-by <dependency> --apply`.
- **Filed as.** One line: the status the writer filed the issue in and its
  reason class from [Triage or ready](#triage-or-ready), such as
  "`ready`: a defect against the reference oracle" or "`triage`: a change to
  a public interface".

## Writing rules

- **Terse.** Issue bodies and notes follow the
  [terse style](../../../docs/site/agent-workflow.md#terse-tracker-text).
- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../AGENTS.md#architecture-rules), "Keep it simple")
- **Ask what it does not need yet.** Before filing, check the Design and Done
  when against the rule above: they ask for what users need now, the performance
  target included ([AGENTS.md](../../../AGENTS.md#performance)), and the rest
  goes under Not now. A simpler approach counts only when it meets the same
  Done when.
- **Plans live in the tracker.** A plan is a milestone: its description holds
  the goal and the decision its issues share
  (`python3 tools/markdown_issues.py milestone-create TITLE --description D --apply`),
  and each piece of work is its own issue in it. No repository document holds
  a plan, step list, list of upcoming work, status ledger or dated checkpoint
  ([AGENTS.md](../../../AGENTS.md#start-here)).
  A planning note (a finding, a narrowed scope, a decision reached in a
  session) goes on the issue as a note. Record reviews, fixes and measurements as
  notes on the issue or in the relevant commits.
- **Milestone priority.** A milestone's title starts with its priority tag,
  `[SS]` (showstopper), `[P0]`, `[P1]`, `[P2]` or `[P3]` (icebox), set with
  `python3 tools/markdown_issues.py milestone-update TITLE --priority TAG`. A milestone
  with no tag is unprioritized. The lead sets `[P1]` to `[P3]`; `[P0]` and
  `[SS]` are on the
  [maintainer list](../../../docs/site/agent-workflow.md#maintainer-list).
  Name a milestone by its title without the tag, so a retag changes no
  reference.
- **Backlog is the icebox.** A `priority::P3` issue goes in the Backlog
  milestone, the one tagged `[P3]`, never in an active milestone or in none;
  an issue in an active milestone is `priority::P2` or higher. Promoting a
  Backlog issue raises its priority and moves it into an active milestone in
  the same `python3 tools/markdown_issues.py update`; demoting one does the reverse.
  `python3 tools/markdown_issues.py` refuses a create or update that leaves either half
  undone. Labels are how Backlog issues are found, so each carries its
  `lib::`, `area:` and `type::` labels and a descriptive title.
- **Milestone focus.** A working milestone holds only work that serves its
  goal. A new `priority::P2` issue outside that goal goes to a thematic
  `[P2]` milestone, and a new `priority::P3` issue to Backlog.
- **Present tense, no history.** State what the code does at the evidence
  commit. No narrative of how the problem was found, no "previously", "now",
  "no longer", train, lane or review names, and no local paths, branch names
  or untracked files. Name a run by its commit and hardware.
- **Invalid is not unsupported.** An issue about invalid semantics
  (the reference rejects the input, and cuGeo must raise the same error)
  and an issue about a capability gap (cuGeo refuses what the reference
  answers) are separate issues with separate tests. A gap's Done when names one outcome:
  the query runs on the GPU and matches the reference, or the refusal carries
  a stated class and code. Choosing between them is a decision.
- **Codes, not messages.** Name the refusal class, the native status or the
  error code the reference records. Quote message text only as a log
  excerpt in Evidence, never as a Done when.
- **One issue, one deliverable.** An issue has a start and an end: it closes
  with one change that is reviewed and merged alone. A change that cannot be
  split, such as an interface with its callers and mirrors, may share a
  branch and review with related issues
  ([Grouping issues](../../../docs/site/agent-workflow.md#grouping-issues)).
  Each keeps its own Done when. Link an issue that needs another's result
  with `link ISSUE --blocked-by OTHER --apply`. Link related issues with
  `link ISSUE --relates-to OTHER --apply`. An issue closes on its own work.
- **Decisions.** An issue that meets a [triage criterion](#triage-or-ready)
  is filed in `status::triage`, with Options while its decision is open; an
  issue whose implementer stops on a decision returns to `status::triage`
  ([decision boundary](../../../docs/site/agent-workflow.md#decision-boundary)).
  A `type::design` issue's deliverable is the decision: it
  closes when the decision is recorded where the code it governs lives and
  its implementing issues are filed. Any other issue gets its decision as a
  note (`python3 tools/markdown_issues.py note`), a lead's in the
  [lead decision note](../../../docs/site/agent-workflow.md#lead-decision-note)
  form, folded into the body under Decision
  (`python3 tools/markdown_issues.py update --body-file`), with Options removed; it then moves
  to `ready`, or to `blocked` while one of its "is blocked by" issues is open.
- **Title.** The defect or the outcome, with the operation or component:
  "Read KNN ranked page boundaries once per batch".

## Triage or ready

The writer files an issue in `status::triage` when it needs a decision, and
otherwise in `status::ready`, or in `status::blocked` when one of its "is
blocked by" issues is open. The Filed as line records the reason class. The
lead decides a `triage` issue, unless its question is on the
[maintainer list](../../../docs/site/agent-workflow.md#maintainer-list); then
the issue carries `decision::maintainer` and waits for the maintainer.

File it in `triage` when any of these holds:

- a design or a new capability, or a change to behavior or semantics;
- a change to a public interface, ABI, package, file format or name;
- a new dependency or a toolchain change;
- ownership moving between components or libraries;
- a change to a rule, a guide or the workflow;
- a proposed `priority::P0` or `priority::showstopper`, whose urgency the
  maintainer confirms;
- the writer is unsure.

File it in `ready` when none of those holds and the expected result is
already settled, as one of:

- a defect against the reference oracle or a documented contract: a wrong
  result, a crash, a leak or a sanitizer report;
- a performance regression against a recorded baseline;
- a test or tooling gap;
- a follow-up that implements a recorded decision;
- a cleanup the guides already require.

The lead's decision that moves a `triage` issue to `ready` confirms its Not
now section, or moves items between it and Done when, in its lead decision
note.

A decision found while the issue is implemented follows the same test; the
[decision boundary](../../../docs/site/agent-workflow.md#decision-boundary)
says when the implementer continues and when the issue returns to `triage`.

## Status lifecycle

| Status | Set when | Set by |
| --- | --- | --- |
| `triage` | The issue is filed and meets a triage criterion, or its implementer stops on a decision; or it is open with no status label | The writer on filing; the orchestrator, or the implementer working alone, on a stop; `sync` for an issue with no status label |
| `ready` | The issue is filed and meets a ready criterion with no open "is blocked by" issue; a triage issue's decision is recorded; or no rule below holds any longer | The writer on filing; the lead or the maintainer, with the decision, from `triage`; `sync` |
| `blocked` | The issue would be ready, but one of its "is blocked by" issues is open or it waits on an external fix | The writer on filing; `sync` while an "is blocked by" issue is open |
| `in-progress` | The checkout has an `agent/<iid>-*` branch or remote-tracking ref, or the issue has an assignee | `sync` |
| `review` | The issue records an active review reference | `sync` |
| none | The change merges and the issue closes | `sync` removes any left |

`python3 tools/markdown_issues.py sync --apply` derives status from the
Markdown records and local branches. It preserves triage while a decision
is open. Keep the review reference in place through the fix rounds. Clear
it with `update ISSUE --review none --apply` if review ends before landing.

## Labels

Every issue carries one `priority::`, `status::`, `type::`, `lib::` and
`impl::` label.
Every issue carries one `area:` label for each component the change touches;
the shared areas are below. Choose the status from
[Triage or ready](#triage-or-ready) and set the other labels when filing. A
capability gap is `type::feature`. An issue whose question was decided or waits
for a decision carries one `decision::` label
([decision boundary](../../../docs/site/agent-workflow.md#decision-boundary)).

| Label | Value | Meaning |
| --- | --- | --- |
| `priority::` | `showstopper` | Blocks a release or makes cuGeo unusable; drop everything |
| | `P0` | Must fix: wrong results, or blocks a milestone's critical path |
| | `P1` | Planned work |
| | `P2` | Do when convenient |
| | `P3` | Icebox: not planned; lives in the Backlog milestone |
| `status::` | `triage` | Needs a decision before work can start |
| | `ready` | Fully specified and unblocked |
| | `in-progress` | Someone is working on it |
| | `review` | Implemented; under review |
| | `blocked` | Waits on an open "is blocked by" issue or an external fix |
| `decision::` | `lead` | The lead decided its question; the lead decision note holds it |
| | `maintainer` | Its question is on the maintainer list; the maintainer's queue |
| `type::` | `bug` | Wrong result, crash or broken behavior |
| | `cleanup` | Removal, rename or restructuring without new behavior |
| | `design` | Design decision or investigation |
| | `docs` | Documentation |
| | `feature` | New capability |
| | `perf` | Performance work |
| | `test` | Tests and oracles |
| `lib::` | `shared` | The repository root: shared workflow, tools, skills and configuration |
| | `geometry` | cugeo-geometry |
| | `proj` | cugeo-proj |
| | `raster` | cugeo-raster |
| `area:` | `ci` | CI pipelines and jobs |
| | `docs-site` | Human-facing Sphinx documentation site |
| | `tools` | Checks, generators, oracles and evidence writers: the root `tools/`, and a library's `tools/` and `tests/` |

## Implementer tier

The `impl::` label recommends how much implementation effort the lead
should assign in the contributor's harness. Set one recognized label
using the criteria below. Record a changed assignment in the issue's notes.

| Label | Choose when |
| --- | --- |
| `impl::middle` | Every one of: host code only (Rust, Python, SQL, planner, tools, or native admission and planning on the host), a well-defined Done when, an existing pattern to follow, and a strong independent oracle (the reference's rows or a deterministic check). The work may span components, such as Rust and native admission changed together. No device code, and no ABI, engine contract, ownership, lifetime or concurrency change |
| `impl::middle_fast` | Work that meets every `impl::middle` criterion and is mechanical: applying a settled rule across files, regenerating outputs, or a fix whose result a deterministic check decides. The same model as `middle` at lower effort |
| `impl::strong_medium` | Well-scoped work that changes device code following an existing pattern, touches a contract lightly, or is host work without an existing pattern or a strong oracle |
| `impl::strong_high` | The design is the hard part: a new kernel family, a device-code correctness defect, an engine contract or ABI change, memory ownership, lifetimes or concurrency, or an interface an outside engine consumes |
| `impl::frontier` | Novel exact or robust geometric algorithms, numerical-envelope or byte-identity proofs, or redesigns across layers |
| `impl::lightweight` | Bounded supporting work, such as gathering file locations or summarizing a fixed set of logs; no independent implementation lane |

- For implementation, the highest level with a matching criterion wins. An
  issue that fails a `middle` criterion and matches no other level is
  `impl::strong_medium`. `lightweight` does not lower those criteria.
- Among the `middle` levels, mechanical work is `impl::middle_fast` and other
  work is `impl::middle`; the two share every other criterion.
- A contract change is light when it adds an admitted case or states behavior
  the code already has. It is an engine contract change when it changes what
  a contract file or a public C header promises; the library documentation names
  the contract files.
- A concurrency change adds or changes ordering between streams, threads or a
  running job and its caller. Fewer host synchronizations on one stream are
  not one.
- A `type::design` issue is at least `impl::strong_high`.
- When in doubt, pick the higher tier. Every tier gets the same review. The
  label is a recommendation; the orchestrator may override it.

## Receiving an issue

Read the Read first files, then the Evidence at the stated commit; when a
line has moved, find it by its symbol. Follow the Decision. A question the
issue leaves open follows the
[decision boundary](../../../docs/site/agent-workflow.md#decision-boundary):
decide one that the oracle, a contract, a recorded decision or the guides
settle, and stop on any other. The work
is done when every Done when box holds; report each Validation command, what
it ran on and what skipped, as [AGENTS.md](../../../AGENTS.md#correctness)
"Report what was checked" requires.
