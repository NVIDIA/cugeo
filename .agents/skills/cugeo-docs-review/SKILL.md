---
name: cugeo-docs-review
description: Review cuGeo human documentation for correctness, readability, audience and placement, and the reader need it serves. Use for documentation reviews and the documentation portion of mixed changes; use cugeo-docs-writing when drafting or revising.
---

# cuGeo docs review

Load [cugeo-docs-writing](../cugeo-docs-writing/SKILL.md) for the writing
conventions and examples. The [Sphinx site guide](../../../docs/site/README.md)
describes the site's audience.
Review substance here; use [cugeo-code-review](../cugeo-code-review/SKILL.md)
for scope, depth, independence, rounds, severity and result format, and
[cugeo-orchestration](../cugeo-orchestration/SKILL.md) for lifecycle and
result notes.

## Review method

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../AGENTS.md#architecture-rules), "Keep it simple")

Keep the reviewed worktree unchanged. Identify the intended reader, their task
or question, expected result and primary Diataxis purpose: tutorial, how-to,
reference or explanation. Read the page in its navigation context, then trace
its claims and examples to current public interfaces, implementation and tests.
Assess all four criteria, using the page's purpose to decide which details
matter:

1. **Correctness.** Check API names, commands, inputs, outputs and contracts
   against source and executable evidence. Check prerequisites, limits, units,
   CRS, errors, ownership, copies and synchronization where they affect the
   reader's action. Distinguish implemented, tested, qualified and released
   behavior. Run examples and the applicable documentation build and link
   checks when practical; identify skipped execution and unverified claims.
   Tests cover only the docs' code blocks, so this review is the check on the
   prose: never ask for a test of its wording, terms or sections.
2. **Readability.** Use concrete actors and actions, consistent technical terms
   and connected explanations. Remove marketing-speak, LinkedIn-style slogans,
   eyebrow headings that merely label or promote the following heading, and
   verbosity that adds no useful fact. Headings name a topic or task. Take
   inspiration from STE100's clear, consistent technical language without
   requiring STE100 conformance, dictionaries or sentence-length ceilings.
3. **Placement and audience.** Check that the page belongs with its owning
   library and suits its reader and Diataxis purpose. Follow prerequisites,
   steps, verification and next steps in order; check navigation and links.
   Keep execution ledgers and internal orchestration details out of user pages
   unless their audience needs them. Contributor workflow can serve a human
   reader.
4. **cuGeo need.** Identify the actual reader task, question or useful contract
   the content serves and the grounded reason each section belongs. Flag
   generic filler or detail unrelated to that need. A page need not sell
   cuGeo or add benchmarks to justify its existence.

## Findings and evidence

Report a finding only when you can explain a concrete reader impact, such as a
command that fails, a misleading contract, a missing prerequisite or an
explanation the intended reader cannot follow. A different phrasing you prefer
is not a defect. Give file:line, the rule or source that establishes the
problem, the reader impact and a concrete fix, using the shared review format.

State which criteria were assessed, the sources inspected, what ran, skips and
what was not established. With no supported findings, say so. Keep probe and
execution evidence in scratch output and the result note, not in documentation
or reusable skill examples. Report present gaps as facts; plans belong in the
tracker.
