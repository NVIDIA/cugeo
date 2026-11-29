---
name: cugeo-docs-writing
description: Write or revise cuGeo user and contributor documentation. Use for Python, SQL, SDK guides, tutorials, reference, and explanations. Use cugeo-docs-review for documentation reviews.
---

# cuGeo docs writing

Write for a reader who needs to complete a task or understand a question. Use a
plain, direct, concrete voice: say what happens, which component does it and
when, in the fewest words that keep it clear.

## Read before drafting

Read the [documentation site guide](../../../docs/site/README.md) and the
instructions for the library you are changing. For tutorial structure, see
the [Geometry SQL join](../../../cugeo-geometry/docs/site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md)
or [Raster first read](../../../cugeo-raster/docs/tutorials/first-read.md).

Identify the reader, task or question, expected result, and primary Diataxis
type. Keep that brief private unless the user requests an outline or plan.

## Ground and explain

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../AGENTS.md#architecture-rules), "Keep it simple")

Inspect the relevant public interface, implementation, tests, and nearby docs
before stating behavior. Follow repository source-identity and evidence rules.
Keep implemented, tested, qualified, and production-approved claims distinct.

A page states what exists. It holds no plan, step list, list of upcoming work, status
ledger or dated checkpoint. A plan is a milestone in the issue tracker, whose
description holds its goal and shared decision and whose issues each hold one
piece of work; planning notes are notes on the issue.
Record reviews, fixes and measurements in the issue's Markdown notes. A
page is self-contained. State the gap, reason or condition behind a tracker
reference. Cite an upstream project's issue by its public URL or
`owner/repo#N`. Write an all-digit hex colour as `rgb()` and give an anchor a
name.

Use the examples for pacing, structure, and explanation. Their subject matter
does not establish cuGeo behavior. Read engineering records for facts while
writing in the reader's vocabulary.

Start with a concrete task or situation. Introduce the mechanism when the
reader needs it, work through an example, and explain its consequences.
Connect steps by stating what one produces and the next consumes, not with
framing sentences.
Place conditions, copies, units, memory use, synchronization, and limitations
where they affect the reader's action. Use details appropriate to the audience
and preserve the existing source format and linking conventions.

## Review and validate

Use [cugeo-docs-review](../cugeo-docs-review/SKILL.md) for human-documentation
reviews, including review-only requests. The [Sphinx site guide](../../../docs/site/README.md)
owns the site's audience.

Apply the editing and validation checks above. Use existing doc builds
and checks when available; do not introduce a toolchain merely to enforce a
writing preference. Test examples when practical and proportional, and
only the code blocks ([cugeo-test-writing](../cugeo-test-writing/SKILL.md)
"Documentation"). Report
what changed, the checks performed, and any material unverified behavior.
