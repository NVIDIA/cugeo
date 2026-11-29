---
name: cugeo-raster-docs-writing
description: Use to write or revise user-facing cugeo-raster Markdown documentation using the project's Diataxis and writing conventions. Use for tutorials, how-to guides, reference pages, explanations, page organization, and examples. Use cugeo-docs-review for documentation reviews with this extension for raster style. Do not use for internal decision records or benchmark evidence unless the user asks to apply the documentation style to them.
---

# cugeo-raster docs writing

This skill extends [cugeo-docs-writing](../../../../.agents/skills/cugeo-docs-writing/SKILL.md); load both.

Before writing or reviewing documentation, read the
[Raster docs instructions](../../../docs/AGENTS.md) for tutorial capture and
preview regeneration.

## Set the page contract

Identify:

- the intended reader;
- the single task or question;
- the result the page must produce;
- the primary Diataxis type: tutorial, how-to guide, reference, or explanation.

Keep supporting details on the page only when they help achieve its goal. Split
material that serves a separate goal or Diataxis type when a separate page
would make both paths clearer.

## Ground every claim

Inspect the relevant public API, implementation, tests, and nearby
documentation before stating behavior. Prefer current executable behavior over
old inventories or migration notes. Use public cugeo-raster terms and ordinary
raster, Rasterio, NumPy, CuPy, and CUDA language where accurate.

Do not infer support from a type name, prototype, planned feature, or isolated
benchmark. State uncertainty or a missing verification when the repository
does not establish a claim.

## Draft or revise

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- Lead with the action, answer, or outcome.
- Write the smallest complete path to the page's goal.
- Use ordered lists for procedures and bullets for prerequisites, choices,
  conditions, and outcomes.
- Keep examples small, runnable when practical, and based on the ordinary
  public API unless the page targets a lower-level interface.
- State copies, fallbacks, synchronization, host staging, allocations, limits,
  and unsupported behavior where they affect a decision.
- Use ASCII diagrams, never Mermaid.
- Preserve nearby Markdown and relative-link conventions. Do not change source
  formats unless the task requires it.

Remove throat-clearing, marketing claims, asides, duplicated conclusions,
unnecessary history, private shorthand, and sentences that combine several
concepts.

## Review

Use [cugeo-docs-review](../../../../.agents/skills/cugeo-docs-review/SKILL.md)
for documentation reviews. Load this extension with cugeo-docs-writing for
raster authoring and style requirements.

## Validate

cugeo-raster's published Sphinx section uses the canonical sources in `docs/`.
`docs/conf.py` selects published pages; advanced engineering records stay in
the repository and use the `repo` role from published pages. Build and validate
the complete site following the
[documentation site guide](../../../../docs/site/README.md).

Check every repository link and named path, symbol and command against the
checkout; the build checks links between published pages and their anchors.

Test code examples when the required runtime is available and the test is
proportional to the change. Apply the editing checks above.
