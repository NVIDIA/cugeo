# cuGeo documentation instructions

For user and contributor documentation, use
[cugeo-docs-writing](../../.agents/skills/cugeo-docs-writing/SKILL.md).

[Where things go](implementation/where-things-go.md#docs) assigns each kind
of page to a directory. The [site README](site/README.md) describes the
geometry site and its build; the [root site guide](../../docs/site/README.md)
describes the full site and its link check. Documentation tests cover code
blocks; review checks prose, and no test asserts its wording.

For build instructions, explain what is built, its dependencies and how to
verify it; link to the component README for its build recipe. When correcting
a fact on the site, correct the same fact in any README or AGENTS.md that
states it, in the same change.

Run the relevant [development checks](implementation/development-checks.md)
and site validation for the change.
