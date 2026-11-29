<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Documentation site

The Sphinx sources of cuGeo's documentation site. Pages are MyST Markdown,
grouped by Diataxis type: `guide/tutorial/`, `guide/how-to/`, `guide/reference/` and
`guide/explanation/`. Write and review them with the
[documentation guide](../AGENTS.md).

Build the site from the project root. The `docs` dependency group holds
only the documentation toolchain, so the build needs neither Rust nor CUDA:

```bash
uv run --locked --only-group docs sphinx-build -W --keep-going -b html docs/site build/docs-site
```

`-W` turns every warning into an error; the build must stay warning-free.
Open `build/docs-site/index.html` to read the result. The Pages job publishes
this site as a section of the site whose root is the repository's
`docs/site`; `libraries` in that site's `conf.py` names the section's
directory ([README](../../../docs/site/README.md)).

Link to a repository file with the `repo` role, for example
``{repo}`python/cugeo/geometry/README.md` ``. Its path is relative to the
project root, and `../` reaches the repository root. It resolves to the
project's GitLab blob at the built commit in GitLab CI, so the link works on
the published site, and to the file in the local checkout elsewhere. Link to
no issue of cuGeo's tracker: a page states a missing capability as a present
fact ([docs-writing skill](../../../.agents/skills/cugeo-docs-writing/SKILL.md)).
