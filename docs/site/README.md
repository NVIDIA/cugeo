<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Documentation site

The Sphinx site is for human readers: users, integrators and contributors.
Implementation-agent contracts and instructions stay with their existing
repository owners.

The Sphinx sources of the root of cuGeo's documentation site. The root holds
the pages that belong to no library: the index, which describes each library
and links to its documentation, install steps and API reference; the
[integration examples](integration-examples/index.md), which combine
libraries; and the agent workflow every library follows.

Each library builds its own site into a section directory of the root's
output. `libraries` in [`conf.py`](conf.py) is the one list of sections: it
maps each section directory to the library's Sphinx sources, relative to the
repository root. A library without Sphinx sources has no section; the index
links to its Markdown documentation with the `repo` role. The root's `library`
role links to a section's index, as in ``{library}`cuGeo geometry <geometry>` ``,
or to a page of the section, without `.html`, as in
``{library}`Supported SQL <geometry/reference/supported-sql>` ``. A section
that `libraries` does not list fails the build.

`redirects` in `conf.py` maps page paths of the root to pages of a section.
The root build writes a page at each such path that sends the browser to its
target. Its keys are the URLs cugeo-geometry's pages had when its site was
published at the root.

## Write pages

Follow the [cugeo-docs-writing skill](../../.agents/skills/cugeo-docs-writing/SKILL.md).

## Library landing pages

Each library index presents Tutorials, How-to guides, Reference and Explanation
in a Sphinx Design grid. Use MyST fenced directives with `grid` arguments
`1 1 2 2` and `:gutter: 3` for one column on narrow screens and two on wider
screens. Each `grid-item-card` has a short library-specific description and a
few links to existing pages. Preserve the introduction, scope, prerequisites,
qualification statements and useful navigation outside the grid.

For a card with several destinations, use ordinary Markdown links in its title
and body. Omit `:link:`: its whole-card overlay covers body links. Link an
existing section index from the title when one exists; otherwise use a plain
title and link the relevant pages in the body. A card with one destination can
use a linked title or `:link:` with `:link-type: doc`; with a whole-card link,
keep topic bullets as plain text. Create no empty section index for URL symmetry.

For example, geometry's how-to card uses this MyST markup:

`````markdown
````{grid} 1 1 2 2
:gutter: 3

```{grid-item-card} [How-to guides](how-to/index.md)

Query files or build and use native libraries.

- [Query your own files](how-to/query-your-own-files.md)
- [Run SQL with sx-query](how-to/run-sql-with-sx-query.md)
- [Build and use native libraries](how-to/index.md#build-and-use-native-libraries)
```
````
`````

The shared `docs` dependency group supplies `sphinx-design`. Each library's
`conf.py` registers `sphinx_design`; the existing NVIDIA theme styles the site.

## Build and validate

The `docs` dependency group of cugeo-geometry holds the toolchain. Build the
whole site from the repository root:

```bash
uv run --project cugeo-geometry --locked --only-group docs python cugeo-geometry/tools/docs_site.py build/docs-site
```

`docs_site.py` builds the root into `build/docs-site` and then each section
`libraries` lists into its directory, with `-W`, so every build must stay
warning-free. The output must be absent, empty, or a Sphinx build with a root
`.buildinfo` marker. The tool refuses symlink paths, checkout or source paths,
tracked files and non-empty unmarked destinations. It removes an admitted
output directory before building. Removing a populated output inside a Git
checkout requires Git to check for tracked files; a missing Git fails the build.
A reused output therefore contains only the current
site. It fails when a build fails, when the root or a section has no
`index.html`, or when a link between pages of the built site names a missing
page or anchor, including a `library` link or a redirect target. It also fails
when the built site has no page or its pages hold no link to check. It does
not check external links. Open `build/docs-site/index.html` to read the result.
The v0.1 source release includes the Markdown sources and local build instructions.

[Check documentation examples](example-validation.md) gives the host and GPU
commands, build reuse rules and coverage report.

## Root landing page

The landing page uses `_includes/orbit.html` for its introduction and waypoint
links, `_static/orbit.svg` for the illustration, and `_static/landing.css`
for its layout. The waypoints link to library sections in `index.md`, where
the `library` and `repo` roles resolve the documentation links. At narrow
widths the waypoints appear as a list below the illustration. The layout
override in `_templates/layout.html` applies only to the root index; other
pages retain the theme's navigation.
