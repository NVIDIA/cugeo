# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sphinx configuration for the root of the cuGeo documentation site.

Build from the repository root with the README's command. The root holds the
pages that belong to no library; each library builds its own site into the
directory of its section, and the ``library`` role links to that section's
index, or to one of its pages, from here. ``libraries`` is the one list of
those sections; the ``library`` role and ``redirects`` warn, so a ``-W`` build
fails, when the section they name is not in it.
Links into the repository use the ``repo`` role, whose path is
relative to the repository root and which resolves against ``CI_PROJECT_URL``
and ``CI_COMMIT_SHA`` in GitLab CI and to a ``file:`` URL of the file in this
checkout elsewhere.
"""

import html
import json
import os
import posixpath
from pathlib import Path

from docutils import nodes
from sphinx.util import logging
from sphinx.util.docutils import ReferenceRole

ROOT = Path(__file__).resolve().parents[2]

# The site's library sections: the section directory, under this site's output, mapped to the library's
# Sphinx sources, relative to the repository root. the tools/docs_site.py script in cugeo-geometry
# builds each library into its output directory.
libraries = {
    "geometry": "cugeo-geometry/docs/site",
    "proj": "cugeo-proj/docs",
    "raster": "cugeo-raster/docs",
}

# Retired guide URLs map to published pages without the HTML suffix.
redirects = json.loads(Path(__file__).with_name("redirects.json").read_text(encoding="utf-8"))

project = "cuGeo"
author = "NVIDIA Corporation"

extensions = ["myst_parser", "sphinx.ext.extlinks", "sphinx.ext.doctest"]

source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["README.md", "_build"]

myst_heading_anchors = 3

_repo_url = os.environ.get("CI_PROJECT_URL")
_repo_ref = os.environ.get("CI_COMMIT_SHA", "main")
_repo_base = f"{_repo_url}/-/blob/{_repo_ref}/" if _repo_url else f"{ROOT.as_uri()}/"
# extlinks %-formats the URL template, so the base's own percent-escapes are doubled.
extlinks = {
    "repo": (_repo_base.replace("%", "%%") + "%s", "%s"),
}

html_theme = "nvidia_sphinx_theme"
html_static_path = ["_static"]
html_title = "cuGeo"
html_theme_options = {"public_docs_features": False}
html_show_sourcelink = False


def _warn(message, *args, **kwargs):
    logging.getLogger(__name__).warning(message, *args, **kwargs)


class LibraryRole(ReferenceRole):
    """``{library}`Title <section>``` links to the index of the section ``section`` of ``libraries``, and
    ``{library}`Title <section/page#anchor>``` to the page ``page`` of that section, without ``.html``, and the
    anchor when given. Warns when ``libraries`` has no such section; tools/docs_site.py's link check fails
    when the page or the anchor does not exist after the section builds."""

    def run(self):
        path, hash_, anchor = self.target.partition("#")
        section, slash, page = path.partition("/")
        if section not in libraries:
            _warn("library section %r is not in libraries (docs/site/conf.py)", section,
                  location=self.get_location())
        up = "../" * self.env.docname.count("/")
        uri = f"{up}{section}/{page if slash else 'index'}.html{hash_}{anchor}"
        return [nodes.reference(self.rawtext, self.title, refuri=uri)], []


_REDIRECT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to {uri}</title>
<link rel="canonical" href="{uri}">
<meta http-equiv="refresh" content="0; url={uri}">
<script>location.replace({script_uri}{keep_hash});</script>
</head>
<body><p>This page is at <a href="{uri}">{uri}</a>.</p></body>
</html>
"""


def _write_redirects(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    for page, target in redirects.items():
        if page in app.env.found_docs:
            _warn("redirect %r is a page of the root (docs/site/conf.py)", page)
            continue
        target_page, fragment_mark, fragment = target.partition("#")
        if target_page.partition("/")[0] not in libraries and target_page not in app.env.found_docs:
            _warn("redirect target %r is not a root page or in a library section (docs/site/conf.py)", target)
            continue
        uri = posixpath.relpath(f"{target_page}.html", posixpath.dirname(page) or ".") + fragment_mark + fragment
        out = os.path.join(app.outdir, f"{page}.html")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as file:
            file.write(_REDIRECT.format(
                uri=html.escape(uri),
                script_uri=json.dumps(uri),
                keep_hash="" if fragment_mark else " + location.hash",
            ))


def setup(app):
    app.add_role("library", LibraryRole())
    app.connect("build-finished", _write_redirects)
