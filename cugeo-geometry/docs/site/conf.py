# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sphinx configuration for the cuGeo documentation site.

Build from the project root (``cugeo-geometry/``) with the README's command.
Links into the repository use the ``repo`` role, whose path is relative to the
project root (``../`` reaches the repository root) and which resolves against
``CI_PROJECT_URL`` and ``CI_COMMIT_SHA`` in GitLab CI and to a ``file:`` URL
of the file in this checkout elsewhere.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

project = "cuGeo"
author = "NVIDIA Corporation"

extensions = ["myst_parser", "sphinx.ext.extlinks", "sphinx.ext.doctest", "sphinx_design"]

source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["README.md", "_build", "_generated", "**/_generated"]

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

_repo_url = os.environ.get("CI_PROJECT_URL")
_repo_ref = os.environ.get("CI_COMMIT_SHA", "main")
_repo_base = f"{_repo_url}/-/blob/{_repo_ref}/cugeo-geometry/" if _repo_url else f"{ROOT.as_uri()}/"
# extlinks %-formats the URL template, so the base's own percent-escapes are doubled.
extlinks = {
    "repo": (_repo_base.replace("%", "%%") + "%s", "%s"),
}

html_theme = "nvidia_sphinx_theme"
html_static_path = ["_static"]
html_title = "cuGeo"
html_theme_options = {"public_docs_features": False}
html_show_sourcelink = False
