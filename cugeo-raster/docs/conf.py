# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sphinx sources for the published cugeo-raster section."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

project = "cugeo-raster"
author = "NVIDIA Corporation"
extensions = ["myst_parser", "sphinx.ext.extlinks", "sphinx.ext.doctest", "sphinx_design"]
source_suffix = {".md": "markdown"}
root_doc = "index"
include_patterns = [
    "index.md", "tutorials/*.md", "how-to/*.md", "reference/*.md",
    "explanation/*.md", "geolocation.md", "python-api.md", "cpp-api.md", "capabilities.md",
    "raster-writing.md", "memory-layout.md", "pixel-contract.md",
    "device-read.md", "product-demos.md",
    "guide/**/*.md",
]
exclude_patterns = ["**/_generated"]
myst_heading_anchors = 3
_repo_url = os.environ.get("CI_PROJECT_URL")
_repo_ref = os.environ.get("CI_COMMIT_SHA", "main")
_repo_base = f"{_repo_url}/-/blob/{_repo_ref}/" if _repo_url else f"{ROOT.as_uri()}/"
extlinks = {
    "repo": (_repo_base.replace("%", "%%") + "%s", "%s"),
}
html_theme = "nvidia_sphinx_theme"
html_title = "cugeo-raster"
html_theme_options = {"public_docs_features": False}
html_show_sourcelink = False
