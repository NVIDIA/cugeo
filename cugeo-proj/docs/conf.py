# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build cugeo-proj's section with the repository's documentation environment."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

project = "cugeo-proj"
author = "NVIDIA Corporation"
extensions = ["myst_parser", "sphinx.ext.extlinks", "sphinx.ext.doctest", "sphinx_design"]
source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = [
    "**/_generated",
    "README.md",
    "usd-adapter.md",
    "rust-simt.md",
    "rust-simt-adapter.md",
    "crs-contract.md",
    # Build and engineering references stay with the source checkout.
    "architecture.md",
    "capabilities.md",
    "compatibility.md",
    "concurrency.md",
    "cpp-api.md",
    "operations.md",
    "packaging.md",
    "rectangle-certification.md",
    "_build",
]
myst_heading_anchors = 3
html_theme = "nvidia_sphinx_theme"
html_theme_options = {"public_docs_features": False}
html_show_sourcelink = False

_repo_url = os.environ.get("CI_PROJECT_URL")
_repo_ref = os.environ.get("CI_COMMIT_SHA", "main")
_repo_base = f"{_repo_url}/-/blob/{_repo_ref}/cugeo-proj/" if _repo_url else f"{ROOT.as_uri()}/"
# extlinks %-formats the URL template, so the base's own percent-escapes are doubled.
extlinks = {"repo": (_repo_base.replace("%", "%%") + "%s", "%s")}
