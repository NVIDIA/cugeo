<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent workflow

Use the <a href="../agent-workflow.html">shared agent workflow</a> to find and
claim an issue, create a worktree, request a review, and record the result.
Use the `cugeo-orchestration` skill in `.agents/skills/` at the repository
root to coordinate implementer and reviewer sessions.

## Build and test

From your worktree, follow {repo}`Run development checks <docs/implementation/development-checks.md>`
to install the Python and Rust toolchains and choose the checks for your
change. To exercise live geometry paths, use that guide's native build
and fixture setup. Give the reviewer the exact commit and the focused commands,
then record each command, result, and skip in the issue.

The geometry tests compare against stored PostgreSQL and PostGIS answers.
Use `uv run python tools/oracle_manifest.py verify` from `cugeo-geometry/`
to check the stored answers against their manifests. Use
`tools/gpu_run` for direct test commands on a shared GPU.
