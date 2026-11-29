<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Evidence lifecycles

`fixtures/` contains small deterministic inputs for schema and failure-path tests.
Fixtures do not claim hardware execution.

`.local-evidence/` is ignored.
Qualification, benchmark, resource, and comparison commands write there by default.
These machine-specific records are not committed.

`release/` is reserved for a separately authorized release process.
This repository does not populate that directory.

The 0.1.0 registry does not make release qualification claims.
Runtime execution does not depend on evidence files.
