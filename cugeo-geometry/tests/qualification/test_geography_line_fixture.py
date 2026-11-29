# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity and registration of full-pair LineString geography oracles."""

import test_geography_arc_fixture as base
import geography_line_fixture
from pre_commit_checks.geography_line import CHECK


class GeographyLineFixtureTests(base.GeographyArcFixtureTests):
    fixture = geography_line_fixture
    registration = CHECK
    output = "sdk.tsv"
    sealed_outputs = ["sdk.tsv", "inputs.json", "capture.sql", "rows.jsonl", "manifest.json"]
