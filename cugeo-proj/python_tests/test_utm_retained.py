# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable fixture guards and on-demand production inverse/height regression."""
import copy
import json
import os
from pathlib import Path

import pytest

from tools.cugeo_proj_dev.oracle import utm_retained as oracle
from tools.cugeo_proj_dev.qualification.utm_retained import height_check, main


@pytest.mark.parametrize("damage", [
    "empty", "missing_row", "unknown_schema", "unknown_status", "stale_inputs",
    "bad_height", "unavailable_height", "bad_grid", "corrupt_json",
])
def test_retained_fixture_fails_closed(damage, tmp_path):
    value = copy.deepcopy(oracle.load())
    if damage == "empty":
        value["rows"] = []
    elif damage == "missing_row":
        value["rows"].pop()
    elif damage == "unknown_schema":
        value["schema"] = "unknown"
    elif damage == "unknown_status":
        value["rows"][0]["status"] = 255
    elif damage == "stale_inputs":
        value["inputs_sha256"] = "0"*64
    elif damage == "bad_height":
        value["rows"][0]["height"]["float32_bits"] = "7fc00000"
    elif damage == "unavailable_height":
        next(r for r in value["rows"] if not r["height"]["covered"])["height"]["float32_bits"] = "00000000"
    elif damage == "bad_grid":
        value["grid"]["transform"][0] = "nan"
    fixture = tmp_path/"fixture.json"
    fixture.write_text("{" if damage == "corrupt_json" else json.dumps(value))
    with pytest.raises(ValueError):
        oracle.load(fixture)
    # Bad fixture data takes precedence over absent external resources.
    assert main(["check", "--fixture", str(fixture), "--dem-directory", str(tmp_path),
                 "--harness", str(tmp_path/"harness")]) == 1


def test_retained_missing_resources_are_unavailable(tmp_path, capsys):
    assert main(["check", "--dem-directory", str(tmp_path),
                 "--harness", str(tmp_path/"harness")]) == 77
    assert "SKIP missing required HGT resources:" in capsys.readouterr().out


def test_retained_mismatched_resource_fails(tmp_path, capsys):
    (tmp_path/oracle.inputs()["resources"][0]["name"]).write_bytes(b"corrupt HGT")
    assert main(["check", "--dem-directory", str(tmp_path),
                 "--harness", str(tmp_path/"harness")]) == 1
    assert "FAIL HGT identity mismatch:" in capsys.readouterr().out


def test_retained_production_heights():
    directory = os.environ.get("CUGEO_PROJ_UTM_DEM_DIRECTORY")
    if not directory:
        pytest.skip("on demand: supply CUGEO_PROJ_UTM_DEM_DIRECTORY and CUGEO_PROJ_UTM_NUMERICS")
    harness = os.environ.get("CUGEO_PROJ_UTM_NUMERICS")
    if not harness:
        pytest.fail("CUGEO_PROJ_UTM_NUMERICS is required for the on-demand height check")
    try:
        height_check(Path(directory), Path(harness))
    except oracle.Unavailable as error:
        pytest.skip(str(error))
