# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public CRS subset against separately pinned Rasterio observations."""

import json
from pathlib import Path

import pytest

from cugeo.proj import CRS, UnsupportedError

ROOT = Path(__file__).resolve().parents[1]
OBSERVATIONS = json.loads((ROOT / "tests/fixtures/crs_rasterio.json").read_text())
INPUTS = json.loads((ROOT / "tests/fixtures/crs_inputs.json").read_text())
assert OBSERVATIONS["cases"] and OBSERVATIONS["equalities"], "empty Rasterio CRS observations"
assert [case["definition"] for case in OBSERVATIONS["cases"]] == INPUTS["definitions"]
assert [[case["left"], case["right"]] for case in OBSERVATIONS["equalities"]] == INPUTS["equality_pairs"]


@pytest.mark.parametrize("case", OBSERVATIONS["cases"], ids=lambda c: c["definition"])
def test_public_subset_against_pinned_rasterio(case):
    value = CRS.from_string(case["definition"])
    assert value.is_geographic is case["is_geographic"]
    assert value.is_projected is case["is_projected"]
    assert value.to_epsg() == case["epsg"]
    authority = case["authority"]
    assert value.to_authority() == (tuple(authority) if authority else None)
    assert value == CRS.from_wkt(case["wkt2"])
    expected = dict(case["legacy_mapping"])
    if expected:
        actual = value.to_dict()
        # GDAL can synthesize an identity datum shift absent from native PROJ's
        # legacy export. It is not a retained bound transformation.
        if "towgs84" not in actual and expected.get("towgs84") == "0,0,0,0,0,0,0":
            expected.pop("towgs84")
        assert actual == expected
    else:
        with pytest.raises(UnsupportedError):
            value.to_dict()
    if value.is_geographic or value.is_projected:
        assert value.linear_units == case["linear_units"]["value"]
        assert value.units_factor[0] == case["units_factor"]["value"][0]
        assert value.units_factor[1] == pytest.approx(case["units_factor"]["value"][1], rel=1e-15)
        if value.is_projected:
            assert value.linear_units_factor[0] == case["linear_units_factor"]["value"][0]
            assert value.linear_units_factor[1] == pytest.approx(case["linear_units_factor"]["value"][1], rel=1e-15)


@pytest.mark.parametrize("case", OBSERVATIONS["equalities"])
def test_axis_and_datum_equality_matches_pinned_rasterio(case):
    assert CRS.from_string(case["left"]).equals(case["right"]) is case["equal"]
