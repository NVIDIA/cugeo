# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdAdapterMetadataSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "integrations/usd/metadata-schema.json").read_text()
        )
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def base_record():
        return {
            "schema": "cugeo.proj.usd.metadata.v1",
            "adapterVersion": "0.1.0",
            "cugeoProjVersion": "0.1.0",
            "cugeoProjAbi": 2,
            "planExplain": "{}",
            "preparedExplain": "{}",
            "exportMode": "bake-to-target",
            "crsSchemaMode": "disabled",
            "axisMapping": "always_xy easting,northing,height -> USD X,Y,Z",
            "targetXUnitToMetre": 1.0,
            "targetYUnitToMetre": 1.0,
            "heightPolicy": "zero",
            "invalidRowPolicy": "reject",
            "originPolicy": "explicit",
            "geocentricLocalFramePolicy": "ecef-axes",
            "hostArrayStorage": "pinned-foreign-vtarray",
            "requestedQuantizationErrorMetres": 0.001,
            "observedHorizontalQuantizationErrorMetres": 0.0,
            "observedVerticalQuantizationErrorMetres": 0.0,
            "sourceCount": 1,
            "authoredCount": 1,
            "failedCount": 0,
            "droppedCount": 0,
            "idsAuthored": False,
            "sourceIdSummaryKind": "implicit-zero-based-row-range",
            "sourceIdMinimum": 0,
            "sourceIdMaximum": 0,
            "sourceLabel": "fixture",
            "tileOriginMetres": [0.0, 0.0, 0.0],
            "localBoundsMetres": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "worldBoundsMetres": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }

    def test_height_zero_profile_requires_exact_zero_metadata(self):
        record = self.base_record()
        record["heightPolicy"] = "constant-ellipsoidal-height-to-ecef"
        record["constantEllipsoidalHeightMetres"] = 0.0
        self.validator.validate(record)

        missing = copy.deepcopy(record)
        del missing["constantEllipsoidalHeightMetres"]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(missing)

        nonzero = copy.deepcopy(record)
        nonzero["constantEllipsoidalHeightMetres"] = 1.0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(nonzero)

    def test_other_height_policies_forbid_constant_height_metadata(self):
        record = self.base_record()
        self.validator.validate(record)
        record["constantEllipsoidalHeightMetres"] = 0.0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_id_summary_kind_follows_authored_ids(self):
        record = self.base_record()
        self.validator.validate(record)

        record["sourceIdSummaryKind"] = "authored-id-min-max"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record["idsAuthored"] = True
        self.validator.validate(record)

    def test_local_enu_requires_complete_geocentric_anchor_contract(self):
        record = self.base_record()
        record.update(
            {
                "heightPolicy": "ellipsoidal-to-ecef",
                "originPolicy": "geodetic-anchor",
                "geocentricLocalFramePolicy": "east-north-up",
                "enuAnchorGeodeticDegreesMetres": [2.2945, 48.8584, 33.0],
                "localAxisEcefRows": [
                    [-0.04, 0.999, 0.0],
                    [-0.75, -0.03, 0.66],
                    [0.66, 0.026, 0.75],
                ],
            }
        )
        self.validator.validate(record)

        for field in ("enuAnchorGeodeticDegreesMetres", "localAxisEcefRows"):
            missing = copy.deepcopy(record)
            del missing[field]
            with self.subTest(field=field):
                with self.assertRaises(jsonschema.ValidationError):
                    self.validator.validate(missing)

        wrong_height = copy.deepcopy(record)
        wrong_height["heightPolicy"] = "zero"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(wrong_height)

    def test_ecef_axes_forbid_enu_only_metadata_and_origin(self):
        record = self.base_record()
        record["enuAnchorGeodeticDegreesMetres"] = [0.0, 0.0, 0.0]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["originPolicy"] = "geodetic-anchor"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)


if __name__ == "__main__":
    unittest.main()
