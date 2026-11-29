# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdRootMetadataSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "integrations/usd/root-metadata-schema.json").read_text()
        )
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def base_record():
        return {
            "schema": "cugeo.proj.usd.root-metadata.v1",
            "adapterVersion": "0.1.0",
            "exportMode": "bake-to-target",
            "crsSchemaMode": "disabled",
            "tileScheme": "external-payloads",
            "semanticFingerprint": "sha256:fixture",
            "sourceCrs": "EPSG:4326",
            "targetCrs": "EPSG:32631",
            "planExplain": "{}",
            "cugeoProjVersion": "0.1.0",
            "cugeoProjAbi": 2,
            "preparedExplain": "{}",
            "axisMapping": "easting,northing,height -> USD X,Y,Z",
            "targetXUnitToMetre": 1.0,
            "targetYUnitToMetre": 1.0,
            "heightPolicy": "zero",
            "invalidRowPolicy": "drop",
            "geocentricLocalFramePolicy": "ecef-axes",
            "hostArrayStorage": "pinned-foreign-vtarray",
            "requestedQuantizationErrorMetres": 0.001,
            "observedHorizontalQuantizationErrorMetres": 0.0005,
            "observedVerticalQuantizationErrorMetres": 0.00025,
            "tileCount": 2,
            "sourceCount": 7,
            "authoredCount": 6,
            "failedCount": 1,
            "droppedCount": 1,
            "sourceLabel": "fixture",
            "worldBoundsMetres": [[-5.0, 200.0, -2.0], [110.0, 320.0, 10.0]],
        }

    def test_complete_root_record_is_valid(self):
        self.validator.validate(self.base_record())

    def test_every_authoritative_field_is_required(self):
        record = self.base_record()
        for field in (
            "cugeoProjVersion",
            "cugeoProjAbi",
            "preparedExplain",
            "axisMapping",
            "heightPolicy",
            "invalidRowPolicy",
            "geocentricLocalFramePolicy",
            "requestedQuantizationErrorMetres",
            "sourceCrs",
            "targetCrs",
        ):
            missing = copy.deepcopy(record)
            del missing[field]
            with self.subTest(field=field):
                with self.assertRaises(jsonschema.ValidationError):
                    self.validator.validate(missing)

    def test_unknown_fields_fail_closed(self):
        record = self.base_record()
        record["unversionedGuess"] = True
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)


if __name__ == "__main__":
    unittest.main()
