# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdPointInstancerMetadataSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (
                ROOT
                / "integrations/usd/point-instancer-metadata-schema.json"
            ).read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def base_record():
        return {
            "schema": "cugeo.proj.usd.point-instancer-metadata.v1",
            "geometryMode": "point-instancer",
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
            "hostArrayStorage": "pinned-foreign-vtarray",
            "requestedQuantizationErrorMetres": 0.001,
            "observedHorizontalQuantizationErrorMetres": 0.00001,
            "observedVerticalQuantizationErrorMetres": 0.0,
            "sourceCount": 4,
            "authoredCount": 4,
            "failedCount": 0,
            "droppedCount": 0,
            "idsAuthored": True,
            "stableInstanceIdAttribute": "ids",
            "sourceIdSummaryKind": "authored-id-min-max",
            "sourceIdMinimum": 1001,
            "sourceIdMaximum": 1004,
            "sourceLabel": "fixture",
            "tileOriginMetres": [500000.0, 0.0, 0.0],
            "positionWorldBoundsMetres": [
                [499996.0, 0.0, 0.0],
                [500004.0, 5.0, 1.0],
            ],
            "localBoundsMetres": [[-5.0, -1.0, -1.0], [5.0, 8.0, 3.0]],
            "worldBoundsMetres": [
                [499995.0, -1.0, -1.0],
                [500005.0, 8.0, 3.0],
            ],
            "instanceCount": 4,
            "prototypeCount": 2,
            "prototypePolicy": "external-references-below-instancer",
            "prototypeIndexPolicy": "caller-supplied",
            "prototypeNames": ["Cube", "Sphere"],
            "prototypeAssetPaths": ["cube.usdc", "sphere.usdc"],
            "prototypePrimPaths": ["/Cube", "/Sphere"],
            "orientationPolicy": "caller-supplied-target-usd-frame-unit-quatf",
            "scalePolicy": "caller-supplied-positive-target-usd-frame",
        }

    def test_complete_record_validates(self):
        self.validator.validate(self.base_record())

    def test_instancers_cannot_drop_failed_positions(self):
        record = self.base_record()
        record["invalidRowPolicy"] = "drop"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["failedCount"] = 1
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_prototype_catalog_is_explicit_and_nonempty(self):
        record = self.base_record()
        record["prototypeNames"] = []
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["prototypeNames"] = ["Cube", "Cube"]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["prototypePrimPaths"][0] = "Relative"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_unknown_policies_and_fields_fail_closed(self):
        record = self.base_record()
        record["orientationPolicy"] = "source-frame"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = copy.deepcopy(self.base_record())
        record["unexpected"] = True
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)


if __name__ == "__main__":
    unittest.main()
