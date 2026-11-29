# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdCurveMetadataSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "integrations/usd/curve-metadata-schema.json").read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def base_record():
        return {
            "schema": "cugeo.proj.usd.curve-metadata.v1",
            "geometryMode": "basis-curves",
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
            "sourceCount": 7,
            "authoredCount": 7,
            "failedCount": 0,
            "droppedCount": 0,
            "idsAuthored": True,
            "stableControlPointIdPrimvar": (
                "primvars:cugeo_proj:sourceControlPointId"
            ),
            "sourceFeaturePolicy": "none",
            "sourceFeatureIdPrimvar": "",
            "sourceFeatureCount": 0,
            "sourceFeatureIds": [],
            "sourceFeatureTagCounts": [],
            "sourceFeatureTagKeys": [],
            "sourceFeatureTagValues": [],
            "sourceFeatureTagPolicy": (
                "opaque-caller-supplied-no-parsing-or-styling"
            ),
            "sourceIdSummaryKind": "authored-id-min-max",
            "sourceIdMinimum": 100,
            "sourceIdMaximum": 106,
            "sourceLabel": "fixture",
            "tileOriginMetres": [500000.0, 0.0, 0.0],
            "localBoundsMetres": [[-3.0, -1.0, -0.1], [3.0, 1.0, 0.1]],
            "worldBoundsMetres": [
                [499997.0, -1.0, -0.1],
                [500003.0, 1.0, 0.1],
            ],
            "curveCount": 1,
            "controlPointCount": 7,
            "curveType": "cubic",
            "basis": "bezier",
            "wrap": "nonperiodic",
            "widthsPolicy": "caller-supplied-metres",
            "widthsInterpolation": "varying",
            "ribbonNormalsPolicy": "caller-supplied-target-usd-frame",
            "ribbonNormalsInterpolation": "vertex",
            "curveRepresentation": "oriented-ribbon",
            "overlayPresentationPolicy": "none",
            "overlayPresentationConsumer": "",
            "overlayDepthBiasConstantFactor": 0.0,
            "overlayDepthBiasSlopeScaleFactor": 0.0,
            "overlayAffectsAuthoredGeometry": False,
            "overlayElevationSemantics": "none",
        }

    def test_complete_curve_record_validates(self):
        self.validator.validate(self.base_record())

    def test_source_feature_catalog_is_explicit_and_conditional(self):
        record = self.base_record()
        record.update(
            {
                "sourceFeaturePolicy": (
                    "uniform-element-id-with-root-tag-catalog"
                ),
                "sourceFeatureIdPrimvar": (
                    "primvars:cugeo_proj:sourceFeatureId"
                ),
                "sourceFeatureCount": 1,
                "sourceFeatureIds": [9001],
                "sourceFeatureTagCounts": [2],
                "sourceFeatureTagKeys": ["highway", "name"],
                "sourceFeatureTagValues": ["primary", "Main Street"],
            }
        )
        self.validator.validate(record)

        record["sourceFeatureCount"] = 0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        disabled = self.base_record()
        disabled["sourceFeatureTagCounts"] = [0]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(disabled)

    def test_curves_cannot_drop_failed_control_points(self):
        record = self.base_record()
        record["invalidRowPolicy"] = "drop"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["failedCount"] = 1
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_type_basis_and_wrap_are_coupled(self):
        record = self.base_record()
        record["curveType"] = "linear"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)
        record["basis"] = "none"
        self.validator.validate(record)

        pinned_bezier = self.base_record()
        pinned_bezier["wrap"] = "pinned"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(pinned_bezier)

    def test_optional_primvar_policies_are_explicit(self):
        tube = copy.deepcopy(self.base_record())
        tube["widthsPolicy"] = "none"
        tube["widthsInterpolation"] = "none"
        tube["ribbonNormalsPolicy"] = "none"
        tube["ribbonNormalsInterpolation"] = "none"
        tube["curveRepresentation"] = "tube"
        self.validator.validate(tube)

        tube["widthsInterpolation"] = "vertex"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(tube)

        ribbon = self.base_record()
        ribbon["ribbonNormalsInterpolation"] = "none"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(ribbon)

    def test_overlay_hint_requires_an_explicit_consumer(self):
        record = self.base_record()
        record["overlayPresentationPolicy"] = "consumer-defined-depth-bias"
        record["overlayPresentationConsumer"] = "hydra-scene-index"
        record["overlayDepthBiasSlopeScaleFactor"] = -0.5
        self.validator.validate(record)

        record["overlayDepthBiasSlopeScaleFactor"] = 0.0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_pinned_curves_reject_varying_primvars(self):
        record = self.base_record()
        record["basis"] = "bspline"
        record["wrap"] = "pinned"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)
        record["widthsInterpolation"] = "vertex"
        record["ribbonNormalsInterpolation"] = "uniform"
        self.validator.validate(record)


if __name__ == "__main__":
    unittest.main()
