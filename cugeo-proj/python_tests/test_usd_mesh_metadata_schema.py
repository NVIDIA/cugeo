# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdMeshMetadataSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "integrations/usd/mesh-metadata-schema.json").read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def base_record():
        return {
            "schema": "cugeo.proj.usd.mesh-metadata.v1",
            "geometryMode": "mesh",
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
            "stableVertexIdPrimvar": "primvars:cugeo_proj:sourceVertexId",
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
            "sourceIdMinimum": 10,
            "sourceIdMaximum": 13,
            "sourceLabel": "fixture",
            "tileOriginMetres": [500000.0, 0.0, 0.0],
            "localBoundsMetres": [[-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]],
            "worldBoundsMetres": [[499999.0, -1.0, 0.0], [500001.0, 1.0, 0.0]],
            "faceCount": 2,
            "faceVertexCount": 6,
            "sourceOrientation": "leftHanded",
            "authoredOrientation": "rightHanded",
            "sourceWindingReversed": True,
            "normalPolicy": "recomputed-from-final-local-points",
            "normalInterpolation": "vertex",
            "uvInterpolation": "faceVarying",
            "materialSubsetCount": 2,
            "materialSubsetPolicy": "complete-materialBind-face-partition",
            "materialBindingCount": 2,
            "materialModel": "inline-openpbr-with-preview-fallback",
            "materialBindingPolicy": "direct-all-purpose-per-subset",
            "materialScopePath": "/World/Looks",
            "externalMaterialReferenceCount": 0,
            "externalMaterialAssetPaths": [],
            "externalMaterialPrimPaths": [],
            "overlayPresentationPolicy": "none",
            "overlayPresentationConsumer": "",
            "overlayDepthBiasConstantFactor": 0.0,
            "overlayDepthBiasSlopeScaleFactor": 0.0,
            "overlayAffectsAuthoredGeometry": False,
            "overlayElevationSemantics": "none",
            "seamGroup": "patch-7",
            "seamPolicy": "shared-explicit-origin-exact-local-point",
        }

    def test_complete_mesh_record_validates(self):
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
                "sourceFeatureCount": 2,
                "sourceFeatureIds": [8001, 8002],
                "sourceFeatureTagCounts": [2, 1],
                "sourceFeatureTagKeys": ["building", "name", "surface"],
                "sourceFeatureTagValues": ["yes", "HQ", "asphalt"],
            }
        )
        self.validator.validate(record)

        record["sourceFeatureIdPrimvar"] = ""
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        disabled = self.base_record()
        disabled["sourceFeatureIds"] = [8001]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(disabled)

    def test_mesh_cannot_drop_failed_vertices(self):
        record = self.base_record()
        record["invalidRowPolicy"] = "drop"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["failedCount"] = 1
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_orientation_and_winding_conversion_agree(self):
        record = self.base_record()
        record["sourceWindingReversed"] = False
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["sourceOrientation"] = "rightHanded"
        record["sourceWindingReversed"] = False
        self.validator.validate(record)

    def test_material_partition_and_seam_policy_are_conditional(self):
        record = self.base_record()
        record["materialSubsetCount"] = 0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)
        record["materialSubsetPolicy"] = "none"
        record["materialBindingCount"] = 0
        record["materialModel"] = "none"
        record["materialBindingPolicy"] = "none"
        record["materialScopePath"] = ""
        self.validator.validate(record)

        bound = self.base_record()
        bound["materialBindingCount"] = 0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(bound)
        bound = self.base_record()
        bound["materialModel"] = "none"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(bound)

        external = self.base_record()
        external["materialModel"] = "external-library-reference"
        external["externalMaterialReferenceCount"] = 2
        external["externalMaterialAssetPaths"] = [
            "materials.usdc", "materials.usdc"
        ]
        external["externalMaterialPrimPaths"] = [
            "/Materials/Paving", "/Materials/Roof"
        ]
        self.validator.validate(external)

        external["externalMaterialAssetPaths"] = []
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(external)

        no_seam = copy.deepcopy(record)
        no_seam["seamGroup"] = ""
        no_seam["seamPolicy"] = "none"
        no_seam["originPolicy"] = "bounds-centre"
        self.validator.validate(no_seam)

        no_seam["seamGroup"] = "patch"
        no_seam["seamPolicy"] = "shared-explicit-origin-exact-local-point"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(no_seam)

    def test_overlay_depth_bias_is_consumer_owned_and_not_elevation(self):
        record = self.base_record()
        record["overlayPresentationPolicy"] = "consumer-defined-depth-bias"
        record["overlayPresentationConsumer"] = "omniverse-hydra"
        record["overlayDepthBiasConstantFactor"] = 1.0
        self.validator.validate(record)

        record["overlayPresentationConsumer"] = ""
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        record["overlayAffectsAuthoredGeometry"] = True
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)


if __name__ == "__main__":
    unittest.main()
