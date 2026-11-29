# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdEllipsoidPatchMetadataSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (
                ROOT
                / "integrations/usd/ellipsoid-patch-metadata-schema.json"
            ).read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def base_record():
        return {
            "schema": "cugeo.proj.usd.ellipsoid-patch-metadata.v1",
            "geometryMode": "ellipsoid-patch",
            "adapterVersion": "0.1.0",
            "cugeoProjVersion": "0.1.0",
            "cugeoProjAbi": 2,
            "planExplain": "{}",
            "preparedExplain": "{}",
            "exportMode": "bake-to-target",
            "crsSchemaMode": "disabled",
            "axisMapping": "EPSG:4326 always_xy longitude,latitude + explicit ellipsoidal-height zero -> ECEF X,Y,Z metres -> USD X,Y,Z",
            "targetXUnitToMetre": 1.0,
            "targetYUnitToMetre": 1.0,
            "heightPolicy": "constant-ellipsoidal-height-to-ecef",
            "constantEllipsoidalHeightMetres": 0.0,
            "invalidRowPolicy": "reject",
            "originPolicy": "bounds-centre",
            "hostArrayStorage": "pinned-foreign-vtarray",
            "requestedQuantizationErrorMetres": 0.01,
            "observedHorizontalQuantizationErrorMetres": 0.0002,
            "observedVerticalQuantizationErrorMetres": 0.0001,
            "sourceCount": 16,
            "authoredCount": 16,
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
            "sourceIdMinimum": -10,
            "sourceIdMaximum": 20,
            "sourceLabel": "coordinate patch",
            "tileOriginMetres": [-6280000.0, 0.0, 1100000.0],
            "localBoundsMetres": [[-1000.0, -1000.0, -10.0], [1000.0, 1000.0, 10.0]],
            "worldBoundsMetres": [[-6281000.0, -1000.0, 1099990.0], [-6279000.0, 1000.0, 1100010.0]],
            "faceCount": 18,
            "faceVertexCount": 54,
            "sourceOrientation": "rightHanded",
            "authoredOrientation": "rightHanded",
            "sourceWindingReversed": False,
            "normalPolicy": "recomputed-from-final-local-points",
            "normalInterpolation": "vertex",
            "uvInterpolation": "none",
            "materialSubsetCount": 0,
            "materialSubsetPolicy": "none",
            "materialBindingCount": 0,
            "materialModel": "none",
            "materialBindingPolicy": "none",
            "materialScopePath": "",
            "externalMaterialReferenceCount": 0,
            "externalMaterialAssetPaths": [],
            "externalMaterialPrimPaths": [],
            "overlayPresentationPolicy": "none",
            "overlayPresentationConsumer": "",
            "overlayDepthBiasConstantFactor": 0.0,
            "overlayDepthBiasSlopeScaleFactor": 0.0,
            "overlayAffectsAuthoredGeometry": False,
            "overlayElevationSemantics": "none",
            "seamGroup": "",
            "seamPolicy": "none",
            "surfaceModel": "wgs84-ellipsoid-height-zero",
            "coordinateInput": "epsg-4326-always-xy-longitude-latitude",
            "tessellationPolicy": "adaptive-coordinate-only-angular-grid",
            "chordErrorBoundMethod": "wgs84-ecef-global-hessian-v1",
            "westLongitudeDegrees": 179.5,
            "southLatitudeDegrees": 10.0,
            "eastLongitudeDegrees": -179.5,
            "northLatitudeDegrees": 11.0,
            "crossesAntimeridian": True,
            "longitudeSpanDegrees": 1.0,
            "longitudeSegmentCount": 4,
            "latitudeSegmentCount": 4,
            "stableIdNamespace": "17",
            "requestedChordErrorMetres": 10.0,
            "conservativeChordErrorBoundMetres": 9.5,
            "coordinateOperationErrorBudgetMetres": 0.000001,
            "conservativeFloatReconstructionBoundMetres": 0.000223606,
            "rasterUvPolicy": "absent-cugeo-raster-owned",
            "textureGeolocationPolicy": "absent-cugeo-raster-owned",
        }

    def test_complete_unverified_record_validates(self):
        self.validator.validate(self.base_record())

    def test_three_error_categories_cannot_be_conflated(self):
        record = self.base_record()
        del record["requestedChordErrorMetres"]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        del record["coordinateOperationErrorBudgetMetres"]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

        record = self.base_record()
        del record["conservativeFloatReconstructionBoundMetres"]
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(record)

    def test_coordinate_only_and_seam_policies_fail_closed(self):
        for key, value in [
            ("uvInterpolation", "vertex"),
            ("materialSubsetCount", 1),
            ("sourceFeaturePolicy", "uniform-element-id-with-root-tag-catalog"),
            ("rasterUvPolicy", "authored"),
            ("textureGeolocationPolicy", "authored"),
        ]:
            record = self.base_record()
            record[key] = value
            with self.assertRaises(jsonschema.ValidationError):
                self.validator.validate(record)

        seam = copy.deepcopy(self.base_record())
        seam["seamGroup"] = "patches"
        seam["seamPolicy"] = "shared-explicit-origin-exact-local-point"
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(seam)
        seam["originPolicy"] = "explicit"
        self.validator.validate(seam)


if __name__ == "__main__":
    unittest.main()
