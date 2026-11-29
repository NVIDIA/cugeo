# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier oracle-input mutations preserve bytes outside explicitly selected fields."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from scripts.generate_sentinel2_physical_reference import analytic_position, perturb_velocity


class ReferenceInputTests(unittest.TestCase):
    def test_only_unit_checked_gps_velocities_change(self):
        original = (b'<root><Spacecraft_Position/>'
            b'<VELOCITY_VALUES unit="m/s">0.5 1.25 -2.75</VELOCITY_VALUES>'
            b'<GPS_Point><POSITION_VALUES>1 2 3</POSITION_VALUES>'
            b'<VELOCITY_VALUES unit="mm/s">1000 2000 3000</VELOCITY_VALUES></GPS_Point>'
            b'<GPS_Point><VELOCITY_VALUES unit="mm/s">-1000 -2000 -3000</VELOCITY_VALUES></GPS_Point></root>')
        with tempfile.TemporaryDirectory() as directory:
            product = Path(directory)
            metadata = product/'DATASTRIP/DS/metadata.xml'
            metadata.parent.mkdir(parents=True)
            metadata.write_bytes(original)
            position = analytic_position(product,[1.,2.,3.])
            self.assertTrue(position["synthetic_fixture"])
            prepared = metadata.read_bytes()
            coefficients = ET.fromstring(prepared).find("Spacecraft_Position")
            self.assertEqual([float(coefficients.find(f"{axis}/COEFFICIENTS").text) for axis in "XYZ"],[1.,2.,3.])
            self.assertEqual(prepared.replace(prepared[prepared.index(b'<Spacecraft_Position>'):
                prepared.index(b'</Spacecraft_Position>')+len(b'</Spacecraft_Position>')],b'<Spacecraft_Position/>'),original)
            result = perturb_velocity(product,[100000,200000,300000])
            expected = prepared.replace(b'>1000 2000 3000<',b'>101000 202000 303000<').replace(
                b'>-1000 -2000 -3000<',b'>99000 198000 297000<')
            self.assertEqual(metadata.read_bytes(),expected)
            self.assertTrue(result["nonempty_spacecraft_position_refining"])

    def test_wrong_gps_velocity_unit_does_not_modify_metadata(self):
        original = (b'<root><Spacecraft_Position/>'
            b'<GPS_Point><VELOCITY_VALUES unit="m/s">1 2 3</VELOCITY_VALUES></GPS_Point>'
            b'<GPS_Point><VELOCITY_VALUES unit="mm/s">4 5 6</VELOCITY_VALUES></GPS_Point></root>')
        with tempfile.TemporaryDirectory() as directory:
            product = Path(directory)
            metadata = product/'DATASTRIP/DS/metadata.xml'
            metadata.parent.mkdir(parents=True)
            metadata.write_bytes(original)
            analytic_position(product,[1.,2.,3.])
            prepared = metadata.read_bytes()
            with self.assertRaises(AssertionError):
                perturb_velocity(product,[100000,200000,300000])
            self.assertEqual(metadata.read_bytes(),prepared)


class RefiningReferenceTests(unittest.TestCase):
    """Reference-record associations; byte fixtures supply no sensor numerics."""

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"tools/qualify-sentinel2-physical.py"
        spec = importlib.util.spec_from_file_location("refining_reference_qualifier",path)
        cls.qualifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.qualifier)

    def fixture(self, directory):
        def record(path, data):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
            return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))

        def document(path, value):
            return record(path,json.dumps(value).encode())

        root = Path(directory)
        product, calibration = root/"source/product", root/"source/calibration"
        terrain = record(root/"terrain/heights",b"terrain")
        geoid = record(root/"geoid",b"geoid")
        metadata = record(product/"DATASTRIP/metadata.xml",b"original metadata")
        image = record(product/"GRANULE/granule/IMG_DATA/band",b"source pixels")
        model = record(calibration/"model.xml",b"calibration")
        base = dict(catalog=str(product/"GRANULE/granule"),
            model=dict(product=str(product),calibration=str(calibration),dem=str(root/"terrain"),geoid=geoid["path"],
                       memory_budget_bytes=1 << 30),
            resources=[metadata,image,model,terrain,geoid],
            reference_grid=record(root/"authentic.grid",b"authentic grid record"),
            reference_warp=record(root/"authentic.warp",b"authentic warp record"),
            registration=dict(offsets=[-127.5,0.5],steps=[256.,256.],convention="pixel_center"))
        selected, expected, grids = dict(base_case=0), {}, {}
        for label in ("baseline","velocity"):
            product, calibration = root/label/"product", root/label/"calibration"
            metadata = record(product/"DATASTRIP/metadata.xml",label.encode())
            image = record(product/"GRANULE/granule/IMG_DATA/band",b"source pixels")
            model = record(calibration/"model.xml",b"calibration")
            grid = record(root/(label+".grid"),(label+" grid record").encode())
            warp = record(root/(label+".warp"),(label+" warp record").encode())
            config = document(root/(label+".json"),dict(l1b_product=str(product),gipp_folder=str(calibration),
                dem=str(root/"terrain"),geoid=geoid["path"]))
            execution = document(root/(label+"-execution.json"),dict(returncode=0,synthetic_fixture=True,
                command=["independent-reference","-c",config["path"]],mutated_datastrip=metadata))
            selected[label+"_execution"], selected[label+"_warp"] = execution, warp
            runtime = root/("runtime-"+label)
            runtime_metadata = record(runtime/"product/DATASTRIP/metadata.xml",label.encode())
            runtime_image = record(runtime/"product/GRANULE/granule/IMG_DATA/band",b"source pixels")
            runtime_model = record(runtime/"calibration/model.xml",b"calibration")
            runtime_terrain = record(runtime/"terrain/heights",b"terrain")
            runtime_geoid = record(runtime/"geoid",b"geoid")
            inputs = dict(product=str(runtime/"product"),calibration=str(runtime/"calibration"),
                          dem=str(runtime/"terrain"),geoid=runtime_geoid["path"])
            selected[label+"_inputs"] = inputs
            grids[label+"_grid"] = grid
            expected[label] = dict(catalog=str(runtime/"product/GRANULE/granule"),reference_grid=grid,reference_warp=warp,
                reference_execution=execution,model=dict(base["model"],**inputs),
                resources=[runtime_metadata,runtime_image,runtime_model,runtime_terrain,runtime_geoid],
                registration=base["registration"])
        selected["reference_sensitivity"] = document(root/"sensitivity.json",dict(grids,
            synthetic_fixture=True,constant_refining_xyz_metres=[1.,2.,3.]))
        return dict(cases=[base],refining_controls=[selected]), expected

    def test_refining_roundtrip_preserves_supplied_reference_associations(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, expected = self.fixture(directory)
            saved = copy.deepcopy(manifest)
            pair, = self.qualifier.refining_controls(manifest)
            self.assertEqual(manifest,saved)
            for label in ("baseline","velocity"):
                for field, value in expected[label].items():
                    with self.subTest(variant=label,field=field):
                        self.assertEqual(pair[label][field],value)
                for resource in pair[label]["resources"]:
                    self.qualifier.verify(resource)

    def test_refining_requires_each_paired_warp_and_restores(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, expected = self.fixture(directory)
            for label in ("baseline","velocity"):
                with self.subTest(variant=label):
                    missing = copy.deepcopy(manifest)
                    del missing["refining_controls"][0][label+"_warp"]
                    with self.assertRaises(KeyError):
                        self.qualifier.refining_controls(missing)
            pair, = self.qualifier.refining_controls(manifest)
            for label in ("baseline","velocity"):
                self.assertEqual(pair[label]["reference_warp"],expected[label]["reference_warp"])

    def test_refining_checks_paired_warp_hash_and_restores(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, expected = self.fixture(directory)
            for label in ("baseline","velocity"):
                with self.subTest(variant=label):
                    path = Path(expected[label]["reference_warp"]["path"])
                    original = path.read_bytes()
                    path.write_bytes(b"changed expected bytes")
                    try:
                        with self.assertRaises(AssertionError):
                            self.qualifier.refining_controls(manifest)
                    finally:
                        path.write_bytes(original)
            pair, = self.qualifier.refining_controls(manifest)
            for label in ("baseline","velocity"):
                self.assertEqual(pair[label]["reference_warp"],expected[label]["reference_warp"])

    def test_all_runtime_roots_are_explicit_and_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self.fixture(directory)
            for label in ("baseline","velocity"):
                missing = copy.deepcopy(manifest)
                del missing["refining_controls"][0][label+"_inputs"]
                with self.subTest(variant=label,missing="inputs"), self.assertRaises(KeyError):
                    self.qualifier.refining_controls(missing)
                for key in ("product","calibration","dem","geoid","extra"):
                    changed = copy.deepcopy(manifest)
                    inputs = changed["refining_controls"][0][label+"_inputs"]
                    if key == "extra":
                        inputs[key] = directory
                    else:
                        del inputs[key]
                    with self.subTest(variant=label,key=key), self.assertRaises(AssertionError):
                        self.qualifier.refining_controls(changed)

    def test_runtime_datastrip_uses_unchanged_reference_hash_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, expected = self.fixture(directory)
            references = {path:path.read_bytes() for path in Path(directory).glob("*.json")}
            for label in ("baseline","velocity"):
                record = expected[label]["resources"][0]
                path = Path(record["path"])
                original = path.read_bytes()
                path.write_bytes(b"x"*len(original))
                try:
                    with self.subTest(variant=label), self.assertRaises(AssertionError):
                        self.qualifier.refining_controls(manifest)
                finally:
                    path.write_bytes(original)
            pair, = self.qualifier.refining_controls(manifest)
            for label in ("baseline","velocity"):
                self.assertEqual(pair[label]["resources"][0],expected[label]["resources"][0])
            self.assertEqual({path:path.read_bytes() for path in references},references)

    def test_invalid_roots_and_escaping_runtime_resources_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self.fixture(directory)
            for label in ("baseline","velocity"):
                for key in ("product","calibration","dem","geoid"):
                    invalid = copy.deepcopy(manifest)
                    invalid["refining_controls"][0][label+"_inputs"][key] = str(Path(directory)/"absent")
                    with self.subTest(variant=label,root=key), self.assertRaises((AssertionError,OSError)):
                        self.qualifier.refining_controls(invalid)
                inputs = manifest["refining_controls"][0][label+"_inputs"]
                path = Path(inputs["product"])/"DATASTRIP/metadata.xml"
                saved = path.read_bytes()
                outside = Path(directory)/(label+"-outside.xml")
                outside.write_bytes(saved)
                path.unlink()
                path.symlink_to(outside)
                try:
                    with self.subTest(variant=label,escape="runtime"), self.assertRaises(ValueError):
                        self.qualifier.refining_controls(manifest)
                finally:
                    path.unlink()
                    path.write_bytes(saved)

    def test_catalog_and_reference_datastrip_stay_inside_product_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self.fixture(directory)
            outside = Path(directory)/"outside"
            outside.mkdir()
            invalid = copy.deepcopy(manifest)
            invalid["cases"][0]["catalog"] = str(outside)
            with self.assertRaises(ValueError):
                self.qualifier.refining_controls(invalid)
            for label in ("baseline","velocity"):
                invalid = copy.deepcopy(manifest)
                record = invalid["refining_controls"][0][label+"_execution"]
                path = Path(record["path"])
                original = path.read_bytes()
                value = json.loads(original)
                value["mutated_datastrip"]["path"] = str(outside/"metadata.xml")
                path.write_text(json.dumps(value))
                record["sha256"],record["bytes"] = hashlib.sha256(path.read_bytes()).hexdigest(),path.stat().st_size
                try:
                    with self.subTest(variant=label), self.assertRaises(ValueError):
                        self.qualifier.refining_controls(invalid)
                finally:
                    path.write_bytes(original)

    def test_fixed_provenance_resources_remain_hash_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self.fixture(directory)
            path = Path(directory)/"attribution.txt"
            path.write_bytes(b"attribution")
            record = dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
            manifest["cases"][0]["resources"].append(record)
            pair, = self.qualifier.refining_controls(manifest)
            for label in ("baseline","velocity"):
                self.assertEqual(pair[label]["resources"][-1],record)
            path.write_bytes(b"wrong owner")
            with self.assertRaises(AssertionError):
                self.qualifier.refining_controls(manifest)
