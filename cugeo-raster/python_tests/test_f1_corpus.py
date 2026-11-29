# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKER_PATH = ROOT / "tools/check-f1-corpus.py"
SPEC = importlib.util.spec_from_file_location("check_f1_corpus", CHECKER_PATH)
CHECKER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CHECKER)


class F1CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = CHECKER.load(CHECKER.SCHEMA)
        cls.compact = CHECKER.load(CHECKER.COMPACT)
        cls.scalable = CHECKER.load(CHECKER.SCALABLE)

    def test_checked_in_manifests_verify_offline(self):
        CHECKER.check()

    def test_git_membership_checks_ignore_hostile_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            foreign = pathlib.Path(directory)
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=foreign,
                           check=True)
            hostile = {
                "GIT_DIR": str(foreign / ".git"),
                "GIT_WORK_TREE": str(foreign),
                "GIT_INDEX_FILE": str(foreign / ".git/index"),
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "core.bare",
                "GIT_CONFIG_VALUE_0": "true",
            }
            with mock.patch.dict(os.environ, hostile):
                CHECKER.check()

    @staticmethod
    def relocated_checker(archive):
        (archive / "tests/data").mkdir(parents=True)
        (archive / "benchmarks/data").mkdir(parents=True)
        (archive / "scripts").mkdir(parents=True)
        (archive / "tools").mkdir(parents=True)
        shutil.copytree(ROOT / "tests/data/f1", archive / "tests/data/f1")
        shutil.copy2(ROOT / "benchmarks/data/f1-scalable-corpus-v1.json",
                     archive / "benchmarks/data/f1-scalable-corpus-v1.json")
        shutil.copy2(ROOT / "scripts/generate_f1_corpus.py",
                     archive / "scripts/generate_f1_corpus.py")
        shutil.copy2(ROOT / "LICENSE", archive / "LICENSE")
        checker_path = archive / "tools/check-f1-corpus.py"
        shutil.copy2(CHECKER_PATH, checker_path)
        spec = importlib.util.spec_from_file_location("archive_f1_checker", checker_path)
        assert spec is not None and spec.loader is not None
        archive_checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archive_checker)
        return archive_checker

    def test_archive_outside_a_work_tree_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "init", "--bare", "-q", directory], check=True)
            archive_checker = self.relocated_checker(pathlib.Path(directory) / "archive")
            with self.assertRaisesRegex(archive_checker.CheckError, "needs the Git work tree"):
                archive_checker.check()

    def test_work_tree_that_does_not_ignore_scalable_artifacts_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            outer = pathlib.Path(directory)
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=outer,
                           check=True)
            archive_checker = self.relocated_checker(outer / "archive")
            with self.assertRaisesRegex(archive_checker.CheckError, "is not ignored"):
                archive_checker.check()

    def assert_anchor_rejected(self, value, path=CHECKER.COMPACT):
        with self.assertRaisesRegex(CHECKER.CheckError, "immutable .* review anchor drift"):
            CHECKER.validate_review_anchors(value, path)

    def test_closed_json_schema_rejects_unknown_fields(self):
        value = copy.deepcopy(self.compact)
        value["fixtures"][0]["unreviewed"] = True
        with self.assertRaisesRegex(CHECKER.CheckError, "Additional properties"):
            CHECKER.schema_validate(self.schema, value, CHECKER.COMPACT)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            path = pathlib.Path(name) / "duplicate.json"
            path.write_text('{"schema_version": 1, "schema_version": 2}', encoding="utf-8")
            with self.assertRaisesRegex(CHECKER.CheckError, "duplicate JSON key"):
                CHECKER.load(path)

    def test_hash_and_path_traversal_are_rejected(self):
        for label, mutate, message in (
            ("artifact hash", lambda value: value["fixtures"][0]["artifact"].__setitem__("sha256", "0" * 64), "SHA-256 changed"),
            ("path traversal", lambda value: value["fixtures"][0]["artifact"].__setitem__("path", "../../../../etc/passwd"), "escapes repository"),
            ("generator hash", lambda value: value["generator"].__setitem__("sha256", "0" * 64), "generator SHA-256 changed"),
            ("license hash", lambda value: value["source"]["license"]["record"].__setitem__("sha256", "0" * 64), "license SHA-256 changed"),
        ):
            value = copy.deepcopy(self.compact)
            mutate(value)
            with self.subTest(label=label), self.assertRaisesRegex(CHECKER.CheckError, message):
                CHECKER.validate_shared(value, CHECKER.COMPACT) if label in {"generator hash", "license hash"} else CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_oracle_driver_substitution_is_rejected(self):
        value = copy.deepcopy(self.compact)
        value["fixtures"][0]["oracle_selections"][0]["producer"]["observed_driver"] = "JP2OpenJPEG"
        with self.assertRaisesRegex(CHECKER.CheckError, "observed driver substitution"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_exact_oracle_formula_drift_is_rejected(self):
        value = copy.deepcopy(self.compact)
        value["fixtures"][0]["oracle_selections"][0]["independent_formula_sha256"] = "0" * 64
        with self.assertRaisesRegex(CHECKER.CheckError, "recomputed formula hash drift"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_missing_duplicate_and_relabelled_axes_are_rejected(self):
        cases = []
        missing = copy.deepcopy(self.compact)
        missing["fixtures"].pop(0)
        cases.append(("missing", missing, "closed case list drift"))
        duplicate = copy.deepcopy(self.compact)
        duplicate["fixtures"][1]["id"] = duplicate["fixtures"][0]["id"]
        cases.append(("duplicate", duplicate, "duplicate fixture IDs"))
        relabel = copy.deepcopy(self.compact)
        relabel["fixtures"][0]["structure"]["dtype"] = "uint16"
        relabel["fixtures"][0]["structure"]["sample_bits"] = 16
        cases.append(("relabel", relabel, "TIFF component structure drift|TIFF sample bits drift|oracle extent does not match selection"))
        for label, value, message in cases:
            with self.subTest(label=label), self.assertRaisesRegex(CHECKER.CheckError, message):
                CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_negative_classification_phase_and_mutation_are_closed(self):
        negative_index = next(index for index, case in enumerate(self.compact["fixtures"]) if case["expectation"]["outcome"] == "failure")
        cases = (
            ("classification", "support_classification", "required", "not explicit rejection"),
            ("phase", "failure_phase", "execute", "not pre-enqueue"),
            ("mutation", "destination_mutation", "permitted-after-enqueue", "may mutate destination"),
        )
        for label, key, replacement, message in cases:
            value = copy.deepcopy(self.compact)
            value["fixtures"][negative_index]["expectation"][key] = replacement
            with self.subTest(label=label), self.assertRaisesRegex(CHECKER.CheckError, message):
                CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_generation_command_and_seed_are_schema_closed(self):
        for label, mutate in (
            ("command", lambda value: value["fixtures"][0]["generation"].__setitem__("command", ["gdal_translate"])),
            ("seed", lambda value: value["fixtures"][0]["generation"].__setitem__("seed", 0)),
            ("version", lambda value: value["generator"].__setitem__("version", "latest")),
        ):
            value = copy.deepcopy(self.compact)
            mutate(value)
            with self.subTest(label=label), self.assertRaises(CHECKER.CheckError):
                CHECKER.schema_validate(self.schema, value, CHECKER.COMPACT)

    def test_recipe_option_and_probe_result_drift_are_rejected(self):
        value = copy.deepcopy(self.compact)
        options = value["fixtures"][0]["generation"]["options"]
        options[options.index("COMPRESS=NONE")] = "COMPRESS=LZW"
        with self.assertRaisesRegex(CHECKER.CheckError, "canonical TIFF recipe drift"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)

        value = copy.deepcopy(self.compact)
        jpeg2000 = next(row for row in value["tiff_codec_probes"]["results"] if row["codec"] == "JPEG2000")
        jpeg2000["advertised"] = True
        with self.assertRaisesRegex(CHECKER.CheckError, "advertised probe result drift"):
            CHECKER.validate_shared(value, CHECKER.COMPACT)

    def test_candidate_classification_and_scalable_driver_are_closed(self):
        value = copy.deepcopy(self.compact)
        candidate = next(case for case in value["fixtures"] if case["id"] == "f1.tiff-probe-zstd-le-tile-u16-c3-p2")
        candidate["expectation"]["support_classification"] = "required"
        with self.assertRaisesRegex(CHECKER.CheckError, "positive expectation drift"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)

        value = copy.deepcopy(self.scalable)
        value["scalable_lanes"][0]["generation"]["driver"] = "JP2OpenJPEG"
        with self.assertRaisesRegex(CHECKER.CheckError, "driver substitution"):
            CHECKER.validate_scalable(value, CHECKER.SCALABLE, False)

    def test_provenance_and_license_are_schema_closed(self):
        for label, mutate in (
            ("origin", lambda value: value["source"].__setitem__("origin", "")),
            ("revision", lambda value: value["source"].__setitem__("revision", "unfrozen")),
            ("license", lambda value: value["source"]["license"].__setitem__("name", "unknown")),
            ("redistribution", lambda value: value["source"]["license"].__setitem__("redistribution", "unknown")),
        ):
            value = copy.deepcopy(self.compact)
            mutate(value)
            with self.subTest(label=label), self.assertRaises(CHECKER.CheckError):
                CHECKER.schema_validate(self.schema, value, CHECKER.COMPACT)

    def test_scalable_recipe_oracle_and_classification_drift_are_rejected(self):
        cases = []
        missing = copy.deepcopy(self.scalable)
        missing["scalable_lanes"].pop()
        cases.append(("missing lane", missing, "closed lane list drift"))
        unignored = copy.deepcopy(self.scalable)
        unignored["scalable_lanes"][0]["artifact"]["ignored_path"] = "tests/data/f1/not-ignored.tif"
        cases.append(("not ignored", unignored, "artifact path drift|not ignored"))
        oracle = copy.deepcopy(self.scalable)
        oracle["scalable_lanes"][0]["oracle_selections"][0]["kind"] = "full"
        cases.append(("oracle windows", oracle, "compact oracle windows drift"))
        runtime = copy.deepcopy(self.scalable)
        runtime["scalable_lanes"][0]["generation"]["runtime_dependency"] = True
        cases.append(("runtime dependency", runtime, "runtime dependency"))
        for label, value, message in cases:
            with self.subTest(label=label), self.assertRaisesRegex(CHECKER.CheckError, message):
                CHECKER.validate_scalable(value, CHECKER.SCALABLE, False)

    def test_lossy_tolerance_cannot_be_relabelled_exact(self):
        value = copy.deepcopy(self.compact)
        lossy = next(case for case in value["fixtures"] if case["structure"]["compression"] == "jpeg2000-irreversible")
        lossy["oracle_selections"][0]["tolerance"] = {"kind": "exact", "absolute": 0.0, "relative": 0.0, "psnr_db_min": None}
        with self.assertRaisesRegex(CHECKER.CheckError, "oracle bytes differ from recomputed formula|lossy lane has no tolerance"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_subsampled_component_lane_is_closed_and_structured(self):
        value = copy.deepcopy(self.compact)
        value["fixtures"] = [case for case in value["fixtures"] if case["id"] != "f1.j2k-unsupported-subsampled-component"]
        with self.assertRaisesRegex(CHECKER.CheckError, "closed case list drift"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)
        lane = next(case for case in self.compact["fixtures"] if case["id"] == "f1.j2k-unsupported-subsampled-component")
        self.assertEqual(lane["structure"]["component_structure"][1], {"bits": 8, "signed": False, "x_sampling": 2, "y_sampling": 2})

    def test_negative_valid_source_substitution_is_rejected_for_every_mutation(self):
        positives = {case["id"]: case for case in self.compact["fixtures"]}
        for original in self.compact["fixtures"]:
            if original["expectation"]["outcome"] != "failure" or original["generation"]["kind"] == "identity":
                continue
            value = copy.deepcopy(self.compact)
            case = next(item for item in value["fixtures"] if item["id"] == original["id"])
            source = positives[case["generation"]["options"]["source_id"]]
            case["artifact"] = copy.deepcopy(source["artifact"])
            with self.subTest(case=case["id"]), self.assertRaisesRegex(CHECKER.CheckError, "mutation bytes do not derive"):
                CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_jpeg2000_recipe_progression_and_codeblock_are_canonical(self):
        value = copy.deepcopy(self.compact)
        left = next(item for item in value["fixtures"] if item["id"] == "f1.jp2-u8-c1-lrcp")
        right = next(item for item in value["fixtures"] if item["id"] == "f1.j2k-u8-c3-rlcp")
        left_index = left["generation"]["options"].index("PROGRESSION=LRCP")
        right_index = right["generation"]["options"].index("PROGRESSION=RLCP")
        left["generation"]["options"][left_index], right["generation"]["options"][right_index] = right["generation"]["options"][right_index], left["generation"]["options"][left_index]
        with self.assertRaisesRegex(CHECKER.CheckError, "canonical JPEG2000 recipe drift"):
            CHECKER.validate_compact(value, CHECKER.COMPACT)
        for option, replacement in (("CODEBLOCK_WIDTH=32", "CODEBLOCK_WIDTH=64"),):
            value = copy.deepcopy(self.compact)
            case = next(item for item in value["fixtures"] if item["id"] == "f1.jp2-u8-c1-lrcp")
            index = case["generation"]["options"].index(option)
            case["generation"]["options"][index] = replacement
            with self.subTest(option=option), self.assertRaisesRegex(CHECKER.CheckError, "canonical JPEG2000 recipe drift"):
                CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_tiff_metadata_values_are_canonical(self):
        for key, replacement in (("geotransform", [0, 1, 0, 0, 0, -1]), ("nodata", [1.0]), ("scale", [1.0])):
            value = copy.deepcopy(self.compact)
            value["fixtures"][0]["metadata_expectation"][key] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(CHECKER.CheckError, "canonical metadata expectation drift"):
                CHECKER.validate_compact(value, CHECKER.COMPACT)

    def test_same_size_cross_lane_scalable_oracle_swap_is_rejected(self):
        value = copy.deepcopy(self.scalable)
        tiff = next(lane for lane in value["scalable_lanes"] if lane["id"] == "f1.tiff-medium-4096-u8-c4-deflate")
        jp2 = next(lane for lane in value["scalable_lanes"] if lane["id"] == "f1.jp2-large-product-native-4096-u8-c4")
        tiff["oracle_selections"][0]["oracle"] = copy.deepcopy(jp2["oracle_selections"][0]["oracle"])
        with self.assertRaisesRegex(CHECKER.CheckError, "oracle path/lane substitution"):
            CHECKER.validate_scalable(value, CHECKER.SCALABLE, False)

    def test_jp2_box_and_cod_drift_are_rejected_from_bytes(self):
        case = next(item for item in self.compact["fixtures"] if item["id"] == "f1.jp2-u8-c1-lrcp")
        source = (CHECKER.COMPACT.parent / case["artifact"]["path"]).read_bytes()
        cod = source.find(b"\xff\x52")
        mutations = {
            "box": b"\x00\x00\x00\x01" + source[4:],
            "progression": source[:cod + 5] + bytes([(source[cod + 5] + 1) % 5]) + source[cod + 6:],
            "code-block": source[:cod + 10] + bytes([source[cod + 10] + 1]) + source[cod + 11:],
            "transform": source[:cod + 13] + bytes([1 - source[cod + 13]]) + source[cod + 14:],
        }
        with tempfile.TemporaryDirectory() as name:
            for label, payload in mutations.items():
                path = pathlib.Path(name) / f"{label}.jp2"
                path.write_bytes(payload)
                with self.subTest(label=label), self.assertRaises(CHECKER.CheckError):
                    CHECKER.validate_jpeg2000_bytes(path, case["structure"], label)

    def test_review_anchor_rejects_lzw_payload_flip_with_updated_hash(self):
        value = copy.deepcopy(self.compact)
        case = next(item for item in value["fixtures"] if item["id"] == "f1.tiff-classic-be-tile-u8-c3-lzw-p2")
        payload = bytearray((CHECKER.COMPACT.parent / case["artifact"]["path"]).read_bytes())
        payload[-17] ^= 1
        case["artifact"]["sha256"] = CHECKER.hashlib.sha256(payload).hexdigest()
        self.assert_anchor_rejected(value)

    def test_review_anchor_rejects_external_resolution_oracle_flip_with_updated_hash(self):
        value = copy.deepcopy(self.compact)
        case = next(item for item in value["fixtures"] if item["id"] == "f1.j2k-u8-c3-rlcp")
        selection = next(item for item in case["oracle_selections"] if item["kind"] == "resolution")
        payload = bytearray((CHECKER.COMPACT.parent / selection["oracle"]["path"]).read_bytes())
        payload[len(payload) // 2] ^= 1
        selection["oracle"]["sha256"] = CHECKER.hashlib.sha256(payload).hexdigest()
        self.assert_anchor_rejected(value)

    def test_review_anchor_rejects_coordinated_width_oracle_and_hash_regeneration(self):
        value = copy.deepcopy(self.compact)
        case = next(item for item in value["fixtures"] if item["id"] == "f1.tiff-classic-be-tile-u16-c1-none")
        case["structure"]["width"] = 1
        case["metadata_expectation"]["width"] = 1
        selection = case["oracle_selections"][0]
        selection["window"][2] = 1
        oracle = CHECKER.formula_bytes(case["structure"], selection["window"])
        selection["oracle"]["bytes"] = len(oracle)
        selection["oracle"]["sha256"] = CHECKER.hashlib.sha256(oracle).hexdigest()
        selection["independent_formula_sha256"] = selection["oracle"]["sha256"]
        case["artifact"]["sha256"] = CHECKER.hashlib.sha256(b"coordinated-regenerated-tiff").hexdigest()
        self.assert_anchor_rejected(value)

    def test_review_anchor_rejects_scalable_scale_label_swap(self):
        value = copy.deepcopy(self.scalable)
        small = next(item for item in value["scalable_lanes"] if item["scale_class"] == "small" and item["structure"]["format_family"] == "geotiff")
        medium = next(item for item in value["scalable_lanes"] if item["scale_class"] == "medium" and item["structure"]["format_family"] == "geotiff")
        small["scale_class"], medium["scale_class"] = medium["scale_class"], small["scale_class"]
        self.assert_anchor_rejected(value, CHECKER.SCALABLE)

    def test_review_anchor_rejects_quality_change_and_derived_negatives(self):
        value = copy.deepcopy(self.compact)
        source = next(item for item in value["fixtures"] if item["id"] == "f1.j2k-u8-c3-rlcp")
        quality = source["generation"]["options"].index("QUALITY=100")
        source["generation"]["options"][quality] = "QUALITY=99"
        source["structure"]["quality"] = 99
        changed_source_hash = CHECKER.hashlib.sha256(b"quality-99-source").hexdigest()
        source["artifact"]["sha256"] = changed_source_hash
        for case in value["fixtures"]:
            options = case["generation"]["options"]
            if isinstance(options, dict) and options.get("source_id") == source["id"]:
                case["structure"]["quality"] = 99
                options["source_sha256"] = changed_source_hash
                case["generation"]["inputs"][0]["sha256"] = changed_source_hash
                case["artifact"]["sha256"] = CHECKER.hashlib.sha256(case["id"].encode()).hexdigest()
        self.assert_anchor_rejected(value)

    def test_review_anchor_rejects_widened_lossy_budgets(self):
        value = copy.deepcopy(self.compact)
        case = next(item for item in value["fixtures"] if item["id"] == "f1.jp2-lossy-u8-c3")
        tolerance = case["oracle_selections"][0]["tolerance"]
        tolerance.update({"absolute": 255.0, "relative_full_scale": 1.0, "psnr_db_min": 0.0})
        self.assert_anchor_rejected(value)

    def test_review_anchor_rejects_negative_failure_contract_swap(self):
        value = copy.deepcopy(self.compact)
        left = next(item for item in value["fixtures"] if item["id"] == "f1.tiff-truncated")
        right = next(item for item in value["fixtures"] if item["id"] == "f1.tiff-corrupt-byte-count")
        left["expectation"], right["expectation"] = right["expectation"], left["expectation"]
        self.assert_anchor_rejected(value)

    def test_generator_cannot_silently_rewrite_review_anchors(self):
        generator = (ROOT / "scripts/generate_f1_corpus.py").read_text(encoding="utf-8")
        self.assertNotIn("CANONICAL_DOCUMENT_DIGESTS", generator)
        self.assertNotIn("COMPACT_CASE_DIGESTS", generator)
        value = copy.deepcopy(self.compact)
        value["generator"]["sha256"] = CHECKER.hashlib.sha256(b"review-required-generator-change").hexdigest()
        self.assert_anchor_rejected(value)


if __name__ == "__main__":
    unittest.main()
