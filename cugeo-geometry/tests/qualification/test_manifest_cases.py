# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manifest completeness and SpatialBench row comparison.

Runtime region-overlay comparison belongs to
crates/execution/tests/live/region_overlay_live.rs. Tier: every merge;
CPU only, without a reference service.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import manifest_cases  # noqa: E402


def binds_manifest_sets(path: str, root: Path = ROOT) -> bool:
    """The module at `path` under `root` binds ``manifest_sets`` at top level, by definition, assignment or import."""
    for node in ast.parse((root / path).read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "manifest_sets":
            return True
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
            node, (ast.AnnAssign, ast.AugAssign)) else []
        if any(isinstance(target, ast.Name) and target.id == "manifest_sets" for target in targets):
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (alias.asname or alias.name) == "manifest_sets" for alias in node.names):
            return True
    return False


def loader(edit: Callable[[str, dict], None]) -> Callable[[str], dict]:
    """A manifest reader for `manifest_cases.audit` that applies `edit(path, manifest)` to each manifest read."""
    def load(path: str) -> dict:
        manifest = json.loads((ROOT / path).read_text())
        edit(path, manifest)
        return manifest
    return load


class AggregatePrecedenceFixtureTests(unittest.TestCase):
    REQUIRED_CASES = frozenset("""
        A1 A2
        B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 B12 B13
        C1 C2 C3 C4 C5 C6 C7 C8 C9 C10 C11
        D1 D2 D3 D4 D5 D6 D7 D8 D9 D10 D11 D12 D13 D14 D15 D16 D17 D18 D19 D20
        E1 E2 E3 E4 E5 E6 E7 E8
        F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11
        G1 G2 G3 G4 G5 G6 G7 G8 G9 G10 G11 G12 G13 G14 G15
        H1 H2 H3 H4 H5 H6
        I1 I2 I3 I4 I5 I6 I7 I8 I9 I10 I11
        J1 J2 J3 J4 J5 J6
        K1 K2 K3 K4 K5 K6 K7 K8
        L1 L2 L3 L4 L5 L7
    """.split())

    def test_checked_in_cases_keep_the_retained_regressions(self) -> None:
        fixture = ROOT / "crates/sql/tests/fixtures/aggregate-precedence"
        manifest = json.loads((fixture / "manifest.json").read_text())
        self.assertEqual(self.REQUIRED_CASES - set(manifest["cases"]), set(),
                         "retained aggregate regressions are missing")






class TrackedManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.names = {(path, directory): names for path in manifest_cases.generators()
                      for directory, names in manifest_cases.generator_manifests(path).items()}
        self.manifests = {key: (key[1] / "manifest.json").relative_to(ROOT).as_posix() for key in self.names}

    def audit_owned(self, load=None, manifests=None) -> list[str]:
        """`manifest_cases.audit` over the manifests the generators own (default), so a mutation of one is judged
        without verifying the stored-only manifests again, which none reaches and
        test_every_manifest_lists_exactly_its_corpus audits."""
        return manifest_cases.audit(load, sorted(self.manifests.values()) if manifests is None else manifests)

    def manifest_file(self, path: str) -> str:
        return (manifest_cases.generator(path).FIXTURE / "manifest.json").relative_to(ROOT).as_posix()

    def test_every_case_generator_is_found(self) -> None:
        modules = [path for path in manifest_cases.tracked("tools/*.py") if Path(path).parent == Path("tools")]
        bound = {path for path in modules if binds_manifest_sets(path)}
        self.assertGreater(len(bound), 1)
        self.assertEqual({path for path, _ in self.manifests}, bound)
        self.assertEqual(sorted(manifest_cases.generators()), sorted(bound))

    def test_the_detector_finds_every_top_level_binding_of_manifest_sets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for name, text in (("decorated", "@cache\ndef manifest_sets():\n    return {}\n"),
                               ("assigned", "manifest_sets = dict\n"), ("imported", "from x import manifest_sets\n"),
                               ("nested", "class C:\n    def manifest_sets(self):\n        return {}\n")):
                with self.subTest(name):
                    path = Path(directory) / f"{name}.py"
                    path.write_text(text, encoding="utf-8")
                    self.assertEqual(binds_manifest_sets(path.name, Path(directory)), name != "nested")

    def test_every_manifest_lists_exactly_its_corpus(self) -> None:
        self.assertEqual(manifest_cases.audit(), [])


    def test_flatgeobuf_full_geometry_rows_match_their_generator(self) -> None:
        fixture = ROOT / "crates/execution/tests/fixtures/flatgeobuf"
        script = fixture / "native_oracle.py"
        result = subprocess.run([sys.executable, str(script), "--geometry-only", "--check"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name in ("native_oracle.py", "expected.json", "expected_geometry.tsv"):
                shutil.copy2(fixture / name, out / name)
            rows = (out / "expected_geometry.tsv").read_text().splitlines()
            self.assertTrue(rows[1:])
            (out / "expected_geometry.tsv").write_text("\n".join(rows[:-1]) + "\n")
            result = subprocess.run([sys.executable, str(out / script.name), "--geometry-only", "--check"],
                                    capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("expected_geometry.tsv differs from the GDAL-checked features", result.stderr)

    def test_a_manifest_with_every_list_emptied_fails_each_list(self) -> None:
        def empty(path: str, manifest: dict) -> None:
            if path not in self.manifests.values():
                return
            for key, value in manifest.items():
                if isinstance(value, list):
                    manifest[key] = []
        expected = [f"{self.manifests[path]}: {key}: the manifest lacks {names}"
                    for path in sorted(self.manifests) for key, names in sorted(self.names[path].items())]
        self.assertEqual(manifest_cases.audit(loader(empty)), expected)

    def test_a_manifest_with_one_list_emptied_fails(self) -> None:
        for path, manifest_file in self.manifests.items():
            for key, names in self.names[path].items():
                with self.subTest(manifest=manifest_file, list=key):
                    def empty(read: str, manifest: dict) -> None:
                        if read == manifest_file:
                            manifest[key] = []
                    self.assertEqual(self.audit_owned(loader(empty)),
                                     [f"{manifest_file}: {key}: the manifest lacks {names}"])

    def test_a_manifest_without_one_corpus_case_fails(self) -> None:
        for path, manifest_file in self.manifests.items():
            for key, names in self.names[path].items():
                with self.subTest(manifest=manifest_file, list=key):
                    dropped = names[len(names) // 2]

                    def drop(read: str, manifest: dict) -> None:
                        if read == manifest_file:
                            manifest[key] = [entry for entry in manifest[key]
                                             if manifest_cases.entry_name(entry) != dropped]
                    self.assertEqual(self.audit_owned(loader(drop)),
                                     [f"{manifest_file}: {key}: the manifest lacks {[dropped]}"])

    def test_a_manifest_with_a_case_the_corpus_lacks_fails(self) -> None:
        for owner in ("tools/branch_preparation_file_fixture.py", "tools/pilot_parcel_file_fixture.py"):
            manifest_file = self.manifest_file(owner)

            def grow(read: str, manifest: dict) -> None:
                if read == manifest_file:
                    manifest["cases"].append({"name": "not-in-the-corpus"})
            with self.subTest(generator=owner):
                self.assertEqual(self.audit_owned(loader(grow)),
                                 [f"{manifest_file}: cases: the manifest lists ['not-in-the-corpus'], which the corpus "
                                  "does not name"])

    def test_every_manifest_list_rejects_reordered_or_repeated_cases(self):
        for owner, names in self.names.items():
            file = self.manifests[owner]
            for key in names:
                with self.subTest(manifest=file, list=key):
                    def reorder(read, manifest):
                        if read == file:
                            entries = manifest[key]
                            manifest[key] = entries[1:] + entries[:1] if len(entries) > 1 else entries * 2
                    self.assertEqual(self.audit_owned(loader(reorder)),
                                     [f"{file}: {key}: the manifest lists the corpus's entries in another order or repeats one"])

    def test_an_untracked_manifest_fails(self) -> None:
        for (path, _), manifest_file in self.manifests.items():
            with self.subTest(manifest=manifest_file):
                manifests = [file for file in self.manifests.values() if file != manifest_file]
                self.assertEqual(self.audit_owned(manifests=manifests),
                                 [f"{path}: writes {manifest_file}, which is not tracked"])

    def test_a_manifest_naming_another_generator_fails(self) -> None:
        manifest_file = self.manifest_file("tools/branch_preparation_file_fixture.py")
        for other in ("tools/kml_file_fixture.py", "tools/pilot_parcel_file_fixture.py"):
            with self.subTest(generator=other):
                def rename(read: str, manifest: dict) -> None:
                    if read == manifest_file:
                        manifest["generator"] = other
                self.assertEqual(self.audit_owned(loader(rename)),
                                 [f"{manifest_file}: does not name its generator "
                                  "tools/branch_preparation_file_fixture.py"])
        owner = "tools/lateral_knn_file_fixture.py"
        file = self.manifest_file(owner)
        def rename_root(read, manifest):
            if read == file:
                manifest["generator"] = "tools/pilot_parcel_file_fixture.py"
        self.assertEqual(self.audit_owned(loader(rename_root)),
                         [f"{file}: does not name its generator {owner}"])

    def test_a_listing_manifest_whose_generator_defines_no_names_fails(self) -> None:
        manifest_file = "crates/execution/tests/fixtures/device-export/manifest.json"
        self.assertNotIn(manifest_file, self.manifests.values())

        def add(read: str, manifest: dict) -> None:
            if read == manifest_file:
                manifest["cases"] = []
        self.assertEqual(manifest_cases.audit(loader(add)),
                         [f"{manifest_file}: holds a list, but its generator tools/device_export_file_fixture.py "
                          "defines no manifest_sets()"])

    STORED_ONLY = "crates/execution/tests/fixtures/unit-relations/manifest.json"
    STORED_ONLY_DICT = "crates/execution/tests/fixtures/streamed-edges/mixed-manifest.json"

    def audit_stored_only(self, change, name: str | None = None) -> list[str]:
        """The audit of the stored-only manifest `name` (default: unit-relations), whose generator is no longer
        in the tree, after `change`."""
        name = name or self.STORED_ONLY

        def edit(read: str, manifest: dict) -> None:
            if read == name:
                change(manifest)
        return manifest_cases.audit(loader(edit))

    def test_a_stored_only_manifest_is_exempt_only_when_its_seals_hold(self) -> None:
        for name in (self.STORED_ONLY, self.STORED_ONLY_DICT):
            manifest = json.loads((ROOT / name).read_text())
            self.assertFalse((ROOT / manifest["generator"]).exists())
            self.assertEqual(self.audit_stored_only(lambda _manifest: None, name), [])

    def test_a_stored_only_manifest_without_provenance_or_with_a_changed_file_digest_fails(self) -> None:
        found = self.audit_stored_only(lambda manifest: manifest.pop("reference"))
        self.assertTrue(any("provenance: records no reference" in problem for problem in found), found)

        def change_digest(manifest: dict) -> None:
            name = sorted(manifest["sha256"])[0]
            manifest["sha256"][name] = "0" * 64
        found = self.audit_stored_only(change_digest)
        self.assertTrue(any("stored files:" in problem and "differs from its recorded sha256" in problem
                            for problem in found), found)

    def test_a_manifest_without_a_generator_is_not_audited(self) -> None:
        manifest_file = "backends/velox/patches/manifest.json"

        def add(read: str, manifest: dict) -> None:
            if read == manifest_file:
                manifest.pop("generator", None)
                manifest["cases"] = []
        self.assertEqual(manifest_cases.audit(loader(add)), [])



    def test_selected_intersects_distinguishes_buffer_distance(self):
        selected = ROOT / "crates/execution/tests/fixtures/region-overlay/selected-region"
        for reverse in (False, True):
            for form in ("projected", "cte", "carried", "filter"):
                for distance, answer in (("0", "false"), ("0.1", "true")):
                    name = f"near-intersects-{reverse}-{distance}-{form}"
                    with self.subTest(case=name):
                        path = selected / (name + ".tsv")
                        rows = [row.split("\t") for row in path.read_text().splitlines()]
                        if form == "filter" and distance == "0":
                            self.assertEqual(rows, [])
                        else:
                            answers = [row[-1] for row in rows if row[0] == "18"]
                            self.assertTrue(answers, "near-miss row must survive the evaluating relation")
                            self.assertEqual(set(answers), {answer})

    def test_spatialbench_rows_reject_selected_region_corruption(self):
        selected = ROOT / "crates/execution/tests/fixtures/region-overlay/selected-region"
        spec = importlib.util.spec_from_file_location("selected_compare", ROOT / "tools/spatialbench_generalization/run.py")
        comparator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(comparator)
        name = "intersects-False-0.1-cte"
        retained = next(case for case in json.loads((selected / "manifest.json").read_text())["cases"]
                        if case["name"] == name)
        kinds, ordered = retained["kinds"], retained["ordered"]
        expected = (selected / (name + ".tsv")).read_text().splitlines()
        columns = [str(i) for i in range(len(kinds))]
        reference = {"columns": columns, "rows": [[None if c == "\\N" else ["string", c]
                      for c in row.split("\t")] for row in expected]}
        case = {"ordered": ordered, "exact": True, "columns": None, "ties": "none"}
        for mutation in ("reordered", "boolean", "null", "payload", "duplicate", "extra", "multiplicity"):
            with self.subTest(case=name, mutation=mutation), tempfile.TemporaryDirectory() as directory:
                rows = [row.split("\t") for row in expected]
                if mutation in ("boolean", "null", "payload"):
                    index = next(i for i, row in enumerate(rows) if row[-1] == ("\\N" if mutation == "null" else "true"))
                    rows[index][-1 if mutation != "payload" else 3] = "999" if mutation == "payload" else "false"
                elif mutation == "duplicate":
                    rows.remove(next(row for row in rows if rows.count(row) > 1))
                elif mutation == "extra":
                    rows.append(rows[0])
                elif mutation == "multiplicity":
                    duplicated = next(row for row in rows if rows.count(row) > 1)
                    replacement = next(row for row in rows if row != duplicated)
                    rows[rows.index(duplicated)] = replacement.copy()
                    self.assertEqual(len(rows), len(expected))
                else:
                    rows.reverse()
                actual = Path(directory) / "actual.tsv"
                actual.write_text("\t".join(columns) + "\n" + "".join("\t".join(row) + "\n" for row in rows))
                ok, detail = comparator.compare(reference, str(actual), case, None)
                self.assertEqual(ok, mutation == "reordered", detail)
                if mutation != "reordered":
                    self.assertIn("row count" if mutation in ("duplicate", "extra") else "mismatching rows", detail)


class DirectoryMapTests(unittest.TestCase):
    OWNER = "tools/manifest_multi_control.py"

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "tools").mkdir()
        self.owner = self.OWNER
        (self.root / self.owner).parent.mkdir(parents=True, exist_ok=True)
        source = ("from pathlib import Path\n"
                  f"FIXTURE = Path({str(self.root / 'fixtures')!r})\n"
                  "def manifest_sets():\n"
                  "    return {FIXTURE: {'cases': ['a', 'b']},\n"
                  "            FIXTURE / 'child': {'cases': ['c'], 'errors': ['invalid']}}\n")
        (self.root / self.owner).write_text(source)
        for directory, lists in (("fixtures", {"cases": ["a", "b"]}),
                                 ("fixtures/child", {"cases": ["c"], "errors": ["invalid"]})):
            path = self.root / directory / "manifest.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"generator": self.owner, **lists}))
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        self.enterContext(mock.patch.object(manifest_cases, "ROOT", self.root))
        self.enterContext(mock.patch.object(sys, "path", [str(self.root / "tools"), *sys.path]))
        self.assertEqual(manifest_cases.generators(), [self.owner])
        self.assertEqual(manifest_cases.audit(), [])
        self.module = manifest_cases.generator(self.owner)
        self.addCleanup(sys.modules.pop, self.module.__name__, None)
        self.declared = self.module.manifest_sets()

    def test_each_output_and_list_is_required(self) -> None:
        tracked = manifest_cases.tracked("*manifest.json")
        for path in tracked:
            with self.subTest(output=path):
                self.assertEqual(manifest_cases.audit(manifests=[p for p in tracked if p != path]),
                                 [f"{self.owner}: writes {path}, which is not tracked"])
                original = (self.root / path).read_bytes()
                (self.root / path).unlink()
                with self.assertRaises(FileNotFoundError):
                    manifest_cases.audit()
                (self.root / path).write_bytes(original)
                for key in json.loads(original).keys() - {"generator"}:
                    manifest = json.loads(original)
                    del manifest[key]
                    (self.root / path).write_text(json.dumps(manifest))
                    self.assertEqual(manifest_cases.audit(), [f"{path}: {key}: the manifest has no such list"])
                    (self.root / path).write_bytes(original)
                directory = (self.root / path).parent
                with mock.patch.object(self.module, "manifest_sets",
                                       return_value={d: n for d, n in self.declared.items() if d != directory}):
                    self.assertEqual(manifest_cases.audit(), [f"{path}: holds a list, but its generator "
                                                              f"{self.owner} defines no manifest_sets()"])
                self.assertEqual(manifest_cases.audit(), [])

    def test_malformed_and_empty_declarations_fail_closed(self) -> None:
        directory_map = "manifest_sets() must declare a nonempty directory map"
        absolute = "fixture directory must be an absolute Path"
        outside = "fixture directory is outside the root or repeated"
        lists = "fixture directory must declare nonempty lists"
        corpus = "'cases': malformed or empty corpus list"
        relative = {directory.relative_to(self.root): names for directory, names in self.declared.items()}
        cases = (
            (None, directory_map),
            ([], directory_map),
            ({}, directory_map),
            ({"fixtures": {"cases": ["a"]}}, absolute),
            (relative, absolute),
            ({self.module.FIXTURE: None}, lists),
            ({self.module.FIXTURE: ["a"]}, lists),
            ({self.module.FIXTURE: {1: ["a"]}}, "1: malformed or empty corpus list"),
            ({self.module.FIXTURE: {"cases": [""]}}, corpus),
            ({self.module.FIXTURE: {"cases": [1]}}, corpus),
            ({**self.declared, self.module.FIXTURE / "child/..": {"cases": ["a"]}}, outside),
            ({self.root.parent: {"cases": ["a"]}}, outside),
            ({self.module.FIXTURE: {}}, lists),
            ({self.module.FIXTURE: {"cases": []}}, corpus),
            ({self.module.FIXTURE: {"cases": "a"}}, corpus),
            ({self.module.FIXTURE: {"cases": [None]}}, corpus),
            ({self.module.FIXTURE: {"": ["a"]}}, "'': malformed or empty corpus list"),
            ({self.module.FIXTURE: {"cases": ["a", "a"]}}, corpus),
        )
        with contextlib.chdir(self.root):
            self.assertEqual(manifest_cases.audit(), [])
            for declared, diagnostic in cases:
                with self.subTest(declared=declared), \
                        mock.patch.object(self.module, "manifest_sets", return_value=declared), \
                        self.assertRaisesRegex(ValueError, re.escape(f"{self.owner}: {diagnostic}") + r"\Z"):
                    manifest_cases.audit()
            self.assertEqual(manifest_cases.audit(), [])

    def test_missing_unknown_and_duplicate_owners_fail_closed(self) -> None:
        with mock.patch.object(manifest_cases, "generators", return_value=[]):
            self.assertEqual(len(manifest_cases.audit()), len(self.declared))
            self.assertTrue(all("defines no manifest_sets()" in p for p in manifest_cases.audit()))
        for owner in (None, "tools/unknown.py"):
            path = self.root / "fixtures/child/manifest.json"
            original = path.read_bytes()
            manifest = json.loads(original)
            manifest.pop("generator")
            if owner is not None:
                manifest["generator"] = owner
            path.write_text(json.dumps(manifest))
            self.assertEqual(manifest_cases.audit(), [f"fixtures/child/manifest.json: "
                                                      f"does not name its generator {self.owner}"])
            path.write_bytes(original)
        second = self.root / "tools/manifest_duplicate_control.py"
        self.addCleanup(sys.modules.pop, second.stem, None)
        second.write_text((self.root / self.owner).read_text())
        subprocess.run(["git", "add", str(second)], cwd=self.root, check=True)
        found = manifest_cases.audit()
        for path in manifest_cases.tracked("*manifest.json"):
            self.assertIn(f"{path}: owned by multiple generators", found)
        subprocess.run(["git", "rm", "--cached", "-q", str(second)], cwd=self.root, check=True)
        second.unlink()
        self.assertEqual(manifest_cases.audit(), [])


class TopLevelProducerTests(DirectoryMapTests):
    OWNER = "tools/manifest_path_control.py"

    def test_an_external_producer_is_refused(self) -> None:
        external = "fixtures/generate.py"
        (self.root / external).write_text((self.root / self.owner).read_text())
        self.assertEqual(manifest_cases.generators(), [self.owner])
        with self.assertRaisesRegex(ValueError, "is not a tools/\\*.py module"):
            manifest_cases.generator_manifests(external)

    def test_missing_or_altered_case_fails(self) -> None:
        manifest = "fixtures/manifest.json"
        for cases in (["a"], ["a", "wrong"], ["b", "a"], ["a", "b", "b"], []):
            with self.subTest(cases=cases):
                def edit(path: str):
                    value = json.loads((self.root / path).read_text())
                    if path == manifest:
                        value["cases"] = cases
                    return value
                found = manifest_cases.audit(edit)
                self.assertTrue(found, cases)
                self.assertTrue(all(problem.startswith(f"{manifest}: cases:") for problem in found), found)


class ProblemTests(unittest.TestCase):
    def test_order_and_repeats_count(self) -> None:
        names = {"cases": ["a", "b"]}
        self.assertEqual(manifest_cases.problems({"cases": [{"name": "a"}, {"name": "b"}]}, names), [])
        self.assertEqual(manifest_cases.problems({"cases": [{"name": "b"}, {"name": "a"}]}, names),
                         ["cases: the manifest lists the corpus's entries in another order or repeats one"])
        self.assertEqual(manifest_cases.problems({"cases": [{"name": "a"}, {"name": "b"}, {"name": "b"}]},
                                                 names),
                         ["cases: the manifest lists the corpus's entries in another order or repeats one"])

    def test_lists_of_strings_count_by_value(self) -> None:
        names = {"cases": ["a"], "tables": ["zones"]}
        self.assertEqual(manifest_cases.problems({"cases": [{"name": "a"}], "tables": ["zones"]}, names), [])
        self.assertEqual(manifest_cases.problems({"cases": [{"name": "a"}], "tables": []}, names),
                         ["tables: the manifest lacks ['zones']"])

    def test_an_empty_corpus_and_undescribed_lists_fail(self) -> None:
        fixture = manifest_cases.generator("tools/kml_file_fixture.py")
        with mock.patch.object(fixture, "manifest_sets", return_value={}), self.assertRaisesRegex(ValueError, "nonempty directory map"):
            manifest_cases.generator_manifests("tools/kml_file_fixture.py")
        self.assertEqual(manifest_cases.problems({"cases": []}, {"cases": []}),
                         ["cases: the generator's corpus names no entry"])
        self.assertEqual(manifest_cases.problems({"cases": [{"name": "a"}], "errors": [{"name": "e"}]},
                                                 {"cases": ["a"]}),
                         ["errors: the manifest lists it but the generator's corpus names none"])
        self.assertEqual(manifest_cases.problems({}, {"cases": ["a"]}), ["cases: the manifest has no such list"])

    def test_every_list_is_checked_after_one_fails(self) -> None:
        self.assertEqual(manifest_cases.problems({"tables": ["z"]}, {"cases": ["a"], "tables": ["y"]}),
                         ["cases: the manifest has no such list", "tables: the manifest lacks ['y']",
                          "tables: the manifest lists ['z'], which the corpus does not name"])
        self.assertEqual(manifest_cases.problems({"cases": [], "tables": []}, {"cases": [], "tables": ["y"]}),
                         ["cases: the generator's corpus names no entry", "tables: the manifest lacks ['y']"])

    def test_generators_are_top_level_tools_modules_that_define_manifest_sets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools/sub").mkdir(parents=True)
            for path, text in (("tools/a.py", "def manifest_sets():\n"), ("tools/sub/b.py", "def manifest_sets():\n"),
                               ("tools/c.py", "    def manifest_sets(self):\n"), ("tools/d.py", "x = 1\n")):
                (root / path).write_text(text)
            with mock.patch.object(manifest_cases, "ROOT", root), \
                    mock.patch.object(manifest_cases, "tracked",
                                      return_value=["tools/a.py", "tools/c.py", "tools/d.py", "tools/sub/b.py"]):
                self.assertEqual(manifest_cases.generators(), ["tools/a.py"])

    def test_listing_outside_a_repository_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(manifest_cases, "ROOT", Path(directory)), \
                self.assertRaises(subprocess.CalledProcessError):
            manifest_cases.tracked("*manifest.json")

    def test_check_exits_with_the_problems(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({"cases": [{"name": "a"}]}))
            manifest_cases.check(path, {"cases": ["a"]})
            with self.assertRaisesRegex(SystemExit, r"manifest\.json: cases: the manifest lacks \['b'\]"):
                manifest_cases.check(path, {"cases": ["a", "b"]})

    def test_a_generator_outside_tools_is_refused(self) -> None:
        for generator in ("elsewhere/gen.py", "x/gen.py", "tools/gen.txt", "tools/gen.md", "tools/sub/gen.py"):
            with self.subTest(generator=generator), \
                    self.assertRaisesRegex(ValueError, "is not a tools/\\*.py module"):
                manifest_cases.generator_manifests(generator)

    def test_untracked_tools_are_not_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            (root / "tools/untracked.py").write_text("def manifest_sets(): return {}\n")
            (root / "tools/outside.py").symlink_to(root.parent / "outside.py")
            with mock.patch.object(manifest_cases, "ROOT", root), \
                    mock.patch.object(manifest_cases, "tracked", return_value=[]):
                self.assertEqual(manifest_cases.generators(), [])

    def test_generators_import_without_tools_on_the_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "defines no manifest_sets"):
            manifest_cases.generator_manifests("tools/manifest_cases.py")
        path = str(ROOT / "tools/manifest_cases.py")
        code = ("import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('manifest_cases', {path!r})\n"
                "module = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(module)\n"
                "print(list(module.generator_manifests('tools/kml_file_fixture.py').values())[0]['cases'][0])\n")
        with tempfile.TemporaryDirectory() as directory:
            ran = subprocess.run([sys.executable, "-I", "-c", code], cwd=directory, capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertTrue(ran.stdout.strip(), ran.stderr)


if __name__ == "__main__":
    unittest.main()
