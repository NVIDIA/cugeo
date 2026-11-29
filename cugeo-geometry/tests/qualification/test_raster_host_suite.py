# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controlled failure tests for the raster host merge suite's setup, lane summary and cugeo-proj host delegate."""

from __future__ import annotations

import os
import json
import itertools
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/raster_host_suite.sh"
DELEGATE = ROOT.parent / "cugeo-raster/tools/test-merge-host.sh"
ARCHITECTURE = ROOT.parent / "cugeo-raster/tools/test-architecture.sh"
PREPARE = ROOT.parent / "cugeo-raster/tools/prepare-host-python.py"
NATIVE = ROOT.parent / "cugeo-raster/tools/test-native.sh"
PROJ_DELEGATE = ROOT.parent / "cugeo-proj/tools/test-merge-host.sh"
sys.path.insert(0, str(ROOT / "tools"))
from membership import coverage, tables  # noqa: E402


class RasterHostSuiteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in ("cugeo-geometry/tools/ci_image", "cugeo-proj/tools", "cugeo-proj/cugeo/proj", "cugeo-raster/tools",
                          "cugeo-raster/scripts", "base-packages/osgeo", "base-packages/packaging",
                          "cugeo-raster/tests/data", "cugeo-raster/docs",
                          "bin", "build", "logs"):
            (self.root / directory).mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.root / "cugeo-geometry/tools/raster_host_suite.sh")
        shutil.copyfile(DELEGATE, self.root / "cugeo-raster/tools/test-merge-host.sh")
        shutil.copyfile(PREPARE, self.root / "cugeo-raster/tools/prepare-host-python.py")
        shutil.copyfile(DELEGATE.parents[1] / "pyproject.toml", self.root / "cugeo-raster/pyproject.toml")
        shutil.copyfile(DELEGATE.parents[1] / "uv.lock", self.root / "cugeo-raster/uv.lock")
        (self.root / "cugeo-geometry/tools/ci_image/raster-reference.py").write_text(textwrap.dedent('''\
            import os, pathlib, sys
            mode, config, prefix, contract = sys.argv[1:]
            if mode != "check": sys.exit(64)
            pathlib.Path(config).read_text()
            pathlib.Path(contract).read_text()
            print('{"stub_reference": true}')
            sys.exit(int(os.environ.get("STUB_REFERENCE_EXIT", "0")))
        '''))
        (self.root / "cugeo-geometry/tools/ci_image/raster-reference.json").write_text("{}\n")
        (self.root / "cugeo-raster/docs/qualification-contract.md").write_text("fixture contract\n")
        (self.root / "cugeo-proj/cugeo/proj/__init__.py").write_text("")
        (self.root / "cugeo-raster/scripts/generate_jpeg2000_qualification.py").write_text(
            'GDAL_VERSION = "fixture-release"\n')
        (self.root / "base-packages/osgeo/__init__.py").write_text("")
        (self.root / "base-packages/jsonschema.py").write_text(
            'import os\nif os.environ.get("STUB_JSONSCHEMA") == "missing":\n'
            '    raise ModuleNotFoundError("No module named \'jsonschema\'", name="jsonschema")\n')
        (self.root / "base-packages/numpy.py").write_text(
            'import os\nif os.environ.get("STUB_NUMPY") == "missing":\n'
            '    raise ModuleNotFoundError("No module named \'numpy\'", name="numpy")\n'
            '__version__ = "1.26.4"\nuint16 = int\n'
            'def array(value, dtype): return value\n'
            'def array_equal(left, right): return left == right\n')
        (self.root / "base-packages/packaging/__init__.py").write_text(
            'import os\nif os.environ.get("STUB_PACKAGING") == "missing":\n'
            '    raise ModuleNotFoundError("No module named \'packaging\'", name="packaging")\n')
        (self.root / "base-packages/packaging/version.py").write_text('Version = str\n')
        (self.root / "base-packages/packaging/requirements.py").write_text(
            'import os\nclass Requirement:\n'
            '    def __init__(self, text):\n'
            '        self.name = "numpy" if text.startswith("numpy") else "affine"\n'
            '        self.specifier = self\n'
            '    def __contains__(self, version): return os.environ.get("STUB_NUMPY_RANGE") != "wrong"\n')
        (self.root / "base-packages/osgeo/gdal_array.py").write_text(
            'import os\nif os.environ.get("STUB_GDAL_ARRAY") == "missing":\n'
            '    raise ImportError("controlled unusable gdal_array")\n')
        (self.root / "base-packages/osgeo/gdal.py").write_text(textwrap.dedent('''\
            import os
            GDT_UInt16 = 2
            def VersionInfo(name): return os.environ.get("STUB_GDAL_VERSION", "fixture-release")
            def UseExceptions(): pass
            class MemoryBand:
                def WriteArray(self, value): self.value = value
                def ReadAsArray(self): return [] if os.environ.get("STUB_ARRAY_READ") == "wrong" else self.value
                def GetRasterBand(self, index): return self
                def Create(self, *args): return self
            def GetDriverByName(name): return MemoryBand()
        '''))
        self.script("bin/git", """
            if [[ $* == *--is-shallow-repository* ]]; then
              if [[ ${STUB_HISTORY:-false} == missing ]]; then exit 1; fi
              echo "${STUB_HISTORY:-false}"
            elif [[ $* == *--verify*HEAD* ]]; then
              exit 0
            else
              exit 1
            fi
        """)
        self.script("bin/python3", '[ "${STUB_IMPORT_EXIT:-0}" = 0 ] || exit "$STUB_IMPORT_EXIT"\n'
                    + f'exec {shlex.quote(sys.executable)} "$@"')
        uv = self.root / "bin/uv"
        uv.write_text(f'#!{sys.executable}\n' + textwrap.dedent('''\
            import os, pathlib, shutil, subprocess, sys
            args = sys.argv[1:]
            def option(name): return args[args.index(name) + 1]
            stage = "install" if args[:2] == ["pip", "install"] else args[0]
            if stage == "install" and "--requirement" not in args:
                stage = "raster_install" if "--editable" in args else "proj_install"
            status = int(os.environ.get("STUB_" + stage.upper() + "_EXIT", "0"))
            if status: sys.exit(status)
            if args[0] == "export":
                pathlib.Path(option("--output-file")).write_text("affine==3.0.1\\n")
            elif args[0] == "venv":
                subprocess.run([option("--python"), "-m", "venv", "--without-pip", args[-1]], check=True)
            elif args[:2] == ["pip", "install"]:
                python = option("--python")
                site = pathlib.Path(subprocess.check_output(
                    [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
                if stage == "raster_install":
                    project = pathlib.Path(args[-1])
                    if project != pathlib.Path(__file__).resolve().parents[1] / "cugeo-raster":
                        sys.exit(64)
                    if not pathlib.Path(os.environ["CUGEO_RASTER_PREBUILT_LIBRARY"]).is_file():
                        sys.exit(66)
                elif stage == "proj_install":
                    project = pathlib.Path(args[-1])
                    if project != pathlib.Path(__file__).resolve().parents[1] / "cugeo-proj":
                        sys.exit(64)
                    if os.environ.get("STUB_PRIVATE_PROJ") == "wrong-origin":
                        (site / "cugeo_proj_source.pth").write_text(str(project) + "\\n")
                    elif os.environ.get("STUB_PRIVATE_PROJ") != "missing":
                        shutil.copytree(project / "cugeo", site / "cugeo", dirs_exist_ok=True)
                else:
                    if os.environ.get("STUB_AFFINE") != "missing":
                        (site / "affine.py").write_text("__version__ = " + repr(os.environ.get("STUB_AFFINE_VERSION", "3.0.1")) + "\\n")
                    if os.environ.get("STUB_PRIVATE_NUMPY") == "replace":
                        shutil.copyfile(pathlib.Path(os.environ["PYTHONPATH"]) / "numpy.py", site / "numpy.py")
            else:
                sys.exit(64)
        '''))
        uv.chmod(0o755)
        self.script("bin/cargo", """
            if [[ $PWD == */cugeo-raster ]]; then
              if [[ ${STUB_RASTER_BUILD_EXIT:-0} != 0 ]]; then exit "$STUB_RASTER_BUILD_EXIT"; fi
              if [[ ${STUB_RASTER_LIBRARY:-present} == present ]]; then
                mkdir -p "$CARGO_TARGET_DIR/debug"
                echo library >"$CARGO_TARGET_DIR/debug/libcugeo_raster.so"
              fi
            elif [[ ${STUB_LIBRARY:-present} == present ]]; then
              mkdir -p "$CARGO_TARGET_DIR/release"
              echo library >"$CARGO_TARGET_DIR/release/libcugeo_proj.so"
            fi
        """)
        self.script("cugeo-raster/scripts/fetch_test_fixture.sh", """
            if [[ ${STUB_FIXTURE:-present} == fail ]]; then exit 1; fi
            if [[ ${STUB_FIXTURE:-present} == present ]]; then
              echo fixture >"$(dirname "$0")/../tests/data/sentinel2_bgr_10m_1001x1001.tif"
            fi
        """)
        self.script("cugeo-raster/tools/test-architecture.sh", """
            [[ -z ${EXPECTED_LIBRARY:-} || ${CUGEO_PROJ_LIBRARY:-} == "$EXPECTED_LIBRARY" ]]
            [[ -z ${EXPECTED_PYTHON:-} || ${PYTHON:-} == "$EXPECTED_PYTHON" ]]
            [[ -z ${EXPECTED_CARGO:-} || $(command -v cargo) == "$EXPECTED_CARGO" ]]
            mkdir -p "$CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT/runs"
            PYTHONPATH=. "$PYTHON" -c 'import affine, numpy, cugeo.proj, json, sys; print(json.dumps({"affine": [affine.__version__, affine.__file__], "numpy": [numpy.__version__, numpy.__file__], "cugeo_proj": cugeo.proj.__file__, "prefix": sys.prefix}))' \
              >"$CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT/python-lane.json"
            if [[ ${STUB_SUMMARY-unset} != missing ]]; then
              printf '%b' "${STUB_SUMMARY-host-format\\tPASS\\tformat.log\\nhost-native\\tPASS\\tnative.log\\nhost-extensions\\tPASS\\textensions.log\\n}" \
                >"$CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT/runs/host.tsv"
            fi
            if [[ ${STUB_AMBIGUOUS:-0} == 1 ]]; then
              cp "$CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT/runs/host.tsv" \
                "$CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT/runs/other.tsv"
            fi
            exit "${STUB_LANE_EXIT:-0}"
        """)
        self.script("cugeo-proj/tools/test-merge-host.sh", """
            printf '%s\\n' "$@" >"$(dirname "$0")/../arguments"
            exit "${STUB_PROJ_EXIT:-0}"
        """)
        self.env = os.environ | {"PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
                                 "PYTHON": str(self.root / "bin/python3"), "PYTHONDONTWRITEBYTECODE": "1",
                                 "CUGEO_RASTER_RASTERIO_PYTHON": sys.executable,
                                 "PYTHONPATH": str(self.root / "base-packages")}

    def script(self, name: str, body: str) -> None:
        path = self.root / name
        path.write_text("#!/usr/bin/env bash\nset -e\n" + body)
        path.chmod(0o755)

    def run_suite(self, **changes: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["/bin/bash", str(self.root / "cugeo-geometry/tools/raster_host_suite.sh"),
                               "build", "logs"],
                              cwd=self.root, env=self.env | changes, capture_output=True, text=True, timeout=30)

    def run_delegate(self, **changes: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["/bin/bash", str(self.root / "cugeo-raster/tools/test-merge-host.sh"),
                               "build", "logs"], cwd=self.root, env=self.env | changes,
                              capture_output=True, text=True, timeout=30)

    def test_raster_host_entry_points_preserve_all_results(self) -> None:
        architecture = self.root / "cugeo-raster/tools/test-architecture.sh"
        shutil.copyfile(ARCHITECTURE, architecture)
        architecture.chmod(0o755)
        (self.root / "cugeo-raster/tools/check-rust-format.py").write_text(
            'import os, sys\nprint("format log")\nsys.exit(int(os.environ["FORMAT_EXIT"]))\n')
        self.script("cugeo-raster/tools/test-native.sh", 'echo native log\nexit "$NATIVE_EXIT"')
        self.script("cugeo-raster/tools/test-extension-builds.sh",
                    '[[ $1 == host ]]\necho extensions log\nexit "$EXTENSIONS_EXIT"')
        for entry in ("architecture", "delegate"):
            for format_exit, native_exit, extensions_exit in itertools.product((0, 1), repeat=3):
                with self.subTest(entry=entry, format_exit=format_exit, native_exit=native_exit,
                                  extensions_exit=extensions_exit):
                    evidence = self.root / "logs/raster-host-evidence"
                    shutil.rmtree(evidence, ignore_errors=True)
                    changes = {"FORMAT_EXIT": str(format_exit), "NATIVE_EXIT": str(native_exit),
                               "EXTENSIONS_EXIT": str(extensions_exit)}
                    if entry == "architecture":
                        result = subprocess.run(["bash", str(architecture), "host"], cwd=self.root,
                                                env=self.env | changes | {"CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT": str(evidence)},
                                                capture_output=True, text=True, timeout=30)
                    else:
                        result = self.run_delegate(**changes)
                    self.assertEqual(result.returncode == 0, format_exit == native_exit == extensions_exit == 0,
                                     result.stdout + result.stderr)
                    summaries = list((evidence / "runs").glob("*.tsv"))
                    self.assertEqual(len(summaries), 1)
                    rows = [line.split("\t") for line in summaries[0].read_text().splitlines()]
                    self.assertEqual([(row[0], row[1]) for row in rows],
                                     [("host-format", "FAIL" if format_exit else "PASS"),
                                      ("host-native", "FAIL" if native_exit else "PASS"),
                                      ("host-extensions", "FAIL" if extensions_exit else "PASS")])
                    for row, message in zip(rows, ("format log", "native log", "extensions log")):
                        self.assertEqual(Path(row[2]).read_text().strip(), message)

    def assert_setup_did_not_reach_host_tests(self) -> None:
        evidence = self.root / "logs/raster-host-evidence"
        for path in ("python-private.json", "python-lane.json", "runs/host.tsv"):
            self.assertFalse((evidence / path).exists(), path)

    def assert_preflight_did_not_reach_delegates(self) -> None:
        self.assertFalse((self.root / "build/raster-host").exists())
        self.assertFalse((self.root / "cugeo-proj/arguments").exists())

    def test_missing_reference_variable_stops_before_delegates(self) -> None:
        self.env.pop("CUGEO_RASTER_RASTERIO_PYTHON")
        result = self.run_suite()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_preflight_did_not_reach_delegates()

    def test_unavailable_reference_interpreter_stops_before_delegates(self) -> None:
        result = self.run_suite(CUGEO_RASTER_RASTERIO_PYTHON=str(self.root / "missing-python"))
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_preflight_did_not_reach_delegates()

    def test_failing_reference_check_stops_before_delegates(self) -> None:
        result = self.run_suite(STUB_REFERENCE_EXIT="19")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_preflight_did_not_reach_delegates()

    def test_passing_reference_check_reaches_mandatory_delegates(self) -> None:
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        evidence = self.root / "logs/raster-host-evidence"
        self.assertEqual(json.loads((evidence / "python-rasterio-reference.json").read_text()),
                         {"stub_reference": True})
        self.assertTrue((evidence / "runs/host.tsv").is_file())
        self.assertEqual((self.root / "cugeo-proj/arguments").read_text().splitlines(),
                         [str(self.root / "build"), str(self.root / "logs")])

    def test_complete_host_summary_passes(self) -> None:
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_complete_summary_requires_each_stage_once_and_passed(self) -> None:
        stages = ("host-format", "host-native", "host-extensions")
        rows = [f"{stage}\\tPASS\\t{stage}.log\\n" for stage in stages]
        for index, stage in enumerate(stages):
            row = rows[index]
            replacements = {
                "missing": [],
                "duplicate": [row, row],
                "unknown": [row.replace(stage, "unknown")],
                "failure": [row.replace("\\tPASS\\t", "\\tFAIL\\t")],
                "skip": [row.replace("\\tPASS\\t", "\\tSKIP\\t")],
                "missing-log": [f"{stage}\\tPASS\\t\\n"],
            }
            for violation, replacement in replacements.items():
                with self.subTest(stage=stage, violation=violation):
                    changed = rows[:index] + replacement + rows[index + 1:]
                    result = self.run_suite(STUB_SUMMARY="".join(changed))
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("summary is incomplete or contains a failure", result.stderr)
                    restored = self.run_suite(STUB_SUMMARY="".join(rows))
                    self.assertEqual(restored.returncode, 0, restored.stdout + restored.stderr)

    def test_runtime_is_installed_privately_without_changing_base(self) -> None:
        base = self.root / "base-packages"
        before = {path.relative_to(base): path.read_bytes() for path in base.rglob("*") if path.is_file()}
        self.assertFalse((base / "affine.py").exists())
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(before, {path.relative_to(base): path.read_bytes() for path in base.rglob("*") if path.is_file()})
        lane = json.loads((self.root / "logs/raster-host-evidence/python-lane.json").read_text())
        environment = self.root / "build/raster-host/python"
        self.assertEqual(lane["affine"][0], "3.0.1")
        self.assertTrue(Path(lane["affine"][1]).is_relative_to(environment))
        self.assertEqual(lane["numpy"], ["1.26.4", str(base / "numpy.py")])
        self.assertEqual(lane["prefix"], str(environment))
        self.assertTrue(Path(lane["cugeo_proj"]).is_relative_to(environment))

    def test_private_runtime_overrides_base_affine(self) -> None:
        module = self.root / "base-packages/affine.py"
        module.write_text('__version__ = "9.9.0"\n')
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(module.read_text(), '__version__ = "9.9.0"\n')
        lane = json.loads((self.root / "logs/raster-host-evidence/python-lane.json").read_text())
        self.assertEqual(lane["affine"][0], "3.0.1")

    def test_selected_base_venv_retains_its_packages(self) -> None:
        base = self.root / "base-venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(base)], check=True)
        python = base / "bin/python"
        site = Path(subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
        shutil.copytree(self.root / "base-packages", site, dirs_exist_ok=True)
        result = self.run_suite(PYTHON=str(python), PYTHONPATH="")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads((self.root / "logs/raster-host-evidence/python-base.json").read_text())
        lane = json.loads((self.root / "logs/raster-host-evidence/python-lane.json").read_text())
        self.assertEqual(record["prefix"], str(base))
        self.assertEqual(record["numpy"], ["1.26.4", str(site / "numpy.py")])
        self.assertEqual(lane["numpy"], record["numpy"])

    def test_provisioning_failures_do_not_reach_host_tests(self) -> None:
        for stage in ("EXPORT", "VENV", "INSTALL", "PROJ_INSTALL"):
            with self.subTest(stage=stage):
                result = self.run_delegate(**{f"STUB_{stage}_EXIT": "19"})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("private Python provisioning failed", result.stderr)
                self.assert_setup_did_not_reach_host_tests()

    def test_raster_preparation_failures_do_not_reach_host_tests(self) -> None:
        evidence = self.root / "logs/raster-host-evidence"
        for changes in ({"STUB_RASTER_BUILD_EXIT": "19"},
                        {"STUB_RASTER_LIBRARY": "missing"},
                        {"STUB_RASTER_INSTALL_EXIT": "19"}):
            with self.subTest(changes=changes):
                shutil.rmtree(evidence, ignore_errors=True)
                result = self.run_delegate(**changes)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((evidence / "python-private.json").is_file())
                self.assertFalse((evidence / "python-lane.json").exists())
                self.assertEqual(list((evidence / "runs").glob("*.tsv")), [])
                restored = self.run_delegate()
                self.assertEqual(restored.returncode, 0, restored.stdout + restored.stderr)

    def test_base_array_and_dependency_failures_do_not_reach_host_tests(self) -> None:
        for changes, diagnostic in (({"STUB_JSONSCHEMA": "missing"}, "jsonschema"),
                                    ({"STUB_NUMPY": "missing"}, "numpy"),
                                    ({"STUB_NUMPY_RANGE": "wrong"}, "NumPy"),
                                    ({"STUB_GDAL_ARRAY": "missing"}, "gdal_array"),
                                    ({"STUB_ARRAY_READ": "wrong"}, "array round trip failed")):
            with self.subTest(changes=changes):
                result = self.run_delegate(**changes)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
                self.assert_setup_did_not_reach_host_tests()

    def test_stale_private_environment_is_rebuilt_and_failed_setup_is_not_reused(self) -> None:
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        marker = self.root / "build/raster-host/python/stale"
        marker.write_text("incomplete environment")
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(marker.exists())
        result = self.run_suite(STUB_EXPORT_EXIT="19")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "logs/raster-host-evidence/python-private.json").exists())
        self.assertFalse((self.root / "build/raster-host/python").exists())

    def test_private_numpy_replacement_is_refused(self) -> None:
        result = self.run_delegate(STUB_PRIVATE_NUMPY="replace")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed the base GDAL/NumPy pair", result.stderr)
        self.assert_setup_did_not_reach_host_tests()

    def test_base_affine_cannot_replace_a_missing_private_install(self) -> None:
        (self.root / "base-packages/affine.py").write_text('__version__ = "3.0.1"\n')
        result = self.run_delegate(STUB_AFFINE="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("affine must be installed in the private environment", result.stderr)
        self.assert_setup_did_not_reach_host_tests()

    def test_base_proj_cannot_replace_a_missing_or_source_private_install(self) -> None:
        package = self.root / "base-packages/cugeo/proj"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        for state in ("missing", "wrong-origin"):
            with self.subTest(state=state):
                result = self.run_delegate(STUB_PRIVATE_PROJ=state)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("cugeo-proj must be installed in the private environment", result.stderr)
                self.assert_setup_did_not_reach_host_tests()

    def test_missing_history_fails(self) -> None:
        result = self.run_suite(STUB_HISTORY="true")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("full Git history", result.stderr)

    def test_unavailable_history_fails(self) -> None:
        result = self.run_suite(STUB_HISTORY="missing")
        self.assertNotEqual(result.returncode, 0)

    def test_missing_library_fails(self) -> None:
        result = self.run_suite(STUB_LIBRARY="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("library missing", result.stderr)

    def test_missing_fixture_fails(self) -> None:
        result = self.run_suite(STUB_FIXTURE="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fixture missing", result.stderr)

    def test_fixture_fetch_failure_fails(self) -> None:
        result = self.run_suite(STUB_FIXTURE="fail")
        self.assertNotEqual(result.returncode, 0)

    def test_format_failure_is_not_masked_by_native_pass(self) -> None:
        result = self.run_suite(STUB_SUMMARY="host-format\\tFAIL\\tformat.log\\nhost-native\\tPASS\\tnative.log\\n"
                                            "host-extensions\\tPASS\\textensions.log\\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("summary is incomplete or contains a failure", result.stderr)

    def test_empty_summary_fails(self) -> None:
        result = self.run_suite(STUB_SUMMARY="")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("summary missing", result.stderr)

    def test_missing_summary_fails(self) -> None:
        stale = self.root / "logs/raster-host-evidence/runs/old.tsv"
        stale.parent.mkdir(parents=True)
        stale.write_text("host-format\tPASS\told.log\nhost-native\tPASS\told.log\n"
                         "host-extensions\tPASS\told.log\n")
        result = self.run_suite(STUB_SUMMARY="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("summary missing", result.stderr)

    def test_incomplete_summary_fails(self) -> None:
        result = self.run_suite(STUB_SUMMARY="host-native\\tPASS\\tnative.log\\n")
        self.assertNotEqual(result.returncode, 0)

    def test_unrecognized_summary_fails(self) -> None:
        result = self.run_suite(STUB_SUMMARY="host-format\\tPASS\\tformat.log\\nother\\tPASS\\tnative.log\\n"
                                            "host-extensions\\tPASS\\textensions.log\\n")
        self.assertNotEqual(result.returncode, 0)

    def test_lane_failure_with_pass_rows_fails(self) -> None:
        result = self.run_suite(STUB_LANE_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("lane exited 1", result.stderr)

    def test_ambiguous_summary_fails(self) -> None:
        result = self.run_suite(STUB_AMBIGUOUS="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("summary missing or ambiguous", result.stderr)

    def test_malformed_summary_rows_fail(self) -> None:
        for row in ("host-format\\tPASS", "host-format\\tPASS\\t"):
            with self.subTest(row=row):
                result = self.run_suite(STUB_SUMMARY=row + "\\nhost-native\\tPASS\\tnative.log\\n"
                                                         "host-extensions\\tPASS\\textensions.log\\n")
                self.assertNotEqual(result.returncode, 0)

    def test_selected_interpreter_import_failure_fails(self) -> None:
        result = self.run_suite(STUB_IMPORT_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("generator-pinned GDAL", result.stderr)

    def test_interpreter_without_packaging_fails(self) -> None:
        result = self.run_delegate(STUB_PACKAGING="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No module named 'packaging'", result.stderr)
        self.assertIn("base NumPy, jsonschema, packaging and generator-pinned GDAL", result.stderr)

    def test_interpreter_without_affine_fails(self) -> None:
        result = self.run_delegate(STUB_AFFINE="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No module named 'affine'", result.stderr)
        self.assert_setup_did_not_reach_host_tests()

    def test_wrong_affine_release_fails_under_optimization(self) -> None:
        for optimize in ("", "1", "-O"):
            if optimize == "-O":
                self.script("bin/python3", f'exec {shlex.quote(sys.executable)} -O "$@"')
            for version in ("3.0.0", "3.0.2", "3.1.0"):
                with self.subTest(optimize=optimize, version=version):
                    result = self.run_delegate(STUB_AFFINE_VERSION=version,
                                               PYTHONOPTIMIZE="" if optimize == "-O" else optimize)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("requires affine 3.0.1", result.stderr)
                    self.assertIn(version, result.stderr)
                    self.assert_setup_did_not_reach_host_tests()

    def test_lane_receives_built_library_and_selected_interpreter(self) -> None:
        result = self.run_suite(PYTHON="./bin/python3", CUGEO_PROJ_LIBRARY="/foreign/libcugeo_proj.so",
                                EXPECTED_PYTHON=str(self.root / "build/raster-host/python/bin/python"),
                                EXPECTED_LIBRARY=str(self.root / "build/raster-host/proj/release/libcugeo_proj.so"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_interpreter_directory_does_not_replace_cargo(self) -> None:
        (self.root / "interpreter").mkdir()
        shutil.copy(self.root / "bin/python3", self.root / "interpreter/python")
        shutil.copy(self.root / "bin/python3", self.root / "interpreter/python3")
        self.script("interpreter/cargo", "exit 91")
        result = self.run_suite(PYTHON=str(self.root / "interpreter/python"),
                                EXPECTED_CARGO=str(self.root / "bin/cargo"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_proj_lane_failure_fails_beside_a_passing_raster_lane(self) -> None:
        result = self.run_suite(STUB_PROJ_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("proj host lane exited 1", result.stderr)

    def test_missing_proj_delegate_fails(self) -> None:
        (self.root / "cugeo-proj/tools/test-merge-host.sh").unlink()
        result = self.run_suite()
        self.assertNotEqual(result.returncode, 0)

    def test_proj_delegate_receives_the_build_and_log_directories(self) -> None:
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.root / "cugeo-proj/arguments").read_text().splitlines(),
                         [str(self.root / "build"), str(self.root / "logs")])

    def test_missing_delegate_fails(self) -> None:
        (self.root / "cugeo-raster/tools/test-merge-host.sh").unlink()
        result = self.run_suite()
        self.assertNotEqual(result.returncode, 0)

    def test_wrong_gdal_release_fails_under_optimization(self) -> None:
        for optimize in ("", "1", "-O"):
            with self.subTest(optimize=optimize):
                if optimize == "-O":
                    self.script("bin/python3", f'exec {shlex.quote(sys.executable)} -O "$@"')
                result = self.run_delegate(STUB_GDAL_VERSION="wrong-release",
                                           PYTHONOPTIMIZE="" if optimize == "-O" else optimize)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("requires GDAL", result.stderr)

    def test_generator_pin_change_controls_acceptance(self) -> None:
        (self.root / "cugeo-raster/scripts/generate_jpeg2000_qualification.py").write_text(
            'GDAL_VERSION = "changed-fixture-release"\n')
        result = self.run_delegate(PYTHONOPTIMIZE="1")
        self.assertNotEqual(result.returncode, 0)
        result = self.run_delegate(STUB_GDAL_VERSION="changed-fixture-release", PYTHONOPTIMIZE="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_generator_pin_fails_under_optimization(self) -> None:
        module = self.root / "cugeo-raster/scripts/generate_jpeg2000_qualification.py"
        for source in ("", "GDAL_VERSION = None\n", 'GDAL_VERSION = ""\n', None):
            with self.subTest(source=source):
                if source is None:
                    module.unlink()
                else:
                    module.write_text(source)
                result = self.run_delegate(PYTHONOPTIMIZE="1")
                self.assertNotEqual(result.returncode, 0)

    def test_delegate_propagates_exit_without_grading_summary(self) -> None:
        for status in ("0", "7"):
            with self.subTest(status=status):
                result = self.run_delegate(STUB_LANE_EXIT=status,
                    STUB_SUMMARY="host-format\\tFAIL\\tformat.log\\nhost-native\\tPASS\\tnative.log\\n"
                                 "host-extensions\\tPASS\\textensions.log\\n")
                self.assertEqual(result.returncode, int(status), result.stdout + result.stderr)

    def test_extra_summary_row_fails(self) -> None:
        result = self.run_suite(STUB_SUMMARY="host-format\\tPASS\\tformat.log\\nhost-native\\tPASS\\tnative.log\\n"
                                            "host-extensions\\tPASS\\textensions.log\\n"
                                            "host-native\\tPASS\\tduplicate.log\\n")
        self.assertNotEqual(result.returncode, 0)

    def test_native_clippy_environment_preserves_other_host_checks(self) -> None:
        shutil.copyfile(NATIVE, self.root / "cugeo-raster/tools/test-native.sh")
        shutil.copyfile(NATIVE.with_name("native-test-environment.sh"),
                        self.root / "cugeo-raster/tools/native-test-environment.sh")
        target = self.root / "native-target"
        (target / "debug").mkdir(parents=True)
        (target / "debug/libcugeo_raster.so").write_text("native output fixture\n")
        for name in ("test-api-surface.sh", "test-rust-package.sh", "test-c.sh", "test-cpp.sh"):
            self.script("cugeo-raster/tools/" + name, "exit 0")
        log_environment = '''printf '%s\\t%s\\t%s\\t%s\\t%s\\n' "$1" "${CLIPPY_CONF_DIR-unset}" \\
          "${CARGO_ENCODED_RUSTFLAGS-unset}" "${RUSTFLAGS-unset}" "${CARGO_BUILD_RUSTFLAGS-unset}" >>"$ENV_LOG"'''
        list_tests = """case " $* " in
        *" --doc geolocation -- --list "*)
          if [[ ${STUB_GEOLOCATION_DOCTESTS:-present} == present ]]; then
            printf '%s\\n' \
              "src/geolocation.rs - geolocation::CoordinateView<'a>::from_slice (line 62): test" \
              "src/geolocation.rs - geolocation::CoordinateView<'a>::from_slice (line 71): test" \
              "src/geolocation.rs - geolocation::CoordinateView<'a>::from_slice (line 75): test"
          fi;;
        *" --list "*)
          printf '%s\\n' 'jpeg2000_batch_accounting::tests::stub: test' 'nvjpeg2k_error::tests::stub: test';;
        esac"""
        self.script("bin/cargo", log_environment + "\n" + list_tests)
        self.script("cugeo-raster/tools/test-abi.sh", 'set -- abi\n' + log_environment)
        self.script("bin/selected-python", 'printf "%s\\n" "$*" >>"$PYTHON_LOG"\n'
                    'if [[ ${1:-} == -c && ${2:-} == "import sys; print(sys.executable)" ]]; then\n'
                    '  printf "%s\\n" "$0"\n'
                    'fi')
        self.script("bin/python3", "exit 0")
        environment = self.env | {"PYTHON": str(self.root / "bin/selected-python"),
                                  "CARGO_TARGET_DIR": str(target),
                                  "RUSTFLAGS": "-A clippy::unnecessary_cast",
                                  "CARGO_BUILD_RUSTFLAGS": "-A clippy::all",
                                  "CARGO_ENCODED_RUSTFLAGS": "-Aclippy::all",
                                  "CLIPPY_CONF_DIR": "/caller/config", "ENV_LOG": str(self.root / "env.log"),
                                  "PYTHON_LOG": str(self.root / "python.log")}
        result = subprocess.run(["/bin/bash", str(self.root / "cugeo-raster/tools/test-native.sh")],
                                env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        seen = [line.split("\t") for line in (self.root / "env.log").read_text().splitlines()]
        caller = ["/caller/config", "-Aclippy::all", "-A clippy::unnecessary_cast", "-A clippy::all"]
        self.assertIn(["clippy", "unset", "", *caller[2:]], seen)
        for name in ("test", "build", "abi"):
            self.assertIn([name, *caller], seen)
        calls = (self.root / "python.log").read_text()
        self.assertIn("tools/check-no-hidden-transfers.py", calls)
        self.assertIn("-m unittest discover -s python_tests -v", calls)
        missing = subprocess.run(["/bin/bash", str(self.root / "cugeo-raster/tools/test-native.sh")],
                                 env=environment | {"STUB_GEOLOCATION_DOCTESTS": "missing"},
                                 capture_output=True, text=True, timeout=30)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("missing geolocation borrow/type contracts", missing.stderr)


PASSING_REPORT = '<testsuites><testsuite tests="3" failures="0" errors="0" skipped="1"/></testsuites>'


class ProjHostDelegateTests(unittest.TestCase):
    """cugeo-proj's host delegate against a stub checkout: cargo, cc, uv's environment, the generator and pytest
    are stubs; the delegate and its report grading are real."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.proj = self.root / "cugeo-proj"
        for directory in ("cugeo-proj/tools/cugeo_proj_dev/qa", "cugeo-proj/python_tests", "bin"):
            (self.root / directory).mkdir(parents=True)
        shutil.copyfile(PROJ_DELEGATE, self.proj / "tools/test-merge-host.sh")
        (self.proj / "tools/cugeo_proj_dev/qa/verify.py").write_text(
            'PROJ_ORACLE_TESTS = ("python_tests/test_oracle.py",)\n')
        (self.proj / "python_tests/test_oracle.py").write_text("")
        (self.proj / "tools/generate.py").write_text(
            'import os, sys\nassert sys.argv[1:] == ["--check"]\nsys.exit(int(os.environ.get("STUB_GENERATE_EXIT", "0")))\n')
        (self.proj / "pytest.py").write_text(
            "import os, sys\n"
            "report = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--junitxml='))\n"
            "with open(os.environ['PYTEST_LOG'], 'w') as log:\n"
            "    log.write('\\n'.join([os.environ.get('CUGEO_PROJ_LIBRARY', ''), *sys.argv[1:]]))\n"
            "if os.environ.get('STUB_REPORT', 'pass') != 'missing':\n"
            f"    open(report, 'w').write(os.environ.get('STUB_REPORT', {PASSING_REPORT!r}))\n"
            "sys.exit(int(os.environ.get('STUB_PYTEST_EXIT', '0')))\n")
        self.script("bin/cargo", """
            if [[ ${STUB_LIBRARY:-present} == present ]]; then
              mkdir -p "$CARGO_TARGET_DIR/release"
              echo library >"$CARGO_TARGET_DIR/release/libcugeo_proj.so"
            fi
        """)
        self.script("bin/cc", textwrap.dedent("""\
            printf '%s\\n' "$@" >"$CC_LOG"
            printf '%s\\n' compile >>"$PHASE_LOG"
            if [[ ${STUB_CC_EXIT:-0} != 0 ]]; then exit "$STUB_CC_EXIT"; fi
            output=
            while (( $# )); do
              if [[ $1 == -o ]]; then shift; output=$1; fi
              shift
            done
            [[ -n $output ]] || exit 64
            cat >"$output" <<'RECTANGLE'
            #!/usr/bin/env bash
            set -e
            printf '%s\\n' rectangle >>"$PHASE_LOG"
            if [[ ${LD_LIBRARY_PATH+x} ]]; then
              echo "LD_LIBRARY_PATH still set at rectangle runtime" >&2
              exit 1
            fi
            printf 'rectangle status %s\\n' "${STUB_RECTANGLE_EXIT:-0}"
            exit "${STUB_RECTANGLE_EXIT:-0}"
            RECTANGLE
            chmod +x "$output"
        """))
        self.script("bin/uv", f"""
            if [[ $1 == sync ]]; then
              echo uv-sync >>"$PHASE_LOG"
              exit "${{STUB_SYNC_EXIT:-0}}"
            fi
            [[ $1 == run && $2 == --no-sync && $3 == python ]] || exit 64
            shift 3
            case "$1" in
              -c) phase=uv-oracle ;;
              tools/generate.py) phase=uv-generate ;;
              -m) phase=uv-pytest ;;
              -) phase=uv-grade ;;
              *) exit 64 ;;
            esac
            printf '%s\\n' "$phase" >>"$PHASE_LOG"
            exec {shlex.quote(sys.executable)} "$@"
        """)
        self.env = os.environ | {"PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1",
                                 "PYTEST_LOG": str(self.root / "pytest.log"), "CC_LOG": str(self.root / "cc.log"),
                                 "PHASE_LOG": str(self.root / "phases.log")}

    def script(self, name: str, body: str) -> None:
        path = self.root / name
        path.write_text("#!/usr/bin/env bash\nset -e\n" + body)
        path.chmod(0o755)

    def run_delegate(self, **changes: str) -> subprocess.CompletedProcess[str]:
        for name in ("pytest.log", "cc.log", "phases.log"):
            (self.root / name).unlink(missing_ok=True)
        return subprocess.run(["/bin/bash", str(self.proj / "tools/test-merge-host.sh"), "build", "logs"],
                              cwd=self.root, env=self.env | changes, capture_output=True, text=True, timeout=30)

    def phases(self) -> list[str]:
        return (self.root / "phases.log").read_text().splitlines()

    def assert_rectangle_passed(self) -> None:
        self.assertEqual(self.phases()[:2], ["compile", "rectangle"])
        self.assertEqual((self.root / "logs/proj-host-evidence/native-rectangle.log").read_text(),
                         "rectangle status 0\n")

    def test_host_tests_run_against_the_built_library_without_the_oracle_tests(self) -> None:
        result = self.run_delegate(LD_LIBRARY_PATH="/old/library")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_rectangle_passed()
        library, *arguments = (self.root / "pytest.log").read_text().splitlines()
        self.assertEqual(library, str(self.root / "build/proj-host/cargo/release/libcugeo_proj.so"))
        self.assertIn("python_tests", arguments)
        self.assertIn("--ignore=python_tests/test_oracle.py", arguments)
        compiler = (self.root / "cc.log").read_text().splitlines()
        self.assertIn(str(self.proj / "tests/native_rectangle.c"), compiler)
        self.assertIn(library, compiler)
        self.assertEqual(compiler[compiler.index("-o") + 1], str(self.root / "build/proj-host/native-rectangle"))

    def test_failing_rectangle_stops_before_python_setup(self) -> None:
        result = self.run_delegate(STUB_RECTANGLE_EXIT="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(self.phases(), ["compile", "rectangle"])
        evidence = self.root / "logs/proj-host-evidence/native-rectangle.log"
        self.assertEqual(evidence.read_text(), "rectangle status 1\n")
        self.assertIn(str(evidence), result.stderr)
        self.assertFalse((self.root / "pytest.log").exists())

    def test_compiler_failure_stops_before_native_or_python_tests(self) -> None:
        result = self.run_delegate(STUB_CC_EXIT="7")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.phases(), ["compile"])
        self.assertTrue((self.root / "cc.log").is_file())
        self.assertFalse((self.root / "logs/proj-host-evidence/native-rectangle.log").exists())
        self.assertFalse((self.root / "pytest.log").exists())

    def test_the_report_stays_out_of_the_gate_s_top_level_junit_records(self) -> None:
        # results_history.py ingests every top-level <suite>.junit.xml of a gate log directory as a suite record.
        result = self.run_delegate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "logs/proj-host-evidence/pytest.junit.xml").is_file())
        self.assertEqual(sorted((self.root / "logs").glob("*.junit.xml")), [])

    def test_a_report_of_an_earlier_run_does_not_stand_in(self) -> None:
        stale = self.root / "logs/proj-host-evidence/pytest.junit.xml"
        stale.parent.mkdir(parents=True)
        stale.write_text(PASSING_REPORT)
        result = self.run_delegate(STUB_REPORT="missing")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_rectangle_passed()
        self.assertIn("uv-grade", self.phases())
        self.assertTrue((self.root / "pytest.log").is_file())
        self.assertFalse(stale.exists())

    def test_stale_generated_files_fail(self) -> None:
        result = self.run_delegate(STUB_GENERATE_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("generated files check failed", result.stderr)
        self.assert_rectangle_passed()
        self.assertIn("uv-generate", self.phases())

    def test_failing_python_tests_fail(self) -> None:
        result = self.run_delegate(STUB_PYTEST_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("python tests exited 1", result.stderr)
        self.assert_rectangle_passed()
        self.assertIn("uv-pytest", self.phases())

    def test_a_report_with_no_passed_test_or_a_failure_fails(self) -> None:
        for report in ('<testsuites><testsuite tests="0" failures="0" errors="0" skipped="0"/></testsuites>',
                       '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="2"/></testsuites>',
                       '<testsuites><testsuite tests="2" failures="1" errors="0" skipped="0"/></testsuites>',
                       '<testsuites><testsuite tests="2" failures="0" errors="1" skipped="0"/></testsuites>',
                       "<testsuites/>", "", "missing"):
            with self.subTest(report=report):
                result = self.run_delegate(STUB_REPORT=report)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_rectangle_passed()
                self.assertIn("uv-grade", self.phases())
                self.assertTrue((self.root / "pytest.log").is_file())

    def test_missing_library_fails(self) -> None:
        result = self.run_delegate(STUB_LIBRARY="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("library missing", result.stderr)
        self.assertFalse((self.root / "cc.log").exists())
        self.assertFalse((self.root / "pytest.log").exists())

    def test_environment_sync_failure_fails(self) -> None:
        result = self.run_delegate(STUB_SYNC_EXIT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assert_rectangle_passed()
        self.assertEqual(self.phases(), ["compile", "rectangle", "uv-sync"])
        self.assertFalse((self.root / "pytest.log").exists())

    def test_unreadable_or_stale_oracle_test_list_fails(self) -> None:
        verify = self.proj / "tools/cugeo_proj_dev/qa/verify.py"
        for source in ("", 'PROJ_ORACLE_TESTS = ("python_tests/test_renamed.py",)\n', None):
            with self.subTest(source=source):
                if source is None:
                    verify.unlink()
                else:
                    verify.write_text(source)
                result = self.run_delegate()
                self.assertNotEqual(result.returncode, 0)
                self.assert_rectangle_passed()
                self.assertEqual(self.phases(), ["compile", "rectangle", "uv-sync", "uv-oracle"])
                if source is None:
                    self.assertIn("ModuleNotFoundError", result.stderr)
                elif not source:
                    self.assertIn("ImportError", result.stderr)
                else:
                    self.assertIn("proj host oracle test missing: python_tests/test_renamed.py", result.stderr)
                self.assertFalse((self.root / "pytest.log").exists())


class RasterHostMembershipTests(unittest.TestCase):
    def test_guard_negative_control_is_registered(self) -> None:
        problems: list[str] = []
        controls = coverage.read_controls(ROOT, tables.tracked(ROOT), set(tables.suites()), problems)
        self.assertEqual(problems, [])
        self.assertIn("tools/raster_host_suite.sh", coverage.GUARDS)
        self.assertIn(("python-qualification", "test_raster_host_suite.RasterHostSuiteTests."
                           "test_format_failure_is_not_masked_by_native_pass"), controls)
