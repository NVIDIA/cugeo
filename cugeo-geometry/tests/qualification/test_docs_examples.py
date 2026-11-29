# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier negative controls for the docs runner; seed qualification is nightly."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import docs_examples as runner  # noqa: E402


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cugeo-docs-runner-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.patch = mock.patch.object(runner, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.source = self.root / "program.py"
        self.source.write_text('assert 2 + 2 == 4\nprint("PASS small")\n')
        self.input = self.root / "input"
        self.input.write_bytes(b"input")
        self.case = dict(id="small", source="program.py", libraries=["proj"], gpu=False,
                         args=[], inputs=["input"])

    def test_empty_unknown_and_host_gpu_selections_fail(self):
        gpu = self.case | {"id": "device", "gpu": True}
        self.assertEqual(runner.selection([self.case, gpu], "gpu", None), [self.case, gpu])
        self.assertEqual(runner.selection([self.case, gpu], "host", None), [self.case])
        for selected in ([], ["absent"]):
            with self.assertRaises(ValueError):
                runner.selection([self.case], "gpu", selected)
        self.case["gpu"] = True
        with self.assertRaises(ValueError):
            runner.selection([self.case], "host", ["small"])

    def test_removed_input_fails(self):
        registry = self.root / "registry.json"
        registry.write_text(json.dumps(dict(pages=[], cases=[self.case])))
        runner.read_registry(registry)
        registry.write_text(json.dumps(dict(pages=[], cases=[self.case | {"id": "../escape"}])))
        with self.assertRaises(ValueError):
            runner.read_registry(registry)
        for invalid in ({"stdout_ellipsis": "yes"}, {"stdout_ellipsis": True},
                        {"stdout_ellipsis": True, "stdout": "...\n"},
                        {"libraries": []}, {"libraries": ["unknown"]},
                        {"libraries": ["proj", "proj"]}, {"libraries": "proj"}):
            registry.write_text(json.dumps(dict(pages=[], cases=[self.case | invalid])))
            with self.assertRaises(ValueError):
                runner.read_registry(registry)
        registry.write_text(json.dumps(dict(pages=[], cases=[self.case])))
        self.input.unlink()
        with self.assertRaises(ValueError):
            runner.read_registry(registry)

    def test_shared_builds_and_cuda_raster_need_one_package_selection(self):
        registry = self.root / "registry.json"
        raster = self.case | {"libraries": ["raster", "proj"], "gpu": True, "build": "raster-cuda"}
        second = raster | {"id": "second"}
        registry.write_text(json.dumps(dict(pages=[], cases=[raster, second])))
        runner.read_registry(registry)
        for invalid in ({"gpu": False}, {"libraries": ["proj"]}, {"build": "small"}, {"build": "../escape"}):
            registry.write_text(json.dumps(dict(pages=[], cases=[raster, second | invalid])))
            with self.assertRaises(ValueError, msg=invalid):
                runner.read_registry(registry)
        registry.write_text(json.dumps(dict(pages=[], cases=[raster | {"libraries": ["raster"]}])))
        with self.assertRaises(ValueError):
            runner.read_registry(registry)

    def test_cuda_raster_build_refuses_each_missing_capability(self):
        full = dict(cuda=True, nvtiff=True, nvcomp=True, orthorect_cuda=True, extensions={})
        self.assertEqual(runner.missing_cuda_capabilities(full), [])
        for lacking in ("cuda", "nvtiff", "nvcomp", "orthorect_cuda"):
            for value in (False, None):
                reported = full | {lacking: value}
                self.assertEqual(runner.missing_cuda_capabilities(reported), [lacking])
        self.assertEqual(runner.missing_cuda_capabilities({}),
                         ["cuda", "nvtiff", "nvcomp", "orthorect_cuda"])

    def prepared(self, directory=None, libraries=None):
        libraries = libraries or ["proj"]
        build = directory or self.root / "build"
        subprocess.run(["uv", "venv", "--python", sys.executable, str(build / "venv")],
                       capture_output=True, check=True)
        native = build / "venv/probe.so"
        native.write_bytes(b"artifact identity probe")
        (build / "venv/dependency.so.4").write_bytes(b"versioned dependency probe")
        site = Path(subprocess.check_output([str(build / "venv/bin/python"), "-c",
                                            "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
        for library in libraries:
            module = site / "cugeo" / library / "probe.so"
            module.parent.mkdir(parents=True)
            module.write_bytes(b"source-package artifact fixture")
            (site / f"{library}_support.py").write_text("VALUE = 42\n")
            metadata = site / f"cugeo_{library}-1.0.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: cugeo-{library}\nVersion: 1.0\n")
            (metadata / "direct_url.json").write_text(json.dumps({"url": (self.root / f"cugeo-{library}").as_uri(), "dir_info": {}}))
            (metadata / "RECORD").write_text(f"cugeo/{library}/probe.so,,\n{library}_support.py,,\n")
        installed = runner.package_builds(build / "venv/bin/python", libraries, False, "commit")
        record = dict(identity=dict(commit="commit", libraries={name: "default" for name in libraries},
                                    machine=runner.platform.machine()),
                      artifacts=runner.artifacts(build / "venv", installed),
                      package_builds=installed,
                      packages=runner.packages(build / "venv/bin/python"), setup_seconds=0)
        (build / "build.json").write_text(json.dumps(record))
        return build

    def secondary_package_controls(self):
        libraries = ["proj", "raster"]
        build = self.prepared(self.root / "secondary-build", libraries=libraries)
        record = runner.build(build, libraries, False, "commit", True)
        self.assertEqual(set(record["package_builds"]), set(libraries))
        for field, value in (("features", "cuda13"), ("commit", "other"),
                             ("artifacts", {"missing.so": "wrong"})):
            broken = json.loads(json.dumps(record))
            broken["package_builds"]["raster"][field] = value
            (build / "build.json").write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                runner.build(build, libraries, False, "commit", True)
        (build / "build.json").write_text(json.dumps(record))
        metadata = next((build / "venv").rglob("cugeo_raster-1.0.dist-info"))
        shutil.rmtree(metadata)
        with self.assertRaises(ValueError):
            runner.build(build, libraries, False, "commit", True)

    def test_real_python_detects_bad_api_expected_value_and_unknown_output(self):
        build = self.prepared()
        good = runner.execute(self.case, build, self.root, "commit", True)
        self.assertEqual(good["status"], "passed", good)
        for bad in ('from pathlib import Path\nPath.nonexistent_api()\n',
                    'assert 2 + 2 == 5\nprint("PASS small")\n',
                    'print("PASS small")\nraise SystemExit(9)\n',
                    'print("something else")\n', ''):
            with self.subTest(source=bad):
                self.source.write_text(bad)
                result = runner.execute(self.case, build, self.root, "commit", True)
                self.assertEqual(result["status"], "failed", result)

    def test_source_and_input_changes_during_execution_fail(self):
        build = self.prepared()
        for target in (self.source, self.input):
            with self.subTest(target=target.name):
                self.input.write_bytes(b"input")
                self.source.write_text(f'from pathlib import Path\nPath({str(target)!r}).write_text("changed")\n'
                                       'print("PASS small")\n')
                result = runner.execute(self.case, build, self.root, "commit", True)
                self.assertEqual(result["returncode"], 0, result)
                self.assertEqual(result["status"], "failed", result)

    def test_program_output_can_use_native_doctest_ellipsis(self):
        build = self.prepared()
        program = 'assert 2 + 2 == 4\nprint("coordinates: [1.25, 2.75]")\nprint("Checked with PROJ 9.8.1")\n'
        self.source.write_text(program)
        case = self.case | {"stdout": "coordinates: [...]\nChecked with PROJ ...\n"}
        strict = runner.execute(case, build, self.root, "commit", True)
        self.assertEqual(strict["status"], "failed", strict)
        case["stdout_ellipsis"] = True
        good = runner.execute(case, build, self.root, "commit", True)
        self.assertEqual(good["status"], "passed", good)
        for bad in (program + 'raise SystemExit(9)\n', program.replace('== 4', '== 5'),
                    program.replace('coordinates:', 'unknown:'), 'print("unknown result")\n', ''):
            with self.subTest(source=bad):
                self.source.write_text(bad)
                result = runner.execute(case, build, self.root, "commit", True)
                self.assertEqual(result["status"], "failed", result)

    def test_changed_installed_package_inventory_is_refused(self):
        build = self.prepared()
        self.assertEqual(runner.build(build, ["proj"], False, "commit", True)["identity"]["libraries"]["proj"], "default")
        site = subprocess.check_output([str(build / "venv/bin/python"), "-c",
                                        "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
        metadata = Path(site) / "receipt_probe-1.0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: receipt-probe\nVersion: 1.0\n")
        with self.assertRaises(ValueError):
            runner.build(build, ["proj"], False, "commit", True)

    def test_native_cache_rebuilds_after_checkout_path_changes(self):
        cmake = shutil.which("cmake")
        self.assertIsNotNone(cmake, "the tools test recipe installs CMake")
        build = self.root / "build"
        trees = (("cugeo-geometry-cuda-build", "cugeo-geometry/backends/cuda"),
                 ("cugeo-geometry-cudf-build", "cugeo-geometry/backends/cudf"),
                 ("cugeo-proj-package", "cugeo-proj"))
        retained = build / "native/env/package"
        retained.parent.mkdir(parents=True)
        retained.write_bytes(b"retained dependency")
        for name, source_directory in trees:
            old = self.root / "previous" / name
            current = self.root / source_directory
            tree = build / "native" / name
            for source, identity in ((old, "previous"), (current, "current")):
                source.mkdir(parents=True)
                (source / "CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 3.28)\nproject(probe NONE)\n"
                    "configure_file(identity.txt identity.txt COPYONLY)\n")
                (source / "identity.txt").write_text(identity)
            subprocess.run([cmake, "-S", str(old), "-B", str(tree), "-G", "Ninja"],
                           capture_output=True, check=True)
            refused = subprocess.run([cmake, "-S", str(current), "-B", str(tree)], capture_output=True)
            self.assertNotEqual(refused.returncode, 0, "CMake binds a build to its source path")
        runner.invalidate_native_trees(build)
        for name, source_directory in trees:
            current = self.root / source_directory
            tree = build / "native" / name
            subprocess.run([cmake, "-S", str(current), "-B", str(tree), "-G", "Ninja"],
                           capture_output=True, check=True)
            self.assertEqual((tree / "identity.txt").read_text(), "current")
        runner.invalidate_native_trees(build)
        for name, _ in trees:
            tree = build / "native" / name
            subprocess.run([cmake, "--build", str(tree)], capture_output=True, check=True)
        self.assertEqual(retained.read_bytes(), b"retained dependency")

    def test_combined_source_build_excludes_retained_runtime_dependencies(self):
        cc = shutil.which("cc")
        self.assertIsNotNone(cc, "source-package checks need a C compiler")
        build = self.root / "combined"
        retained = build / "native/env/lib"
        caller = self.root / "caller"
        projection = self.root / "projection"
        for directory in (retained, caller, projection):
            directory.mkdir(parents=True)
        dependency = self.root / "dependency.c"
        dependency.write_text("int dependency(void) { return 42; }\n")
        for directory, version in ((caller, "REFERENCE"), (retained, "FOREIGN")):
            script = directory / "symbols.map"
            script.write_text(f"{version} {{ global: dependency; local: *; }};\n")
            subprocess.run([cc, "-shared", "-fPIC", str(dependency), "-Wl,-soname,libdocs_dependency.so",
                            f"-Wl,--version-script={script}", "-o", str(directory / "libdocs_dependency.so")],
                           capture_output=True, check=True)
        (projection / "projection.c").write_text(
            "extern int dependency(void); int projection(void) { return dependency(); }\n")
        subprocess.run([cc, "-shared", "-fPIC", str(projection / "projection.c"), f"-L{caller}",
                        "-ldocs_dependency", "-o", str(projection / "libdocs_projection.so")],
                       capture_output=True, check=True)
        (projection / "main.c").write_text(
            "extern int projection(void); int main(void) { return projection() != 42; }\n")
        link = [cc, str(projection / "main.c"), f"-L{projection}", "-ldocs_projection",
                f"-Wl,-rpath,{projection}", "-o", str(projection / "program")]
        settings = {"LD_LIBRARY_PATH": str(caller), "PROJ_LIB_DIR": str(projection),
                    "TIFF_LIB_DIR": str(caller), "CMAKE_PREFIX_PATH": str(caller), "CC": cc}
        contaminated = os.environ | settings | {"LD_LIBRARY_PATH": f"{retained}:{caller}"}
        refused = subprocess.run(link, env=contaminated, capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0, "the retained dependency cannot satisfy the link contract")

        # Source packages and native builder are subprocess fixtures; no CUDA work runs.
        backend = r"""
import base64, hashlib, json, os, pathlib, subprocess, sysconfig, zipfile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    root = pathlib.Path.cwd()
    name = 'cugeo_' + root.name.removeprefix('cugeo-')
    if name == 'cugeo_proj':
        (root / 'build-environment.json').write_text(json.dumps({key: os.environ.get(key) for key in ('LD_LIBRARY_PATH', 'PROJ_LIB_DIR', 'TIFF_LIB_DIR', 'CMAKE_PREFIX_PATH', 'CC')}))
        subprocess.run(LINK, check=True)
    metadata = name + '-1.0.dist-info'
    tag = 'py3-none-' + sysconfig.get_platform().replace('-', '_').replace('.', '_')
    files = {'cugeo/' + root.name.removeprefix('cugeo-') + '/probe.so': ARTIFACT.read_bytes(),
             metadata + '/METADATA': ('Metadata-Version: 2.1\nName: ' + name + '\nVersion: 1.0\n').encode(),
             metadata + '/WHEEL': ('Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: false\nTag: ' + tag + '\n').encode()}
    files['cugeo/' + root.name.removeprefix('cugeo-') + '/source_identity.py'] = (root / 'source_identity.py').read_bytes()
    files[metadata + '/RECORD'] = ''.join(path + ',sha256=' + base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()).decode().rstrip('=') + ',' + str(len(data)) + '\n'
        for path, data in files.items()).encode()
    wheel = name + '-1.0-' + tag + '.whl'
    with zipfile.ZipFile(pathlib.Path(wheel_directory) / wheel, 'w') as archive:
        for path, data in files.items():
            archive.writestr(path, data)
    return wheel
"""
        for library in ("geometry", "proj"):
            package = self.root / f"cugeo-{library}"
            package.mkdir()
            (package / "pyproject.toml").write_text(
                f'[project]\nname="cugeo-{library}"\nversion="1.0"\nrequires-python=">=3.12"\n'
                '[project.optional-dependencies]\ngeopandas=[]\n'
                '[build-system]\nrequires=[]\nbuild-backend="backend"\nbackend-path=["."]\n'
                '[dependency-groups]\ndocs=[]\ncudf=[]\n')
            (package / "source_identity.py").write_text("value = 'original'\n")
            (package / "backend.py").write_text(
                f"from pathlib import Path\nLINK = {link!r}\n"
                f"ARTIFACT = Path({str(projection / 'libdocs_projection.so')!r})\n" + backend)
        subprocess.run(["uv", "lock", "--project", str(self.root / "cugeo-geometry"), "--offline"],
                       capture_output=True, check=True)
        native_tools = self.root / "cugeo-geometry/tools"
        native_tools.mkdir()
        wrapper = native_tools / "gpu_run"
        wrapper.write_text(f"#!{sys.executable}\nimport os, sys\nos.execvp(sys.argv[2], sys.argv[2:])\n")
        wrapper.chmod(0o755)
        (retained / "runtime.c").write_text("int runtime(void) { return 73; }\n")
        subprocess.run([cc, "-shared", "-fPIC", str(retained / "runtime.c"),
                        "-o", str(retained / "libdocs_runtime.so")], capture_output=True, check=True)
        (self.root / "geometry.c").write_text(
            "extern int runtime(void); int geometry(void) { return runtime(); }\n")
        native_link = [cc, "-shared", "-fPIC", str(self.root / "geometry.c"), f"-L{retained}",
                       "-ldocs_runtime", "-o", str(build / "native/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so")]
        (native_tools / "build_native.sh").write_text(
            f"exec {sys.executable} - \"$@\" <<'PYTHON'\nimport pathlib, shutil, subprocess, sys\n"
            "prefix = pathlib.Path(sys.argv[sys.argv.index('--prefix') + 1])\n"
            "target = prefix / 'cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so'\n"
            "target.parent.mkdir(parents=True, exist_ok=True)\n"
            f"if prefix != pathlib.Path({str(build / 'native')!r}):\n"
            f"    shutil.copytree({str(retained)!r}, prefix / 'env/lib', dirs_exist_ok=True)\n"
            f"subprocess.run({native_link[:-1]!r} + [str(target)], check=True)\nPYTHON\n")
        self.source.write_text(
            'import ctypes, os\n'
            'native = ctypes.CDLL(os.environ["CUGEO_GEOMETRY_CUDF_LIBRARY"])\n'
            'assert native.geometry() == 73\nprint("PASS small")\n')
        case = self.case | {"libraries": ["geometry", "proj"]}
        with mock.patch.dict(os.environ, settings):
            result = runner.execute(case, build, self.root, "commit", False)
            self.assertEqual(result["status"], "passed", (result, (build / "setup.log").read_text()))
            reused = runner.execute(case, build, self.root, "commit", True)
            self.assertEqual(reused["status"], "passed", reused)
        built_env = json.loads((self.root / "cugeo-proj/build-environment.json").read_text())
        for key, value in settings.items():
            self.assertEqual(built_env[key], value, f"source builds preserve caller {key}")
        self.assertEqual(set(result["build"]["package_builds"]), set(case["libraries"]))
        geometry = result["build"]["package_builds"]["geometry"]
        self.assertEqual(geometry["extras"], ["geopandas"])
        self.assertEqual(geometry["groups"], ["docs", "cudf"])
        stamp = build / "build.json"
        saved = stamp.read_text()
        for field, value in (("groups", ["docs"]), ("extras", ["cudf", "geopandas"])):
            broken = json.loads(saved)
            broken["package_builds"]["geometry"][field] = value
            stamp.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                runner.build(build, case["libraries"], False, "commit", True)
        stamp.write_text(saved)
        self.assertIsNotNone(result["execution_seconds"])
        self.assertIn("setup_seconds", result)
        self.assertEqual(result["inputs"], {"input": runner.digest(self.input)})
        (self.root / "cugeo-geometry/source_identity.py").write_text("value = 'changed'\n")
        self.source.write_text(
            "from cugeo.geometry.source_identity import value\n"
            "assert value == 'changed', value\nprint('PASS small')\n")
        with mock.patch.dict(os.environ, settings):
            refreshed = runner.execute(case, build, self.root, "next", False, True)
        self.assertEqual(refreshed["status"], "passed",
                         (refreshed, (self.root / "small.log").read_text(), (build / "setup.log").read_text()))

        legacy = self.root / "ci/cache/docs-examples/small"
        shutil.copytree(build, legacy)
        legacy_stamp = legacy / "build.json"
        old = json.loads(legacy_stamp.read_text())
        for record in old["package_builds"].values():
            record.pop("groups")
        old["package_builds"]["geometry"]["extras"] = ["cudf", "geopandas"]
        legacy_stamp.write_text(json.dumps(old))
        original = legacy_stamp.read_bytes()
        (self.root / ".gitignore").write_text("__pycache__/\n")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "cugeo-geometry", "cugeo-proj"], check=True)
        commit = ["git", "-C", str(self.root), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                  "commit", "-q", "--allow-empty", "-m", "fixture"]
        subprocess.run(commit, check=True)
        registry = self.root / "registry.json"
        registry.write_text(json.dumps(dict(pages=[], cases=[case])))
        out = self.root / "ci-output"
        argv = ["docs_examples.py", "--mode", "host", "--ci-cache", "--out", str(out), "--cases", "small"]

        def cached_run(*extra, expected=0):
            with mock.patch.object(runner, "REGISTRY", registry), mock.patch.object(sys, "argv", argv + list(extra)), \
                    mock.patch.dict(os.environ, settings | {"CUGEO_CI_ROOT": str(self.root / "ci")}):
                status = runner.main()
            report = json.loads((out / "results.json").read_text())
            self.assertEqual(status, expected, report)
            return report["cases"][0]

        current = cached_run()
        self.assertNotEqual(Path(current["build_directory"]), legacy)
        self.assertEqual(legacy_stamp.read_bytes(), original)
        with self.assertRaises(ValueError):
            runner.build(legacy, case["libraries"], False, old["identity"]["commit"], True)
        self.assertEqual(cached_run("--reuse")["build"], current["build"])
        subprocess.run(commit, check=True)
        changed_commit = cached_run()
        self.assertNotEqual(changed_commit["build"]["identity"]["commit"], current["build"]["identity"]["commit"])
        self.assertEqual(changed_commit["build_directory"], current["build_directory"])
        self.assertEqual(legacy_stamp.read_bytes(), original)
        obsolete = legacy / ("a" * 64)
        obsolete.mkdir()
        (obsolete / "retained").write_text("old managed build")
        unrelated = legacy / "notes"
        unrelated.mkdir()
        linked = legacy / ("b" * 64)
        linked.symlink_to(unrelated, target_is_directory=True)
        hashed_file = legacy / ("c" * 64)
        hashed_file.write_text("unrelated file")
        cached_run("--reuse")
        self.assertTrue(obsolete.is_dir(), "explicit reuse must not prune cached builds")
        current_stamp = Path(current["build_directory"]) / "build.json"
        intact = current_stamp.read_bytes()
        current_stamp.write_text("{}")
        cached_run(expected=1)
        cached_run("--reuse", expected=1)
        self.assertEqual(current_stamp.read_text(), "{}")
        self.assertTrue(obsolete.is_dir(), "a failed build must not prune cached builds")
        current_stamp.write_bytes(intact)
        profile = runner.package_profile
        for field in ("groups", "extras"):
            def changed_profile(library, libraries, gpu, commit):
                record = profile(library, libraries, gpu, commit)
                return record | {field: record[field] + ["profile-probe"]} if library == "geometry" else record

            with mock.patch.object(runner, "package_profile", changed_profile):
                changed = cached_run()
                self.assertNotEqual(changed["build_directory"], current["build_directory"])
                self.assertEqual(cached_run("--reuse")["build"], changed["build"])
            self.assertFalse(current_stamp.parent.exists(), "only the current managed profile stays")
            self.assertFalse(obsolete.exists())
            self.assertEqual(legacy_stamp.read_bytes(), original)
            self.assertTrue(unrelated.is_dir())
            self.assertTrue(linked.is_symlink())
            self.assertEqual(hashed_file.read_text(), "unrelated file")
            current = changed
            current_stamp = Path(changed["build_directory"]) / "build.json"

    def test_missing_changed_commit_features_and_artifacts_are_refused(self):
        build = self.prepared()
        self.assertEqual(runner.build(build, ["proj"], False, "commit", True)["identity"]["libraries"]["proj"], "default")
        for library, gpu, commit in (("proj", False, "other"), ("proj", True, "commit")):
            with self.assertRaises(ValueError):
                runner.build(build, [library], gpu, commit, True)
        (build / "venv/dependency.so.4").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            runner.build(build, ["proj"], False, "commit", True)
        with self.assertRaises(ValueError):
            runner.build(self.root / "absent", ["proj"], False, "commit", True)
        self.secondary_package_controls()

    def test_explicitly_unavailable_required_gpu_is_a_skip(self):
        self.case["gpu"] = True
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            result = runner.execute(self.case, self.root / "build", self.root, "commit", True)
        self.assertEqual(result["status"], "skipped", result)
        self.assertNotIn("build", result)

    def test_cli_required_gpu_skip_and_empty_selection_cannot_pass(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                        "commit", "-q", "--allow-empty", "-m", "fixture"], check=True)
        self.case["gpu"] = True
        registry = self.root / "registry.json"
        registry.write_text(json.dumps(dict(pages=[], cases=[self.case])))
        out = self.root / "out"
        argv = ["docs_examples.py", "--mode", "gpu", "--out", str(out), "--cases", "small"]
        with mock.patch.object(runner, "REGISTRY", registry), mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(runner.main(), 1)
        self.assertEqual(json.loads((out / "results.json").read_text())["cases"][0]["status"], "skipped")
        with mock.patch.object(runner, "REGISTRY", registry), mock.patch.object(sys, "argv", argv[:-1]):
            self.assertEqual(runner.main(), 2)
        self.assertFalse((out / "results.json").exists(), "an empty run cannot leave earlier passing evidence")
        self.case["gpu"] = False
        registry.write_text(json.dumps(dict(pages=[], cases=[self.case])))
        canonical = self.root / "canonical"
        alias = self.root / "alias"
        alias.symlink_to(canonical, target_is_directory=True)
        build = self.prepared(canonical / "cache/docs-examples/small" / runner.cache_profile(["proj"], False))
        stamp = build / "build.json"
        saved = json.loads(stamp.read_text())
        saved["identity"]["commit"] = subprocess.check_output(
            ["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True).strip()
        for record in saved["package_builds"].values():
            record["commit"] = saved["identity"]["commit"]
        stamp.write_text(json.dumps(saved))
        (build / "cc").symlink_to(shutil.which("cc"))
        probe = self.root / "probe"
        probe.mkdir()
        (probe / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.28)\nproject(probe C)\n")
        sys.path.insert(0, str(ROOT / "cugeo-geometry/tools"))
        from membership.ctest import cmake_cache

        for location in (canonical, alias):
            args = argv[:-2] + ["--mode", "host", "--ci-cache", "--reuse", "--cases", "small"]
            with mock.patch.object(runner, "REGISTRY", registry), mock.patch.object(sys, "argv", args), \
                    mock.patch.dict(os.environ, {"CUGEO_CI_ROOT": str(location)}):
                self.assertEqual(runner.main(), 0)
            result = json.loads((out / "results.json").read_text())["cases"][0]
            subprocess.run([shutil.which("cmake"), "-S", str(probe), "-B", str(probe / "build"),
                            "-G", "Ninja", f"-DCMAKE_C_COMPILER={result['build_directory']}/cc",
                            f"-DCMAKE_INSTALL_PREFIX={probe}/install"], capture_output=True, check=True)
            self.assertEqual(cmake_cache(probe / "build/CMakeCache.txt")["CMAKE_INSTALL_PREFIX"],
                             str(probe / "install"), "cache aliases must not reset CMake's configured flags")

    def test_sphinx_inventory_provenance_and_classification(self):
        code = r'''
import json, pathlib, sys
sys.path.insert(0, sys.argv[1] + "/tools")
import docs_examples, docs_inventory, docs_sphinx
root = pathlib.Path(sys.argv[2])
docs_inventory.ROOT = docs_examples.ROOT = docs_sphinx.ROOT = root
source = root / "site"
source.mkdir()
(source / "conf.py").write_text("extensions=['myst_parser', 'sphinx.ext.doctest']\nroot_doc='index'\n")
program = root / "program.py"
program.write_text('assert 1 == 1\n')
registry = {"cases":[{"id":"small","source":"program.py","inputs":[]}], "pages":["site/index.md"]}
page = source / "index.md"
page.write_text('# Page\n\n```{literalinclude} ../program.py\n:class: docs-example-small\n```\n\n```python\nbad_api()\n```\n\n```{testcode}\nx = 2\n```\n\n```{testcode}\nassert x + 2 == 4\n```\n')
rows = docs_inventory.inventory(source, root / "first", registry)
assert [r['declaration'] for r in rows] == ['program', 'uncovered', 'doctest', 'doctest'], rows
assert all(r['disposition'] == 'uncovered' for r in rows), rows
assert all(r['execution'] != 'passed' for r in rows)
wrong_kind = registry | {'cases': [registry['cases'][0] | {'kind': 'sphinx', 'group': 'default'}]}
try:
    docs_inventory.inventory(source, root / 'wrong-marker-kind', wrong_kind)
except ValueError:
    pass  # fail-open-ok: a deliberate invalid input must be rejected.
else:
    raise AssertionError('a page/group case was accepted as a displayed runnable program')
other = root / 'other'
other.mkdir()
(other / 'conf.py').write_text("extensions=['myst_parser']\n")
(other / 'index.md').write_text('# Other\n\n```{testcode}\nassert 1 == 1\n```\n')
try:
    foreign = docs_inventory.inventory(other, root / 'foreign', registry)
    assert not any(row['declaration'] == 'doctest' for row in foreign)
except ValueError:
    pass  # fail-open-ok: a deliberate invalid input must be rejected.
from sphinx.application import Sphinx
from sphinx.util.docutils import docutils_namespace, patch_docutils
import io
with patch_docutils(source), docutils_namespace():
    app = Sphinx(str(source), str(source), str(root / 'doctest-out'), str(root / 'doctest-trees'),
                 'doctest', status=io.StringIO(), warning=io.StringIO(), freshenv=True)
    app.build(force_all=True)
    assert app.builder.total_tries > 0 and app.statuscode == 0
    assert app.builder.total_failures == 0
original = page.read_text()
page.write_text('# Wrong output\n\n```{testcode}\nprint(2 + 2)\n```\n\n```{testoutput}\n5\n```\n')
with patch_docutils(source), docutils_namespace():
    bad = Sphinx(str(source), str(source), str(root / 'bad-out'), str(root / 'bad-trees'),
                 'doctest', status=io.StringIO(), warning=io.StringIO(), freshenv=True)
    bad.build(force_all=True)
    assert bad.statuscode != 0 and bad.builder.total_failures > 0
page.write_text(original)
page.write_text(page.read_text().replace(':class: docs-example-small', ':class: docs-example-small\n:lines: 1'))
program.write_text('assert 1 == 1\nassert 2 == 2\n')
try:
    docs_inventory.inventory(source, root / "second", registry)
except ValueError:
    pass  # fail-open-ok: a deliberate invalid input must be rejected.
else:
    raise AssertionError('truncated displayed program accepted')
page.write_text(original)
for name in ('docs/site', 'cugeo-proj/docs/site', 'cugeo-raster/docs/site'):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / 'index.md').write_text('# Empty page\n')
    (directory / 'conf.py').write_text("extensions=['myst_parser']\n")
with (root / 'docs/site/conf.py').open('a') as config:
    config.write("libraries={'geometry':'site','proj':'cugeo-proj/docs/site','raster':'cugeo-raster/docs/site'}\n")
registry['cases'][0].update(libraries=['proj'], gpu=False, args=[])
registration = root / 'registry.json'
registration.write_text(json.dumps(registry))
docs_inventory.REGISTRY = registration
import subprocess
subprocess.run(['git', 'init', '-q', str(root)], check=True)
subprocess.run(['git', '-C', str(root), '-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                'commit', '-q', '--allow-empty', '-m', 'fixture'], check=True)
sys.argv = ['docs_inventory.py', '--out', str(root / 'coverage')]
assert docs_inventory.main() != 0, 'unclassified registered page accepted'
page.write_text(original.replace('```python\nbad_api()', '```{code-block} python\n:class: docs-illustrative-API-shape\n\nbad_api()'))
assert docs_inventory.main() != 0, 'unregistered Sphinx execution group accepted on a registered page'
registry['cases'].append(dict(id='default', source='site/index.md', inputs=[], libraries=['proj'],
                              gpu=False, args=[], kind='sphinx', group='default'))
registration.write_text(json.dumps(registry))
assert docs_inventory.main() == 0
unpublished = root / 'cugeo-proj/README.md'
unpublished.write_text('# Unpublished\n\n```{testcode} steps\nassert True\n```\n')
root_conf = root / 'docs/site/conf.py'
saved_conf = root_conf.read_text()
root_conf.write_text("extensions=['myst_parser']\nlibraries={'geometry':'site'}\n")
canonical = docs_inventory.collect(root / 'canonical-sections', registry, None)
assert all(row['page'] == 'site/index.md' for row in canonical), canonical
root_conf.write_text(saved_conf)
receipt = root / 'results.json'
for text in ('{}', 'null'):
    receipt.write_text(text)
    sys.argv = ['docs_inventory.py', '--out', str(root / 'coverage'), '--results', str(receipt)]
    assert docs_inventory.main() != 0, 'unrecognized results accepted as inventory-only mode'
commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
def build_record(libraries, gpu):
    artifacts = {('libcugeo_proj_cuda13.so' if name == 'proj' and gpu else name + '.so'): 'digest'
                 for name in libraries}
    return dict(identity=dict(commit=commit, libraries={name:docs_examples.build_features(name,gpu) for name in libraries}),
        artifacts=artifacts, packages=[dict(name='cugeo-'+name,version='1.0') for name in libraries],
        package_builds={name:docs_examples.package_profile(name,libraries,gpu,commit) | dict(version='1.0',
            artifacts={path:value for path,value in artifacts.items() if path.startswith(name) or name=='proj' and path.startswith('libcugeo_proj')})
            for name in libraries})
passed = dict(id='small', status='passed', source='program.py', gpu=False, args=[], inputs={},
              sha256=docs_examples.digest(program), returncode=0,
              build=build_record(['proj'], False))
evidence = dict(commit=commit, selected=['small'], cases=[passed])
covered = docs_inventory.inventory(source, root / 'covered', registry, evidence)
assert covered[0]['disposition'] == 'tested-program', covered
for field, value in [('returncode', 9), ('source', 'other.py')]:
    broken = passed | {field: value}
    try:
        docs_inventory.inventory(source, root / f'contradiction-{field}', registry,
                                 evidence | {'cases': [broken]})
    except ValueError:
        pass  # fail-open-ok: a deliberate invalid receipt must be rejected.
    else:
        raise AssertionError(f'{field} guard accepted contradictory or stale passing evidence')
original_program = program.read_bytes()
program.write_bytes(original_program + b'# changed after execution\n')
try:
    docs_inventory.inventory(source, root / 'stale-source', registry, evidence)
except ValueError:
    pass  # fail-open-ok: a deliberate invalid input must be rejected.
else:
    raise AssertionError('a receipt with the actual earlier source digest was accepted')
program.write_bytes(original_program)
both_libraries = ['proj', 'raster']
both_registry = registry | {'cases':[registry['cases'][0] | {'libraries':both_libraries}]}
both = passed | {'build':build_record(both_libraries, False)}
both_evidence = evidence | {'cases':[both]}
assert docs_inventory.inventory(source, root / 'both-packages', both_registry, both_evidence)[0]['disposition'] == 'tested-program'
import copy
for mutation in ('missing', 'features', 'commit', 'artifacts'):
    broken = copy.deepcopy(both)
    secondary = broken['build']['package_builds']['raster']
    if mutation == 'missing':
        del broken['build']['package_builds']['raster']
    elif mutation == 'artifacts':
        secondary['artifacts'] = {'missing.so':'wrong'}
    else:
        secondary[mutation] = 'wrong'
    try:
        docs_inventory.inventory(source, root / ('secondary-' + mutation), both_registry,
                                 evidence | {'cases':[broken]})
    except (ValueError, KeyError):
        pass  # fail-open-ok: incomplete secondary package evidence must be rejected.
    else:
        raise AssertionError('incomplete secondary package evidence accepted: ' + mutation)
gpu = registry['cases'][0] | {'id': 'device', 'gpu': True}
registry['cases'].append(gpu)
partial = docs_inventory.inventory(source, root / 'host-only', registry, evidence)
assert partial[0]['disposition'] == 'uncovered' and partial[0]['cases']['device'] == 'not-run', partial
device = passed | {'id': 'device', 'gpu': True,
                  'build': build_record(['proj'], True)}
full = docs_inventory.inventory(source, root / 'all-cases', registry,
                               evidence | {'selected':['small','device'], 'cases':[passed,device]})
assert full[0]['disposition'] == 'tested-program', full
missing_cuda = copy.deepcopy(device)
missing_cuda['build']['artifacts'] = {'proj.so':'digest'}
missing_cuda['build']['package_builds']['proj']['artifacts'] = {'proj.so':'digest'}
try:
    docs_inventory.validate_results(registry, evidence | {'selected':['small','device'],
                                                        'cases':[passed,missing_cuda]}, commit)
except ValueError:
    pass  # fail-open-ok: a host-only artifact cannot prove a CUDA package build.
else:
    raise AssertionError('a CUDA feature claim without its artifact was accepted')
registry['cases'].pop()
saved = page.read_text()
page.write_text(saved.replace('```{literalinclude} ../program.py\n:class: docs-example-small\n```\n', ''))
try:
    docs_inventory.collect(root / 'not-displayed', registry | {'pages': []}, None)
except ValueError:
    pass  # fail-open-ok: a deliberate invalid input must be rejected.
else:
    raise AssertionError('registered program absent from displayed source was accepted')
page.write_text(saved)
for selected in (['small', 'missing'], ['small', 'small'], []):
    try:
        docs_inventory.inventory(source, root / f'incomplete-{len(selected)}', registry,
                                 evidence | {'selected': selected})
    except ValueError:
        pass  # fail-open-ok: a deliberate invalid input must be rejected.
    else:
        raise AssertionError('incomplete selected execution receipts accepted')
for index, cases in enumerate(([], [passed | {'status':'unknown'}])):
    try:
        docs_inventory.inventory(source, root / f'bad-receipt-{index}', registry, evidence | {'cases':cases})
    except ValueError:
        pass  # fail-open-ok: a deliberate invalid input must be rejected.
    else:
        raise AssertionError('empty or unrecognized execution receipt accepted')
page.write_text('# Steps\n\n```{testsetup} steps\nx = 2\n```\n\n```{testcode} steps\nprint(x + 2)\n```\n\n```{testoutput} steps\n4\n```\n\n```{testcode} steps\nassert x == 2\n```\n')
native_case = dict(id='steps', kind='sphinx', source='site/index.md', libraries=['proj'],
                   gpu=False, args=[], group='steps', inputs=[])
native_registry = dict(pages=['site/index.md'], cases=[native_case])
not_run = docs_inventory.inventory(source, root / 'steps-not-run', native_registry)
assert all(row['disposition'] == 'uncovered' for row in not_run), not_run
page.write_text(page.read_text() + '\n```{testcode} device\n:skipif: missing_device_probe()\n\nraise AssertionError(\"GPU group ran in host selection\")\n```\n')
native = docs_sphinx.run_page('site/index.md', 'steps', root / 'native-steps')
assert native['status'] == 'passed', (native, (root / 'native-steps/sphinx.log').read_text())
try:
    docs_sphinx.run_page('cugeo-proj/README.md', 'steps', root / 'unpublished')
except ValueError:
    pass  # fail-open-ok: a source outside published sections must be rejected.
else:
    raise AssertionError('unpublished guide accepted as a published execution page')
assert native['groups'][0]['counts']['tests']['attempted'] == 2, native
result = passed | dict(id='steps', source='site/index.md', sha256=docs_examples.digest(page), sphinx=native)
executed = docs_inventory.inventory(source, root / 'steps-covered', native_registry,
                                   dict(commit=commit, selected=['steps'], cases=[result]))
assert [row['disposition'] for row in executed] == ['executed','executed','expected-output','executed','uncovered'], executed
# An orphan output has no producer in Sphinx's group and must stay uncovered.
page.write_text('# Orphan\n\n```{testoutput} steps\n4\n```\n\n```{testcode} steps\nassert True\n```\n')
orphan = docs_sphinx.run_page('site/index.md', 'steps', root / 'native-orphan')
assert orphan['status'] == 'passed', orphan
result.update(sha256=docs_examples.digest(page), sphinx=orphan)
rows = docs_inventory.inventory(source, root / 'orphan-covered', native_registry,
                               dict(commit=commit, selected=['steps'], cases=[result]))
assert rows[0]['disposition'] == 'uncovered', rows
registration.write_text(json.dumps(native_registry))
receipt.write_text(json.dumps(dict(commit=commit, selected=['steps'], cases=[result])))
sys.argv = ['docs_inventory.py', '--out', str(root / 'orphan-coverage'), '--results', str(receipt)]
assert docs_inventory.main() != 0, 'uncompared orphan output accepted on a registered page'
for name, text in dict(wrong_output='```{testcode} steps\nprint(4)\n```\n\n```{testoutput} steps\n5\n```',
                       zero='```{doctest} steps\nNo executable examples\n```',
                       skipped='```{testcode} steps\n:skipif: True\n\nassert False\n```').items():
    page.write_text('# Bad\n\n' + text + '\n')
    rejected = docs_sphinx.run_page('site/index.md', 'steps', root / name)
    assert rejected['status'] == 'failed', (name, rejected)
'''
        # The docs group is synced into its own environment, whatever UV_NO_SYNC the caller sets.
        env = {name: value for name, value in os.environ.items() if name != "UV_NO_SYNC"}
        env["UV_PROJECT_ENVIRONMENT"] = str(self.root / "docs-venv")
        done = subprocess.run(["uv", "run", "--project", str(ROOT / "cugeo-geometry"), "--locked",
                               "--only-group", "docs", "--python", sys.executable,
                               "python", "-c", code, str(ROOT), str(self.root)],
                              env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

if __name__ == "__main__":
    unittest.main()
