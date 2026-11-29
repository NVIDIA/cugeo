# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import hashlib
import json
import os
import pathlib
import runpy
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock


REPOSITORY = pathlib.Path(__file__).parents[1]
RUNNER = REPOSITORY / "tools/test-gpu.sh"
GEOLOCATION_REFERENCE_TESTS = (
    "geolocation::planning_cuda::tests::reference_forward_fields_and_failed_extents",
    "geolocation::planning_cuda::tests::reference_inverse_fields_and_reconstruction",
)


def _executable(path, source):
    path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _stage_upload_stub(repository):
    (repository / "tools/gpu-evidence.sh").write_bytes((REPOSITORY / "tools/gpu-evidence.sh").read_bytes())
    _executable(repository / "tools/test-reflectance-upload.py", f"""\
        #!{sys.executable}
        import json, os, sys
        with open(os.environ['GPU_RUNNER_TEST_LOG'], 'a') as output:
            output.write(json.dumps({{'tool': 'upload', 'args': sys.argv[1:]}}) + '\\n')
        """)


def _runner_environment():
    """Return a copy of the caller's environment without its CUGEO_RASTER_RUN_* gates.

    The runner adds features and test steps for each gate set to 1, so a gate
    inherited from the caller would change the invocations a test asserts;
    a test sets the gates it exercises itself.
    """
    return {name: value for name, value in os.environ.items()
            if not name.startswith("CUGEO_RASTER_RUN_")
            and name not in ("CUGEO_RASTER_GPU_RECORDS", "CUGEO_GPU_RECORD_IDENTITIES")}


def _runner_commands():
    commands = []
    continued = []
    for line in RUNNER.read_text(encoding="utf-8").splitlines():
        part = line.strip()
        if part.endswith("\\"):
            continued.append(part[:-1].rstrip())
        else:
            commands.append(" ".join((*continued, part)))
            continued = []
    return commands


def _test_classes(module):
    tree = ast.parse((REPOSITORY / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
    return {
        node.name for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(isinstance(item, ast.FunctionDef) and item.name.startswith("test_")
                for item in node.body)
    }


class GpuRunnerPolicyTests(unittest.TestCase):
    def test_point_sampling_missing_reference_is_an_explicit_skip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            runner = root / "raster/tools/test-point-sampling.sh"
            runner.parent.mkdir(parents=True)
            runner.write_text((REPOSITORY / "tools/test-point-sampling.sh").read_text())
            python = root / "reference-python"
            _executable(python, f"""\
                #!{sys.executable}
                import os, sys
                os.execv(sys.executable, [sys.executable, '-S', *sys.argv[1:]])
                """)
            env = _runner_environment()
            env.pop("CUGEO_GPU_HELD", None)
            env.pop("PYTHONPATH", None)
            env["PYTHON"] = str(python)
            result = subprocess.run(["bash", str(runner)], env=env, cwd=root,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 77, result.stdout + result.stderr)
            self.assertTrue(any(line.startswith("SKIP ") for line in result.stdout.splitlines()),
                            result.stdout + result.stderr)

    def _source_map_run(self, root, artifact_mode="valid", empty_runtime=False, geolocation=False, sanitizer_tool=None, sanitizer_summary=None):
        tools = root / "bin"
        tools.mkdir()
        target = root / "target with spaces"
        deps = target / "debug/deps"
        deps.mkdir(parents=True)
        log = root / "runtime.log"
        plain, other = [deps / f"cugeo_raster-{name}" for name in ("plain", "orthorect")]
        for binary in (plain, other):
            _executable(binary, f"""\
                #!{sys.executable}
                import os, pathlib, sys
                with open(os.environ['GPU_RUNNER_TEST_LOG'], 'a') as output:
                    output.write(pathlib.Path(__file__).name+'\\n')
                if pathlib.Path(os.environ['GPU_RUNNER_OBSERVER_FILE']).is_file():
                    expected = pathlib.Path(os.environ['GPU_RUNNER_OBSERVER_FILE']).read_text()
                    loaded = {{line.split(maxsplit=5)[-1] for line in pathlib.Path('/proc/self/maps').read_text().splitlines()
                              if 'geolocation-ordering.so' in line}}
                    if loaded != {{expected}}:
                        raise RuntimeError(f'wrong loaded observer: {{loaded}}, expected {{expected}}')
                count = 0 if os.environ['GPU_RUNNER_EMPTY_RUNTIME'] == '1' else sum('::' in a for a in sys.argv[1:])
                print(f'test result: ok. {{count}} passed; 0 failed;')
                """)
        os.utime(plain, (1, 1))
        os.utime(other, (2, 2))
        artifact = dict(reason="compiler-artifact", target={"name": "cugeo_raster"},
                        profile={"test": True}, features=["cuda"], executable=str(plain))
        records = [artifact, dict(reason="build-finished", success=True)]
        if artifact_mode == "missing":
            records = records[1:]
        elif artifact_mode == "ambiguous":
            records.insert(0, artifact)
        elif artifact_mode == "wrong-features":
            artifact["features"].append("orthorect")
        elif artifact_mode == "missing-binary":
            plain.unlink()
        elif artifact_mode == "failed-build":
            records[-1]["success"] = False
        output = "invalid JSON\n" if artifact_mode == "malformed" else "".join(json.dumps(r)+"\n" for r in records)
        cargo = tools / "cargo"
        _executable(cargo, f"""\
            #!{sys.executable}
            import sys
            if '--message-format=json' in sys.argv:
                print({output!r}, end='')
            """)
        environment = _runner_environment()
        environment.update(CARGO=str(cargo), PYTHON=sys.executable,
                           CUGEO_RASTER_GPU_TARGET_DIR=str(target), GPU_RUNNER_TEST_LOG=str(log),
                           GPU_RUNNER_EMPTY_RUNTIME=str(int(empty_runtime)),
                           GPU_RUNNER_OBSERVER_FILE=str(root / "observer.path"))
        compiler = tools / "nvcc"
        _executable(compiler, f"""\
            #!{sys.executable}
            import os, pathlib, subprocess, sys
            output = pathlib.Path(sys.argv[sys.argv.index('-o')+1])
            if '-shared' in sys.argv:
                subprocess.run(['cc', '-shared', '-fPIC', '-x', 'c', '-', '-o', str(output)],
                               input='void runner_policy_placeholder(void) {{}}', text=True, check=True)
                pathlib.Path(os.environ['GPU_RUNNER_OBSERVER_FILE']).write_text(str(output))
                raise SystemExit(0)
            output.write_text('#!{sys.executable}\\nprint("geolocation branch budget: 3 checkpoints, arithmetic retry and WorkLimit")\\nprint("geolocation coordinate origin: exact source and singleton certificates")\\nprint("geolocation geometry endpoints: three independent dyadic roots")\\nprint("geolocation seed edges: negative fractions retain truncation and closeness")\\nprint("geolocation lattice traversal: 1 independent host/device ranges")\\nprint("geolocation complete candidates: two independently known roots remain ambiguous")\\nprint("geolocation underflow execution: excluded degenerate cells, shared-edge identity and subnormal registration")\\n')
            output.chmod(0o755)
            """)
        environment["CUDACXX"] = str(compiler)
        environment["CXX"] = str(compiler)
        if geolocation:
            proj = root / "libcugeo_proj.so"
            proj.touch()
            environment["CUGEO_PROJ_LIBRARY"] = str(proj)
        arguments = ["--geolocation-only" if geolocation else "--source-pixel-map-only", "--skip-sanitizer"]
        if sanitizer_tool:
            sanitizer = tools / "compute-sanitizer"
            _executable(sanitizer, f"""\
                #!{sys.executable}
                import os, pathlib, sys
                args = sys.argv[1:]
                index = args.index('--log-file')
                summary = {sanitizer_summary!r}
                if summary is None:
                    summary = ('========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
                               if args[args.index('--tool')+1] == 'racecheck'
                               else '========= ERROR SUMMARY: 0 errors')
                if summary != '__missing_log__':
                    pathlib.Path(args[index+1]).write_text(summary+'\\n')
                command = args[index+2:]
                os.execv(command[0], command)
                """)
            environment.update(COMPUTE_SANITIZER=str(sanitizer),
                               CUGEO_RASTER_COMPUTE_SANITIZER_OUTPUT=str(root / "sanitizer-logs"))
            arguments = [f"--geolocation-sanitizer={sanitizer_tool}"]
        result = subprocess.run(["bash", str(RUNNER), *arguments],
                                cwd=REPOSITORY, env=environment, capture_output=True, text=True)
        if geolocation and result.returncode == 0:
            self.assertTrue((root / "observer.path").is_file())
        return result, log.read_text().splitlines() if log.exists() else []

    def test_source_pixel_map_uses_cargo_artifact_instead_of_newest_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, executed = self._source_map_run(pathlib.Path(temporary))
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertEqual(executed, ["cugeo_raster-plain"])

    def test_source_pixel_map_artifacts_and_empty_runtime_fail_closed(self):
        for mode in ("missing", "malformed", "ambiguous", "wrong-features", "missing-binary", "failed-build"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                result, executed = self._source_map_run(pathlib.Path(temporary), mode)
                self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertEqual(executed, [])
        with tempfile.TemporaryDirectory() as temporary:
            result, executed = self._source_map_run(pathlib.Path(temporary), empty_runtime=True)
        self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertEqual(executed, ["cugeo_raster-plain"])

    def test_geolocation_plain_cuda_inventory_and_empty_runtime_fail_closed(self):
        for mode in ("valid", "missing", "wrong-features"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                result, executed = self._source_map_run(pathlib.Path(temporary), mode, geolocation=True)
            self.assertEqual(result.returncode == 0, mode == "valid", result.stdout+result.stderr)
            self.assertEqual(executed, ["cugeo_raster-plain"] * 3 if mode == "valid" else [])
        with tempfile.TemporaryDirectory() as temporary:
            result, executed = self._source_map_run(pathlib.Path(temporary), empty_runtime=True, geolocation=True)
        self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertEqual(executed, ["cugeo_raster-plain"])

    def test_geolocation_sanitizer_selection_and_empty_runtime_fail_closed(self):
        for tool in ("memcheck", "initcheck", "racecheck", "synccheck", "unknown"):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as temporary:
                result, executed = self._source_map_run(pathlib.Path(temporary), geolocation=True,
                                                        sanitizer_tool=tool)
            self.assertEqual(result.returncode == 0, tool != "unknown", result.stdout+result.stderr)
            self.assertEqual(executed, ["cugeo_raster-plain"] if tool != "unknown" else [])
        with tempfile.TemporaryDirectory() as temporary:
            result, executed = self._source_map_run(pathlib.Path(temporary), geolocation=True,
                                                    sanitizer_tool="memcheck", empty_runtime=True)
        self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertEqual(executed, ["cugeo_raster-plain"])

    def test_geolocation_sanitizer_summaries_fail_closed(self):
        error = "========= ERROR SUMMARY: 0 errors"
        race = "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
        for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
            valid = race if tool == "racecheck" else error
            other = error if tool == "racecheck" else race
            invalid = ["", "__missing_log__", other, valid + "\n" + valid,
                       valid.replace("0 errors", "2 errors"),
                       race.replace("0 warnings", "1 warnings")]
            for extra in (other, other.replace("0 errors", "2 errors"),
                          "========= UNKNOWN SUMMARY: 0 errors", "========= UNKNOWN SUMMARY"):
                invalid.extend((valid + "\n" + extra, extra + "\n" + valid))
            for summary in invalid + [valid]:
                with self.subTest(tool=tool, summary=summary), tempfile.TemporaryDirectory() as temporary:
                    result, executed = self._source_map_run(
                        pathlib.Path(temporary), geolocation=True,
                        sanitizer_tool=tool, sanitizer_summary=summary)
                    self.assertEqual(result.returncode == 0, summary == valid,
                                     result.stdout + result.stderr)
                    self.assertEqual(executed, ["cugeo_raster-plain"])

    def _identity_run(self, root, identity_result, later_status=0, reason=True, gdal_oracle=False, merge=False):
        repository = root / "checkout"
        (repository / "tools").mkdir(parents=True)
        runner = repository / "tools/test-gpu.sh"
        runner.write_bytes(RUNNER.read_bytes())
        _stage_upload_stub(repository)
        tools = root / "bin"
        tools.mkdir()
        log = root / "commands.jsonl"
        smoke_source = (
            f"#!{sys.executable}\nimport json, os\n"
            "with open(os.environ['GPU_RUNNER_TEST_LOG'], 'a') as output:\n"
            "    output.write(json.dumps({'tool': 'smoke', 'args': []}) + '\\n')\n"
        )
        for tool in ("cargo", "nvcc", "c++", "python3", "runtime", "gdal-config"):
            _executable(
                tools / tool,
                f"""\
                #!{sys.executable}
                import json, os, pathlib, stat, subprocess, sys
                tool = pathlib.Path(__file__).resolve().name
                arguments = sys.argv[1:]
                with open(os.environ['GPU_RUNNER_TEST_LOG'], 'a') as output:
                    output.write(json.dumps({{'tool': tool, 'args': arguments}}) + '\\n')
                if tool in ('nvcc', 'c++'):
                    if '--version' in arguments:
                        print('policy-test compiler')
                        sys.exit(0)
                    program = pathlib.Path(arguments[arguments.index('-o') + 1])
                    if '-shared' in arguments:
                        if os.environ.get('CUGEO_RASTER_MERGE_LOG_DIR'):
                            program.touch()
                        else:
                            subprocess.run(['cc', '-shared', '-fPIC', '-x', 'c', '-', '-o', str(program)],
                                           input='void runner_policy_placeholder(void) {{}}', text=True, check=True)
                        sys.exit(0)
                    program.write_text({smoke_source!r} + ('print("geolocation branch budget: 3 checkpoints, arithmetic retry and WorkLimit")\\nprint("geolocation coordinate origin: exact source and singleton certificates")\\nprint("geolocation geometry endpoints: three independent dyadic roots")\\nprint("geolocation seed edges: negative fractions retain truncation and closeness")\\nprint("geolocation lattice traversal: 1 independent host/device ranges")\\nprint("geolocation complete candidates: two independently known roots remain ambiguous")\\nprint("geolocation underflow execution: excluded degenerate cells, shared-edge identity and subnormal registration")\\n' if program.name == 'geolocation-budget' else ''))
                    program.chmod(program.stat().st_mode | stat.S_IXUSR)
                if tool == 'python3' and arguments:
                    if arguments[0] == '-':
                        os.execv(sys.executable, [sys.executable, *arguments])
                    if '--append' in arguments:
                        os.execv(sys.executable, [sys.executable, {str(REPOSITORY / 'tools/run-merge-gpu.py')!r}, *arguments[1:]])
                if tool == 'cargo' and '--message-format=json' in arguments:
                    target = pathlib.Path(os.environ['CUGEO_RASTER_GPU_TARGET_DIR']) / 'debug/deps'
                    for binary in target.iterdir():
                        print(json.dumps({{'reason': 'compiler-artifact',
                            'target': {{'name': binary.name.removesuffix('-sentinel')}},
                            'profile': {{'test': True}}, 'features': ['cuda', 'nvtiff', 'orthorect', 'extension-sentinel2'],
                            'executable': str(binary)}}))
                    print(json.dumps({{'reason': 'build-finished', 'success': True}}))
                if tool == 'cargo' and 'cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup' in arguments:
                    sys.exit(int(os.environ['GPU_RUNNER_LATER_STATUS']))
                if tool == 'runtime':
                    names = [argument for argument in arguments if '::' in argument]
                    if any(name.startswith('cuda::context_identity::runtime_tests::') for name in names):
                        result = os.environ['GPU_RUNNER_IDENTITY_RESULT']
                        if result == 'empty':
                            names = []
                        elif result != '0':
                            if result == '77' and os.environ['GPU_RUNNER_SKIP_REASON'] == '1':
                                print('SKIP missing identity capability', file=sys.stderr)
                            sys.exit(int(result))
                    print(f'test result: ok. {{len(names)}} passed; 0 failed;')
                """,
            )
        nvtiff = root / "nvtiff"
        (nvtiff / "include").mkdir(parents=True)
        (nvtiff / "lib").mkdir()
        (nvtiff / "include/nvtiff.h").touch()
        (nvtiff / "lib/libnvtiff.so.0").touch()
        proj = root / "libcugeo_proj.so"
        proj.touch()
        target = root / "target"
        (target / "debug/deps").mkdir(parents=True)
        (target / "debug/deps/cugeo_raster-sentinel").symlink_to(tools / "runtime")
        environment = _runner_environment()
        for name in ("CUGEO_PROJ_ROOT", "RMM_ROOT", "LD_LIBRARY_PATH"):
            environment.pop(name, None)
        environment.update(
            PATH=f"{tools}:{environment['PATH']}", CARGO=str(tools / "cargo"),
            PYTHON=str(tools / "python3"),
            CUDACXX=str(tools / "nvcc"), CUGEO_PROJ_LIBRARY=str(proj),
            CXX=str(tools / "c++"),
            NVTIFF_ROOT=str(nvtiff), CUGEO_RASTER_GPU_TARGET_DIR=str(target),
            GPU_RUNNER_TEST_LOG=str(log), GPU_RUNNER_IDENTITY_RESULT=str(identity_result),
            GPU_RUNNER_LATER_STATUS=str(later_status), GPU_RUNNER_SKIP_REASON=str(int(reason)),
        )
        arguments = ["--skip-nvimagecodec", "--skip-sanitizer"]
        if merge:
            evidence = root / "merge"
            evidence.mkdir()
            environment["CUGEO_RASTER_MERGE_LOG_DIR"] = str(evidence)
            arguments = ["--merge"]
        elif not gdal_oracle:
            arguments.append("--skip-gdal-oracle")
        result = subprocess.run(
            ["bash", str(runner), *arguments], cwd=repository, env=environment,
            capture_output=True, text=True, check=False,
        )
        events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, events

    def test_merge_plan_requires_native_rust_python_stream_nvtiff_c1_and_gdal_categories(self):
        # Merge-tier policy harness; tool stubs build the real owner's sealed plan without CUDA.
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            result, _ = self._identity_run(root, 0, merge=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            plan = root / "merge/commands.jsonl"
            self.assertEqual((plan.parent / "commands.sha256").read_text().strip(),
                             hashlib.sha256(plan.read_bytes()).hexdigest())
            commands = [json.loads(line) for line in plan.read_text().splitlines()]
            arguments = {argument for command in commands for argument in command}
            self.assertTrue({"tools/test-reflectance-upload.py", "python_tests.test_device_read_gpu",
                "python_tests.test_nvtiff_c1_gpu", "python_tests.test_layout_cuda_runtime",
                "python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_current_default_explicit_stream_and_reader_closure",
                "python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_ordering_observer_rejects_a_removed_native_dependency",
                "python_tests.test_reproject_cuda_runtime", "python_tests.test_ordinary_warp_gpu",
                "python_tests.validity_cuda_faults"}.issubset(arguments))
            self.assertTrue(any(command[-1] == str(root / "target/debug/deps/cugeo_raster-sentinel")
                                for command in commands))
            self.assertTrue(any(command[index:index + 2] == ["--test", "layout_cuda_runtime"]
                                for command in commands for index in range(len(command) - 1)))
            self.assertIn("--include-ignored", arguments)
            for prefix in ("cugeo-raster-layout-gpu-smoke.", "cugeo-raster-gpu-smoke."):
                self.assertTrue(any(pathlib.Path(argument).name.startswith(prefix) for argument in arguments), prefix)

    def test_merge_plan_preserves_family_deadlines_and_ordered_geolocation_processes(self):
        shared = [
            "geolocation::cuda_native::tests::translated_fields_preserve_source_certificates",
            "geolocation::planning_cuda::tests::producer::metadata_waits_on_independent_producer",
            "geolocation::planning_cuda::tests::bounded_workspace_metadata_and_completion",
            "geolocation::cuda_native::tests::exact_completion_corpus_cuda",
            "geolocation::cuda_native::tests::singleton_materialization_through_shared_cuda_sampler",
            "geolocation::file_cuda::file_tests::cancellation_between_completed_registered_waves",
            "geolocation::file_cuda::file_tests::partial_bitmap_rectangles_preserve_other_bits",
            "geolocation::cuda_native::tests::image::whole_images_types_strides_nodata_and_gdal",
            "geolocation::cuda_native::tests::image::nonidentity_crs_coordinates_and_complete_samples",
            "geolocation::cuda_native::tests::lifecycle::context_reuse_failure_retirement_and_minimum_workspace",
            "geolocation::cuda_native::tests::producer::independent_producer_event_with_equal_default_tags",
            "geolocation::planning_cuda::tests::producer::optional_seed_resource_failure_reconstructs_and_retires",
        ]
        expected = [shared, *([name] for name in GEOLOCATION_REFERENCE_TESTS)]
        delegate = runpy.run_path(str(REPOSITORY / "tools/run-merge-gpu.py"))
        self.enterContext(mock.patch.dict(os.environ))
        for override in (None, "1"):
            with self.subTest(deadline=override), tempfile.TemporaryDirectory() as temporary:
                os.environ.pop("CUGEO_RASTER_GPU_RUNTIME_TIMEOUT", None)
                if override is not None:
                    os.environ["CUGEO_RASTER_GPU_RUNTIME_TIMEOUT"] = override
                root = pathlib.Path(temporary)
                result, _ = self._identity_run(root, 0, merge=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = [json.loads(line) for line in (root / "merge/commands.jsonl").read_text().splitlines()]
                family = [command for command in commands
                          if any(name in command for names in expected for name in names)]
                self.assertEqual(len(family), len(expected))
                deadline = override or "1800"
                for command, names in zip(family, expected):
                    argv, environment = delegate["command_environment"](command, {})
                    self.assertEqual(environment.get("CUGEO_RASTER_GPU_RUNTIME_TIMEOUT"), deadline)
                    self.assertEqual(argv[1:], ["--include-ignored", "--exact", "--test-threads=1", *names])
                    self.assertEqual(environment.get("CUGEO_RASTER_GEOLOCATION_CASE_RANGE"),
                                     "0:24" if names[0] in GEOLOCATION_REFERENCE_TESTS else None)
                generic = [entry for entry in commands if "--exact" in entry
                           and "--include-ignored" in entry and entry not in family]
                self.assertTrue(generic)
                for entry in generic:
                    _, generic_env = delegate["command_environment"](entry, {})
                    self.assertEqual(generic_env.get("CUGEO_RASTER_GPU_RUNTIME_TIMEOUT"), override or "120")
                    self.assertNotIn("CUGEO_RASTER_GEOLOCATION_CASE_RANGE", generic_env)
                binary = pathlib.Path(argv[0])
                _executable(binary, f"""\
                    #!{sys.executable}
                    import os, pathlib, sys, threading
                    names = [arg for arg in sys.argv[1:] if arg.startswith('geolocation::')]
                    if '--list' in sys.argv:
                        print(''.join(name + ': test\\n' for name in names), end='')
                    else:
                        mode = os.environ['GPU_RUNNER_LIBTEST_MODE']
                        if mode == 'timeout':
                            threading.Event().wait()
                        rows = ['ok ' + name for name in names]
                        if mode == 'failure':
                            rows[0] = 'failed ' + names[0]
                        if mode == 'partial':
                            rows.pop()
                        if mode != 'missing':
                            pathlib.Path(sys.argv[sys.argv.index('--logfile') + 1]).write_text('\\n'.join(rows) + '\\n')
                        sys.exit(1 if mode == 'exit' else 0)
                    """)
                # Completion controls use a Python process without native fixtures.
                modes = ("pass",) if override is None else ("pass", "failure", "exit", "partial", "missing", "timeout")
                for index, command in enumerate(family):
                    runtime_command = [arg for arg in command if not arg.startswith("LD_PRELOAD=")]
                    for mode in modes:
                        with self.subTest(command=index, outcome=mode):
                            logs = root / f"{index}-{mode}"
                            logs.mkdir()
                            env = _runner_environment() | {"GPU_RUNNER_LIBTEST_MODE": mode}
                            env.pop("LD_PRELOAD", None)
                            run = delegate["Run"](logs, env, root=root / "checkout", suite="raster-gpu")
                            with mock.patch.object(run, "command", wraps=run.command) as invoked:
                                delegate["execute_command"](run, "family", runtime_command)
                            self.assertEqual(invoked.call_args.kwargs["timeout"], int(deadline))
                            self.assertEqual(bool(run.report.findall("./testcase/failure")), mode != "pass")

    def test_merge_plan_scopes_geolocation_observer_and_preserves_caller_preloads(self):
        delegate = runpy.run_path(str(REPOSITORY / "tools/run-merge-gpu.py"))
        required = ("geolocation::planning_cuda::tests::producer::metadata_waits_on_independent_producer",
                    *GEOLOCATION_REFERENCE_TESTS)
        for caller in ("", "caller-first.so:caller-second.so"):
            with self.subTest(caller=caller), tempfile.TemporaryDirectory() as temporary:
                root = pathlib.Path(temporary) / "plan with spaces"
                with mock.patch.dict(os.environ, {"LD_PRELOAD": caller}):
                    result, _ = self._identity_run(root, 0, merge=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = [json.loads(line) for line in (root / "merge/commands.jsonl").read_text().splitlines()]
                family = [next(entry for entry in commands if name in entry) for name in required]
                self.assertEqual(len({json.dumps(entry) for entry in family}), len(required))
                chain = ["geolocation-ordering.so", *caller.split(":")] if caller else ["geolocation-ordering.so"]
                observer = root / "target/geolocation-ordering/geolocation-ordering.so"
                environments = []
                for command in family:
                    _, environment = delegate["command_environment"](command, {"LD_PRELOAD": caller})
                    self.assertEqual(environment.get("LD_PRELOAD"), ":".join(chain))
                    directories = [pathlib.Path(value) for value in environment["LD_LIBRARY_PATH"].split(os.pathsep)
                                   if value]
                    resolved = next(directory / chain[0] for directory in directories
                                    if (directory / chain[0]).is_file())
                    self.assertEqual(resolved.resolve(), observer.resolve(strict=True))
                    environments.append(environment)
                for entry in commands:
                    if entry in family:
                        continue
                    _, selected = delegate["command_environment"](entry, {"LD_PRELOAD": caller})
                    if any(arg.startswith("LD_PRELOAD=") for arg in entry):
                        self.assertEqual(selected["LD_PRELOAD"], str(root / "target/nvtiff-ordering-trace.so"))
                    else:
                        self.assertEqual(selected["LD_PRELOAD"], caller)
                observed = {}
                def process(arguments, **kwargs):
                    role = "inventory" if "--list" in arguments else "execution"
                    observed[role] = kwargs["env"].copy()
                    names = [arg for arg in arguments if arg.startswith("geolocation::")]
                    if role == "inventory":
                        return subprocess.CompletedProcess(arguments, 0,
                            stdout="".join(name + ": test\n" for name in names), stderr="")
                    pathlib.Path(arguments[arguments.index("--logfile") + 1]).write_text(
                        "".join("ok " + name + "\n" for name in names))
                    return subprocess.CompletedProcess(arguments, 0)
                for index, (command, environment) in enumerate(zip(family, environments)):
                    observed.clear()
                    logs = root / f"delegate-{index}"
                    logs.mkdir()
                    env = _runner_environment() | {"LD_PRELOAD": caller}
                    run = delegate["Run"](logs, env, root=root / "checkout", suite="raster-gpu")
                    with mock.patch.object(subprocess, "run", side_effect=process):
                        delegate["execute_command"](run, "family", command)
                    self.assertFalse(run.report.findall("./testcase/failure"))
                    for role in ("inventory", "execution"):
                        self.assertEqual(observed[role]["LD_PRELOAD"], ":".join(chain))
                        self.assertEqual(observed[role]["LD_LIBRARY_PATH"], environment["LD_LIBRARY_PATH"])

    def test_optional_identity_skip_continues_independent_checks(self):
        # Merge tier via test-native.sh; executable stubs exercise runner policy without CUDA.
        for identity_status in (0, 77):
            for gdal_oracle in (False, True):
                with self.subTest(identity=identity_status, gdal=gdal_oracle):
                    with tempfile.TemporaryDirectory() as temporary:
                        result, events = self._identity_run(
                            pathlib.Path(temporary), identity_status, gdal_oracle=gdal_oracle,
                        )
                    self.assertEqual(result.returncode, identity_status, result.stdout + result.stderr)
                    self.assertTrue(any(
                        "cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup" in event["args"]
                        for event in events
                    ))
                    self.assertTrue(any(
                        "python_tests.test_reproject_cuda_runtime" in event["args"] for event in events
                    ))
                    self.assertTrue(any(event["tool"] == "smoke" for event in events))
                    self.assertFalse(any(
                        "python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_allocating_tiff_batch_with_current_and_explicit_default_streams"
                        in event["args"] for event in events
                    ))
                    self.assertTrue(any(
                        "tools/test-reflectance-upload.py" in event["args"]
                        and "--compile-only" not in event["args"] for event in events
                    ))
                    if identity_status == 77:
                        self.assertIn("SKIP missing identity capability", result.stdout + result.stderr)

    def test_optional_identity_skip_preserves_later_failure(self):
        for identity_status in (0, 77):
            with self.subTest(identity=identity_status):
                with tempfile.TemporaryDirectory() as temporary:
                    result, events = self._identity_run(pathlib.Path(temporary), identity_status, 37)
                self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
                self.assertTrue(any(
                    "cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup" in event["args"]
                    for event in events
                ))

    def test_optional_identity_rejects_failure_empty_selection_and_silent_skip(self):
        for identity_result, reason in ((101, True), ("empty", True), (77, False)):
            with self.subTest(identity=identity_result, reason=reason):
                with tempfile.TemporaryDirectory() as temporary:
                    result, events = self._identity_run(
                        pathlib.Path(temporary), identity_result, reason=reason,
                    )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotEqual(result.returncode, 77, result.stdout + result.stderr)
                self.assertFalse(any(
                    "cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup" in event["args"]
                    for event in events
                ))

    def test_jpeg2000_sdk_discovery_and_optional_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            environment = {k: v for k, v in os.environ.items() if k != "NVJPEG2K_ROOT"}
            command = ["bash", "-c", 'set -e; source "$1"; configure_nvjpeg2k_root "$2"; '
                       'printf "%s\\n" "$NVJPEG2K_ROOT"', "probe",
                       str(REPOSITORY / "tools/jpeg2000-environment.sh"), str(root)]
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 77)
            self.assertTrue(result.stdout.startswith("SKIP "))
            sdk = root / ".venv/lib/python3.12/site-packages/nvidia/nvjpeg2k"
            for file in (sdk / "include/nvjpeg2k.h", sdk / "lib/libnvjpeg2k.so.0"):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual((result.returncode, result.stdout.strip()), (0, str(sdk)))
            environment["NVJPEG2K_ROOT"] = str(root / "missing SDK")
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)

    def test_sanitized_python_selections_run_every_test_class_once(self):
        # Merge tier via tools/test-native.sh; reads the runner, runs no CUDA.
        selected = []
        for command in _runner_commands():
            if command.startswith("run_sanitized ") and " -m unittest " in command:
                names = command.split(" -m unittest ", 1)[1].split()
                selected += [name for name in names if not name.startswith("-")]
        modules = {name for name in selected if (REPOSITORY / (name.replace(".", "/") + ".py")).is_file()}
        classes = [name for name in selected if name not in modules]
        for name in classes:
            module, _, test_class = name.rpartition(".")
            self.assertIn(test_class, _test_classes(module), name)
            self.assertNotIn(module, modules, name)
        self.assertEqual(len(classes), len(set(classes)))
        for module in {name.rpartition(".")[0] for name in classes}:
            self.assertEqual(
                {name.rpartition(".")[2] for name in classes if name.startswith(module + ".")},
                _test_classes(module),
                module,
            )

    def _pinned_pool_run(self, root, probe_status):
        tools = root / "tools"
        tools.mkdir()
        log = root / "commands.jsonl"
        _executable(
            tools / "cargo",
            f"""\
            #!{sys.executable}
            """,
        )
        _executable(
            tools / "nvcc",
            f"""\
            #!{sys.executable}
            import pathlib, stat, sys
            if '--version' in sys.argv:
                print('policy-test compiler')
                sys.exit(0)
            probe = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])
            probe.write_text('#!{sys.executable}\\nimport os, sys\\n'
                             'sys.exit(int(os.environ["GPU_RUNNER_PROBE_STATUS"]))\\n')
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            """,
        )
        _executable(
            tools / "runtime",
            f"""\
            #!{sys.executable}
            import sys
            names = [argument for argument in sys.argv[1:] if not argument.startswith('--')]
            print(f'test result: ok. {{len(names)}} passed; 0 failed')
            """,
        )
        _executable(
            tools / "compute-sanitizer",
            f"""\
            #!{sys.executable}
            import json, os, pathlib, subprocess, sys
            arguments = sys.argv[1:]
            log = arguments.index('--log-file')
            with open(os.environ['GPU_RUNNER_TEST_LOG'], 'a') as output:
                output.write(json.dumps({{
                    'step': pathlib.Path(arguments[log + 1]).stem,
                    'api_errors': arguments[arguments.index('--report-api-errors') + 1],
                }}) + '\\n')
            pathlib.Path(arguments[log + 1]).write_text('========= ERROR SUMMARY: 0 errors\\n')
            sys.exit(subprocess.run(arguments[log + 2:]).returncode)
            """,
        )
        target = root / "target"
        (target / "debug/deps").mkdir(parents=True)
        for name in ("cugeo_raster", "layout_cuda_runtime"):
            (target / f"debug/deps/{name}-sentinel").symlink_to(tools / "runtime")
        environment = _runner_environment()
        environment.update(
            CARGO=str(tools / "cargo"), CUDACXX=str(tools / "nvcc"),
            COMPUTE_SANITIZER=str(tools / "compute-sanitizer"),
            CUGEO_RASTER_GPU_TARGET_DIR=str(target),
            CUGEO_RASTER_COMPUTE_SANITIZER_OUTPUT=str(root / "sanitizer"),
            GPU_RUNNER_TEST_LOG=str(log), GPU_RUNNER_PROBE_STATUS=str(probe_status),
        )
        result = subprocess.run(
            ["bash", str(RUNNER), "--allocation-only"], env=environment, cwd=REPOSITORY,
            capture_output=True, text=True, check=False,
        )
        steps = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, {step["step"]: step["api_errors"] for step in steps}

    def test_pinned_host_pool_level_follows_the_probe_and_fails_closed(self):
        # Merge tier via tools/test-native.sh; fake tools test the runner, not CUDA execution.
        for probe_status, pinned_level in ((0, "extended"), (3, "explicit")):
            with self.subTest(probe_status=probe_status):
                with tempfile.TemporaryDirectory() as temporary:
                    result, steps = self._pinned_pool_run(pathlib.Path(temporary), probe_status)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(steps, {
                    "memory-resource": pinned_level,
                    "allocation-translation": "extended",
                    "owned-bip-allocation": "extended",
                })
        for probe_status in (1, 2, 124):
            with self.subTest(probe_status=probe_status):
                with tempfile.TemporaryDirectory() as temporary:
                    result, steps = self._pinned_pool_run(pathlib.Path(temporary), probe_status)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("pinned-host pool access probe", result.stderr)
                self.assertEqual(steps, {})

    def test_required_reprojection_uses_the_guarded_entry_in_both_gpu_paths(self):
        commands = _runner_commands()
        registrations = [command for command in commands
                         if "CUGEO_RASTER_RUN_CUDA_REPROJECT=1" in command]
        self.assertTrue(any(command.startswith("run_runtime env ")
                            for command in registrations))
        self.assertTrue(any(command.startswith("run_sanitized extended python-reproject env ")
                            for command in registrations))
        for command in registrations:
            self.assertEqual(command.count("python3 "), 1)
            self.assertTrue(
                command.endswith("python3 -m python_tests.test_reproject_cuda_runtime"),
                command,
            )

    def _nvcomp_probe(self, root, focused, library_dirs, header, root_mode, compile_only):
        repository = root / "checkout with spaces"
        (repository / "tools").mkdir(parents=True)
        runner = repository / "tools/test-gpu.sh"
        runner.write_bytes(RUNNER.read_bytes())
        _stage_upload_stub(repository)
        default_root = repository / ".venv/lib/python3.12/site-packages/nvidia/libnvcomp"
        sdk = default_root if root_mode != "explicit" else root / "nvcomp with spaces"
        (sdk / "include").mkdir(parents=True)
        if header:
            (sdk / "include/nvcomp.h").touch()
        for directory in library_dirs:
            (sdk / directory).mkdir()
            (sdk / directory / "libnvcomp.so.6").touch()
        nvtiff = root / "nvtiff"
        (nvtiff / "include").mkdir(parents=True)
        (nvtiff / "lib").mkdir()
        (nvtiff / "include/nvtiff.h").touch()
        (nvtiff / "lib/libnvtiff.so.0").touch()
        proj = root / "libcugeo_proj.so"
        proj.touch()
        log = root / "commands.jsonl"
        tools = root / "tools"
        tools.mkdir()
        for tool in ("cargo", "nvcc", "runtime"):
            _executable(
                tools / tool,
                f"""\
                #!{sys.executable}
                import json, os, pathlib, sys
                tool = pathlib.Path(__file__).resolve().name
                with open(os.environ['GPU_RUNNER_TEST_LOG'], 'a') as output:
                    output.write(json.dumps({{'tool': tool, 'args': sys.argv[1:],
                        'root': os.environ.get('NVCOMP_ROOT'),
                        'library_path': os.environ.get('LD_LIBRARY_PATH')}}) + '\\n')
                if tool == 'nvcc':
                    if '--version' in sys.argv:
                        print('policy-test compiler')
                        sys.exit(0)
                    pathlib.Path(sys.argv[sys.argv.index('-o') + 1]).touch()
                if tool == 'runtime':
                    sys.exit(93)
                """,
            )
        target = root / "target"
        (target / "debug/deps").mkdir(parents=True)
        for name in ("cugeo_raster", "layout_cuda_runtime"):
            (target / f"debug/deps/{name}-sentinel").symlink_to(tools / "runtime")
        environment = _runner_environment()
        for name in ("NVCOMP_ROOT", "CUGEO_PROJ_ROOT", "RMM_ROOT", "LD_LIBRARY_PATH"):
            environment.pop(name, None)
        environment.update(
            CARGO=str(tools / "cargo"), CUDACXX=str(tools / "nvcc"),
            PYTHON=sys.executable,
            CUGEO_PROJ_LIBRARY=str(proj), NVTIFF_ROOT=str(nvtiff),
            CUGEO_RASTER_RUN_NVCOMP_GPU="1", CUGEO_RASTER_GPU_TARGET_DIR=str(target),
            GPU_RUNNER_TEST_LOG=str(log),
        )
        if root_mode != "default":
            environment["NVCOMP_ROOT"] = str(sdk if root_mode == "explicit" else root / "invalid explicit root")
        arguments = ["--allocation-only"] if focused else ["--skip-nvimagecodec"]
        if compile_only:
            arguments.append("--compile-only")
        result = subprocess.run(
            ["bash", str(runner), *arguments], env=environment, cwd=repository,
            capture_output=True, text=True, check=False,
        )
        events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, events, sdk

    def test_upload_qualification_participates_in_compile_and_runtime_routes(self):
        for compile_only in (True, False):
            with self.subTest(compile_only=compile_only), tempfile.TemporaryDirectory() as temporary:
                result, events, _ = self._nvcomp_probe(
                    pathlib.Path(temporary), False, ("lib",), True, "explicit", compile_only,
                )
                upload = [event for event in events if event["tool"] == "upload"]
                self.assertTrue(upload, result.stdout + result.stderr)
                self.assertEqual("--compile-only" in upload[0]["args"], compile_only)
                self.assertEqual(result.returncode, 0 if compile_only else 93, result.stderr)

    def test_nvcomp_discovery_accepts_the_same_installations_in_both_modes(self):
        # Merge tier via tools/test-native.sh; fake tools test runner setup, not CUDA execution.
        cases = (
            (("lib",), True, "explicit"),
            (("lib64",), True, "explicit"),
            (("lib", "lib64"), True, "explicit"),
            (("lib",), True, "default"),
            (("lib",), False, "explicit"),
            ((), True, "explicit"),
            (("lib",), True, "invalid"),
        )
        for focused in (False, True):
            for directories, header, root_mode in cases:
                with self.subTest(focused=focused, dirs=directories, header=header, root=root_mode):
                    with tempfile.TemporaryDirectory() as temporary:
                        result, events, sdk = self._nvcomp_probe(
                            pathlib.Path(temporary), focused, directories, header, root_mode, True,
                        )
                        valid = bool(directories) and header and root_mode != "invalid"
                        self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
                        if not valid:
                            self.assertEqual(events, [])
                            continue
                        cargo = [event for event in events if event["tool"] == "cargo"]
                        self.assertTrue(cargo)
                        for event in cargo:
                            self.assertEqual(event["root"], str(sdk))
                            features = event["args"][event["args"].index("--features") + 1].split(",")
                            self.assertIn("nvcomp", features)
                        self.assertFalse(any(event["tool"] == "runtime" for event in events))
                        if not focused:
                            selected = "lib64" if "lib64" in directories else "lib"
                            nvcc = [event for event in events if event["tool"] == "nvcc"]
                            self.assertTrue(nvcc)
                            self.assertIn(str(sdk / selected), nvcc[0]["args"])

    def test_focused_nvcomp_runtime_uses_the_discovered_library_directory(self):
        for directories in (("lib",), ("lib64",), ("lib", "lib64")):
            for root_mode in ("explicit", "default"):
                with self.subTest(directories=directories, root=root_mode):
                    with tempfile.TemporaryDirectory() as temporary:
                        result, events, sdk = self._nvcomp_probe(
                            pathlib.Path(temporary), True, directories, True, root_mode, False,
                        )
                        self.assertEqual(result.returncode, 1, result.stderr)
                        runtime = [event for event in events if event["tool"] == "runtime"]
                        self.assertEqual(len(runtime), 1)
                        selected = "lib64" if "lib64" in directories else "lib"
                        self.assertEqual(runtime[0]["root"], str(sdk))
                        self.assertIn(str(sdk / selected), runtime[0]["library_path"].split(":"))
                        self.assertIn("--exact", runtime[0]["args"])

    def test_runner_keeps_static_targets_and_public_nvtiff_library_exact(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertNotIn("--all-features", source)
        self.assertIn("--lib --tests --examples --no-run", source)
        self.assertIn(
            'CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so"', source
        )
        self.assertIn("python_tests.test_device_read_gpu", source)

    def test_compile_only_skip_codec_needs_no_gdal_codec_or_rmm(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            binary_dir = root / "bin"
            binary_dir.mkdir()
            log = root / "cargo.log"
            gdal_marker = root / "gdal-called"
            nvtiff = root / "nvtiff"
            (nvtiff / "include").mkdir(parents=True)
            (nvtiff / "lib").mkdir()
            (nvtiff / "include/nvtiff.h").touch()
            (nvtiff / "lib/libnvtiff.so.0").touch()
            cugeo_proj_library = root / "libcugeo_proj.so"
            cugeo_proj_library.touch()
            rmm = root / "rmm"
            (rmm / "librmm").mkdir(parents=True)
            (rmm / "rapids_logger").mkdir()

            _executable(
                binary_dir / "cargo",
                """
                #!/usr/bin/env bash
                printf '%s\n' "$*" >>"$GPU_RUNNER_TEST_LOG"
                """,
            )
            _executable(
                binary_dir / "nvcc",
                """
                #!/usr/bin/env bash
                if [[ ${1:-} == --version ]]; then
                  echo 'policy-test compiler'
                  exit 0
                fi
                while [[ $# -gt 0 ]]; do
                  if [[ $1 == -o ]]; then
                    shift
                    : >"$1"
                    chmod +x "$1"
                    exit 0
                  fi
                  shift
                done
                exit 2
                """,
            )
            _executable(
                binary_dir / "gdal-config",
                """
                #!/usr/bin/env bash
                : >"$GPU_RUNNER_GDAL_MARKER"
                exit 99
                """,
            )

            environment = _runner_environment()
            environment.update(
                {
                    "PATH": f"{binary_dir}:{environment['PATH']}",
                    "CARGO": str(binary_dir / "cargo"),
                    "CUDACXX": str(binary_dir / "nvcc"),
                    "CUGEO_PROJ_LIBRARY": str(cugeo_proj_library),
                    "NVTIFF_ROOT": str(nvtiff),
                    "NVIMGCODEC_ROOT": str(root / "must-not-be-inspected"),
                    "RMM_ROOT": str(rmm),
                    "CUGEO_RASTER_GPU_TARGET_DIR": str(root / "target"),
                    "GPU_RUNNER_TEST_LOG": str(log),
                    "GPU_RUNNER_GDAL_MARKER": str(gdal_marker),
                }
            )
            environment.pop("CUGEO_PROJ_ROOT", None)
            result = subprocess.run(
                ["bash", str(RUNNER), "--compile-only", "--skip-nvimagecodec"],
                cwd=REPOSITORY,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(gdal_marker.exists())
            invocation = log.read_text(encoding="utf-8")
            self.assertIn(
                "build --locked --no-default-features --features "
                "cuda,nvtiff,orthorect,extension-sentinel2 --lib",
                invocation,
            )
            self.assertIn(
                "--features cuda,nvtiff,orthorect,extension-sentinel2 --lib --tests --examples --no-run",
                invocation,
            )
            self.assertNotIn("--all-features", invocation)
            self.assertNotIn("nvimagecodec", invocation)
            self.assertNotIn("rmm", invocation)
            self.assertIn("GDAL oracle not compiled", result.stdout)
            self.assertIn("RMM remains disabled", result.stderr)

    def test_with_rmm_requires_explicit_root(self):
        environment = _runner_environment()
        environment.pop("RMM_ROOT", None)
        environment.pop("CUGEO_PROJ_ROOT", None)
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            cugeo_proj_library = root / "libcugeo_proj.so"
            cugeo_proj_library.touch()
            environment["CUGEO_PROJ_LIBRARY"] = str(cugeo_proj_library)
            nvtiff = root / "nvtiff"
            (nvtiff / "include").mkdir(parents=True)
            (nvtiff / "lib").mkdir()
            (nvtiff / "include/nvtiff.h").touch()
            (nvtiff / "lib/libnvtiff.so.0").touch()
            environment["NVTIFF_ROOT"] = str(nvtiff)
            result = subprocess.run(
                [
                    "bash",
                    str(RUNNER),
                    "--compile-only",
                    "--skip-nvimagecodec",
                    "--with-rmm",
                ],
                cwd=REPOSITORY,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--with-rmm requires an explicit RMM_ROOT", result.stderr)


class RpcRunnerPolicyTests(unittest.TestCase):
    def run_rpc(self, root, mode, outcome, summary="0 errors"):
        runner = root / "raster/tools/test-rpc-reproject.sh"
        runner.parent.mkdir(parents=True)
        runner.write_bytes((REPOSITORY / "tools/test-rpc-reproject.sh").read_bytes())
        binary = root / "bin"
        binary.mkdir()
        python = binary / "python"
        _executable(python, f'''\
            #!{sys.executable}
            import os,pathlib,sys,unittest
            arguments=sys.argv[1:]
            outcome=os.environ['RPC_POLICY_OUTCOME']
            if arguments[0]=='-':
                program=sys.stdin.read()
                if 'summaries=re.findall' in program:
                    sys.argv=[sys.argv[0],*arguments[1:]]
                    exec(program,{{'__name__':'__main__'}})
                    sys.exit(0)
                if (outcome=='missing_cupy' and 'import cupy' in program
                    or outcome=='missing_gpu' and 'getDeviceCount' in program):
                    print('SKIP controlled missing RPC CUDA prerequisite')
                    sys.exit(77)
                sys.exit(0)
            if arguments[0].endswith('gpu_run.py'):
                if '--held' in arguments:sys.exit(0)
                if outcome=='timeout':sys.exit(124)
                os.environ['CUGEO_GPU_HELD']='policy-admission'
                command=arguments[arguments.index('--')+1:]
                os.execvp(command[0],command)
            if arguments[0]=='-c':
                class Case(unittest.TestCase):
                    def test_first(self):
                        if outcome in ('all_skip','partial_skip'):self.skipTest('controlled population skip')
                        if outcome=='failure':self.fail('controlled population failure')
                        if outcome=='error':raise RuntimeError('controlled population error')
                    def test_second(self):
                        if outcome=='all_skip':self.skipTest('controlled population skip')
                def load(names):
                    return unittest.TestSuite() if outcome=='empty' else unittest.defaultTestLoader.loadTestsFromTestCase(Case)
                unittest.defaultTestLoader.loadTestsFromNames=load
                sys.argv=[sys.argv[0],*arguments[2:]]
                exec(arguments[1],{{'__name__':'__main__'}})
        ''')
        _executable(binary / "nvidia-smi", "#!/bin/sh\nexit 0\n")
        _executable(binary / "c++", f'''\
            #!{sys.executable}
            import pathlib,sys
            pathlib.Path(sys.argv[sys.argv.index('-o')+1]).touch()
        ''')
        sanitizer = binary / "sanitizer"
        _executable(sanitizer, f'''\
            #!{sys.executable}
            import os,pathlib,subprocess,sys
            pathlib.Path(os.environ['RPC_POLICY_SANITIZER_STARTED']).touch()
            arguments=sys.argv[1:]
            log=pathlib.Path(arguments[arguments.index('--log-file')+1])
            command=arguments[arguments.index('--log-file')+2:]
            result=subprocess.run(command)
            summary=os.environ['RPC_POLICY_SUMMARY']
            log.write_text('' if summary=='missing' else '========= ERROR SUMMARY: '+summary+'\\n')
            sys.exit(result.returncode)
        ''')
        environment = _runner_environment()
        environment.pop("CUGEO_GPU_HELD", None)
        started = root / "sanitizer-started"
        environment.update(PYTHON=str(python), PATH=str(binary)+os.pathsep+environment["PATH"],
            CXX=str(binary / "c++"), CUDA_HOME=str(root), NVTIFF_ROOT=str(root),
            CARGO_TARGET_DIR=str(root / "target"), CUGEO_RASTER_GPU_RUN=str(root / "gpu_run.py"),
            CUGEO_RASTER_RPC_EVIDENCE_DIR=str(root / "evidence"), COMPUTE_SANITIZER=str(sanitizer),
            RPC_POLICY_OUTCOME=outcome, RPC_POLICY_SUMMARY=summary, RPC_POLICY_SANITIZER_STARTED=str(started))
        result = subprocess.run(["bash",str(runner),*([mode] if mode else [])],env=environment,
                                capture_output=True,text=True,timeout=15)
        return result,started.exists()

    def test_required_rpc_populations_and_prerequisites_fail_closed(self):
        for mode in ("", "--memcheck", "--initcheck"):
            for outcome in ("missing_cupy", "missing_gpu", "empty", "all_skip", "partial_skip", "failure", "error", "timeout", "pass"):
                with self.subTest(mode=mode,outcome=outcome), tempfile.TemporaryDirectory() as temporary:
                    result,started = self.run_rpc(pathlib.Path(temporary),mode,outcome)
                    expected = 77 if outcome.startswith("missing_") else 124 if outcome=="timeout" else 0 if outcome=="pass" else 1
                    self.assertEqual(result.returncode,expected,result.stdout+result.stderr)
                    if outcome.startswith("missing_"):
                        self.assertIn("SKIP ",result.stdout)
                        self.assertFalse(started,"prerequisite skip reached sanitizer")

    def test_rpc_sanitizer_requires_one_successful_summary(self):
        for mode in ("--memcheck", "--initcheck"):
            for summary in ("missing","1 error","0 errors\n========= ERROR SUMMARY: 0 errors"):
                with self.subTest(mode=mode,summary=summary), tempfile.TemporaryDirectory() as temporary:
                    result,started = self.run_rpc(pathlib.Path(temporary),mode,"pass",summary)
                    self.assertTrue(started)
                    self.assertNotEqual(result.returncode,0,result.stdout+result.stderr)


if __name__ == "__main__":
    unittest.main()
