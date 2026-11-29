# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge gate orchestration at CLI and device-availability probe boundaries."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from tools.cugeo_proj_dev.qa import merge_gpu

CLI = '''\
import json, os
from pathlib import Path
import sys
name = Path(sys.argv[0]).name
scenario = os.environ['SCENARIO']
if name == 'nvidia-smi':
    print('GPU, 8.9, test-driver')
elif name == 'nvcc':
    print('Cuda compilation tools, release 13.4, V13.4.92')
elif name == 'git':
    print('cugeo-proj/source.txt' if 'ls-files' in sys.argv else 'a' * 40, end=chr(0) if 'ls-files' in sys.argv else chr(10))
elif name == 'rustc':
    print('fixture compiler boundary')
elif name == 'bash':
    out = Path(os.environ['CUGEO_PROJ_GPU_LOG_DIR'])
    out.mkdir(parents=True)
    (out/'expected.txt').write_text('native_case\\n' if scenario != 'empty-native' else '')
    (out/'results.tsv').write_text('native_case\\t0\\n' if scenario not in ('empty-native', 'incomplete-native') else '')
    (out/'native_case.log').write_text('PASS: CLI boundary case\\n')
    (out.parent/'native-before-python.json').write_text(json.dumps({
        path.name: path.read_bytes().hex() for path in out.iterdir()}))
    sys.exit(1 if scenario == 'native-failure' else 0)
elif name == 'uv':
    assert 'CUGEO_PROJ_GPU_LOG_DIR' not in os.environ
    assert (Path(os.environ['CUDA_PATH'])/'include/cuda_runtime.h').is_file()
    assert os.environ['LD_LIBRARY_PATH'].split(os.pathsep)[0] == str(Path(os.environ['CUDA_PATH'])/'lib')
    if 'tools.cugeo_proj_dev.qa.memcheck' in sys.argv:
        sys.exit(23 if scenario == 'memcheck-failure' else 0)
    if 'sync' in sys.argv:
        sys.exit(0)
    if '-c' in sys.argv:
        Path(sys.argv[-1]).write_text(json.dumps({
            'oracle': '9.8' if scenario == 'version-mismatch' else '9.9',
            'runtime': '9.9', 'cuda': scenario != 'host-only',
        }))
    else:
        oracle = 'python_tests/test_srid_routes.py' in sys.argv
        if oracle and scenario == 'missing-oracle':
            sys.exit(0)
        junit = Path(next(arg.split('=',1)[1] for arg in sys.argv if arg.startswith('--junitxml=')))
        empty = scenario == 'empty-python'
        guard = 'python_tests/test_plan_per_point.py' in sys.argv
        selected = ['python_tests/test_plan_per_point.py::TestPlanPerPoint::test_candidates_needing_absent_grids_are_untested'] if guard else ['case']
        junit.write_text('<testsuite tests="%s" failures="0" errors="0" skipped="0">%s</testsuite>' %
                         ('0' if empty else '1', '' if empty else '<testcase name="case"/>'))
        Path(os.environ['CUGEO_GPU_PYTEST_RECORD']).write_text(json.dumps({
            'selected': [] if empty else selected,
            'outcomes': {} if scenario == 'incomplete-python' or empty else {name: 'passed' for name in selected}, 'exit': 0,
        }))
        sys.exit(1 if scenario == 'pytest-exit' and not oracle else 0)
'''


class MergeGpuMain(unittest.TestCase):
    def exercise(self, scenario, nightly=False):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            proj = work/'cugeo-proj'
            proj.mkdir()
            (proj/'source.txt').touch()
            grid_tool = proj/'tools/cugeo_proj_dev/qa/grids.py'
            grid_tool.parent.mkdir(parents=True)
            grid_tool.write_text("import os,sys; sys.exit(29 if os.environ['SCENARIO']=='grid-failure' else 0)\n")
            library = work/('build/proj-nightly/cargo/debug/libcugeo_proj.so' if nightly else 'build/proj-gpu/cargo/debug/libcugeo_proj.so')
            library.parent.mkdir(parents=True)
            subprocess.run(['cc','-shared','-fPIC','-x','c','-','-o',str(library)],
                           input='void fixture(void) {}', text=True, check=True)
            tools = work/'bin'
            tools.mkdir()
            sdk = work/'sdk'
            (sdk/'bin').mkdir(parents=True)
            (sdk/'lib').mkdir()
            (sdk/'lib/libcudart.so').touch()
            (sdk/'include').mkdir()
            (sdk/'include/cuda_runtime.h').touch()
            for path in [*(tools/name for name in ('uv', 'bash', 'git', 'rustc', 'nvidia-smi')), sdk/'bin/nvcc',
                         work/'cugeo-geometry/tools/gpu_run']:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f'#!{sys.executable}\n'+CLI)
                path.chmod(0o755)
            (tools/'nvcc').symlink_to(sdk/'bin/nvcc')
            env = {**os.environ, 'PATH': str(tools)+os.pathsep+os.defpath, 'SCENARIO': scenario,
                   'CUDACXX': str(tools/'nvcc'), 'CUGEO_PROJ_CI_PREFIX': str(work/'absent-prefix'),
                   'CUGEO_PROJ_GPU_LOG_DIR': str(work/'parent-native')}
            for key in ('CUGEO_RUNNER_CUDA_ARCH', 'CUDA_PATH', 'CUDA_HOME',
                        'LIBRARY_PATH', 'LD_LIBRARY_PATH'):
                env.pop(key, None)
            logs = work/('logs/proj-nightly-evidence' if nightly else 'logs/proj-gpu-evidence')
            unavailable = 'CUDA driver unavailable' if scenario == 'unavailable-device' else None
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(merge_gpu, 'ROOT', proj), \
                 mock.patch.object(merge_gpu, '_cuda_reason', return_value=unavailable), \
                 mock.patch.object(sys, 'argv', ['merge-gpu', str(work/'build'), str(work/'logs'), *(['--nightly'] if nightly else [])]), \
                 contextlib.redirect_stdout(io.StringIO()):
                status = merge_gpu.main()
            report = ET.parse(logs/'merge.junit.xml').getroot()
            native_snapshot = logs/'native-before-python.json'
            if scenario != 'unavailable-device':
                self.assertEqual({path.name: path.read_bytes().hex() for path in (logs/'native').iterdir()},
                                 json.loads(native_snapshot.read_text()))
            if nightly:
                cases = {case.get('name'): case for case in report}
                self.assertLessEqual({'grid-identities', 'native', 'python-cuda', 'proj-oracle', 'published-grids', 'memcheck'}, set(cases))
                self.assertTrue((logs/'memcheck.command.json').is_file())
                self.assertTrue((logs/'proj-oracle.json').is_file())
                oracle = json.loads((logs/'proj-oracle.json').read_text())
                self.assertIn('python_tests/test_plan_per_point.py::TestPlanPerPoint::test_candidates_needing_absent_grids_are_untested', oracle['selected'])
            if scenario == 'passed':
                self.assertEqual(status, 0)
                self.assertEqual(report.findall('./testcase/failure'), [])
                self.assertLessEqual({'native', 'python-cuda', 'proj-oracle', 'oracle-version'},
                                     {case.get('name') for case in report})
                for stage in ('python-cuda', 'proj-oracle'):
                    self.assertTrue((logs/f'{stage}.json').is_file())
            else:
                self.assertEqual(status, 1, scenario)
                failures = report.findall('./testcase/failure')
                self.assertTrue(failures, scenario)
                self.assertTrue(all(failure.get('message') and failure.text for failure in failures))

    def test_required_stages_complete_and_pass(self):
        self.exercise('passed')

    def test_unavailable_failed_missing_and_incomplete_stages_fail_with_junit(self):
        for scenario in ('native-failure', 'pytest-exit', 'missing-oracle', 'version-mismatch',
                         'host-only', 'unavailable-device', 'empty-native', 'incomplete-native',
                         'empty-python', 'incomplete-python'):
            with self.subTest(scenario=scenario):
                self.exercise(scenario)

    def test_nightly_guard_grids_and_memcheck_remain_required_and_independent(self):
        for scenario in ('passed', 'grid-failure', 'memcheck-failure'):
            with self.subTest(scenario=scenario):
                self.exercise(scenario, nightly=True)


class MergeGpuPlugin(unittest.TestCase):
    plugin = "gpu_results"
    plugin_paths = (str(Path(__file__).resolve().parents[2] / "tools"),)

    def test_whole_skip_subtest_skip_and_xfail_remain_nonpassing(self):
        bodies = {
            'whole-skip': "import pytest\ndef test_case():\n    pytest.skip('no device')\n",
            'subtest-skip': "import unittest\nclass TestCase(unittest.TestCase):\n"
                            "    def test_case(self):\n        with self.subTest(row=1):\n"
                            "            self.skipTest('no grid')\n",
            'xfail': "import pytest\n@pytest.mark.xfail(reason='unavailable')\n"
                     "def test_case():\n    assert False\n",
        }
        for name, body in bodies.items():
            with self.subTest(outcome=name), tempfile.TemporaryDirectory() as temporary:
                work = Path(temporary)
                (work/'test_case.py').write_text(body)
                record, junit = work/'completion.json', work/'pytest.junit.xml'
                env = {**os.environ, 'PYTHONPATH': os.pathsep.join([*self.plugin_paths, str(Path(__file__).resolve().parents[1])]),
                       'CUGEO_GPU_PYTEST_RECORD': str(record), 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'}
                env.pop('PYTEST_ADDOPTS', None)
                result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                    '-p', self.plugin, f'--junitxml={junit}', str(work/'test_case.py')],
                    cwd=work, env=env, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                with self.assertRaises(ValueError):
                    merge_gpu.require_completion(record)
                with self.assertRaises(ValueError):
                    merge_gpu.python_results(junit)


class MergeGpuMutations(unittest.TestCase):
    def test_top_level_decision_mutations_are_rejected(self):
        import importlib.util

        inherited = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (inherited/'include').mkdir()
        (inherited/'include/cuda_runtime.h').touch()
        (inherited/'lib').mkdir()
        self.enterContext(mock.patch.dict(os.environ, {
            'CUDA_PATH': str(inherited), 'LIBRARY_PATH': str(inherited/'lib'),
            'LD_LIBRARY_PATH': str(inherited/'lib'),
        }))
        source = Path(merge_gpu.__file__).read_text()
        mutations = {
            'omit-cuda-environment': ('env.update(cuda_environment(env))', 'pass'),
            'always-zero': ('return 1 if run.report.findall("./testcase/failure") else 0', 'return 0'),
            'ignore-pytest-exit': ('run.outcome(name, "" if status == 0 else f"pytest exited {status}; see {name}.log")',
                                   'run.outcome(name)'),
            'drop-oracle': ('            ("proj-oracle", list(PROJ_ORACLE_TESTS) if args.nightly else oracle_selection()),\n', ''),
            'accept-version-mismatch': ('or versions["oracle"] != versions["runtime"]', 'or False'),
            'leak-native-log-dir': ('        env.pop("CUGEO_PROJ_GPU_LOG_DIR", None)\n', ''),
        }
        for name, (before, after) in mutations.items():
            with self.subTest(mutation=name), tempfile.TemporaryDirectory() as temporary:
                self.assertEqual(source.count(before), 1)
                path = Path(temporary)/'mutant.py'
                path.write_text(source.replace(before, after))
                spec = importlib.util.spec_from_file_location('tools.cugeo_proj_dev.qa.mutant', path)
                mutant = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mutant)
                stream = io.StringIO()
                suite = unittest.defaultTestLoader.loadTestsFromTestCase(MergeGpuMain)
                with mock.patch.object(sys.modules[__name__], 'merge_gpu', mutant):
                    result = unittest.TextTestRunner(stream=stream).run(suite)
                self.assertEqual(result.errors, [], stream.getvalue())
                self.assertTrue(result.failures, stream.getvalue())
                print(f'REJECTED {name}: {len(result.failures)} assertion failures')

    def test_plugin_always_passed_mutation_is_rejected(self):
        source = (Path(__file__).resolve().parents[2] / 'tools/gpu_results.py').read_text()
        before = '_pytest_outcomes[report.nodeid] = report.outcome'
        self.assertEqual(source.count(before), 1)
        source = source.replace(before, '_pytest_outcomes[report.nodeid] = "passed"')
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary)/'mutant_plugin.py').write_text(source)
            case = MergeGpuPlugin('test_whole_skip_subtest_skip_and_xfail_remain_nonpassing')
            case.plugin = 'mutant_plugin'
            case.plugin_paths = [temporary]
            stream = io.StringIO()
            result = unittest.TextTestRunner(stream=stream).run(unittest.TestSuite([case]))
            self.assertEqual(result.errors, [], stream.getvalue())
            self.assertTrue(result.failures, stream.getvalue())
            print(f'REJECTED plugin-always-passed: {len(result.failures)} assertion failures')
