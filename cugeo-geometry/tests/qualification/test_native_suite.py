# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""native_suite recognizes the command forms the SDK test tree may register and approves the libraries they load."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from native import native_suite as suite


TEST_NAMES = ('sdk_jobs', 'sdk_lifecycle', 'allocation_contracts', 'preparation_ownership')


def discovered(command):
    return dict(kind='ctestInfo', version={'major':1}, tests=[
        dict(name=name, command=command, properties=[])
        for name in TEST_NAMES])


# The cmake and ctest of a tree these tests configure; neither is the program of that name on PATH.
TREE_CMAKE = '/opt/tree-configure/bin/cmake'
TREE_CTEST = '/opt/tree-configure/bin/ctest'
# The cmake the PATH of these tests names, and a third that neither the tree nor PATH names.
PATH_CMAKE = '/usr/bin/cmake'
THIRD_CMAKE = '/opt/elsewhere/bin/cmake'


class NativeSuiteTests(unittest.TestCase):

    def test_environment_preload_is_an_approved_build_injector(self):
        build = Path('/build')
        injector = 'libcugeo_geometry_cuda_preparation_faults.so'
        test = dict(name='preparation_ownership', command=[str(build / 'cugeo_geometry_cuda_preparation_ownership')],
                    properties=[dict(name='ENVIRONMENT', value=['LD_PRELOAD=' + str(build / injector)])])
        discovery = dict(kind='ctestInfo', version={'major': 1}, tests=[test])
        self.assertEqual(suite.discovery_tests(discovery), [test])
        command, files, wrapper = suite.command_artifacts(test, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        self.assertEqual(command, test['command'])
        self.assertEqual(files[1], build / injector)
        self.assertEqual(wrapper, dict(method='ctest_environment', wrapper=str(files[0]),
                                       injector=str(build / injector)))
        self.assertEqual(files[0], Path(TREE_CTEST).resolve())
        changes = []
        for value in (['LD_PRELOAD=/elsewhere/' + injector], ['LD_PRELOAD=' + injector],
                      ['LD_PRELOAD=' + str(build / injector) + ':/other.so'],
                      ['LD_PRELOAD=' + str(build / 'libunapproved.so')],
                      ['LD_PRELOAD=' + str(build / injector) + ':' + str(build / 'libcugeo_geometry_cuda_fence_faults.so')],
                      ['LD_PRELOAD=' + str(build / injector) + ' ' + str(build / 'libcugeo_geometry_cuda_fence_faults.so')],
                      ['LD_PRELOAD=' + str(build / 'libcugeo_geometry_cuda.so')],
                      ['LD_PRELOAD=' + str(build / 'libcugeo_geometry_cuda.so.0')],
                      ['LD_PRELOAD=' + str(build / injector), 'LD_LIBRARY_PATH=/other']):
            changed = deepcopy(test); changed['properties'][0]['value'] = value; changes.append(changed)
        changed = deepcopy(test); changed['command'][0] = '/other/cugeo_geometry_cuda_preparation_ownership'
        changes.append(changed)
        changed = deepcopy(test); changed['properties'].append(
            dict(name='ENVIRONMENT_MODIFICATION', value=['LD_PRELOAD=set:/other.so'])); changes.append(changed)
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                suite.command_artifacts(changed, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        for value in ('/elsewhere/' + injector, injector, '/usr/lib/x86_64-linux-gnu/libm.so.6', 'libm.so.6'):
            changed = deepcopy(test); changed['properties'][0]['value'] = ['LD_PRELOAD=' + value]
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'preloads a library outside'):
                suite.command_artifacts(changed, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        changed = deepcopy(test); changed['properties'][0]['value'] = ['LD_PRELOAD=' + str(build / 'libcugeo_geometry_cuda.so')]
        with self.assertRaisesRegex(ValueError, 'unapproved library: preparation_ownership: libcugeo_geometry_cuda.so'):
            suite.command_artifacts(changed, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        named = deepcopy(test); named['command'].append(str(build / 'libunapproved.so'))
        with self.assertRaisesRegex(ValueError, 'unapproved library: preparation_ownership: libunapproved'):
            suite.command_artifacts(named, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)

    def test_discovery_rejects_empty_disabled_duplicate_and_overridden_tests(self):
        original = discovered(['/build/test'])
        self.assertEqual(len(suite.discovery_tests(original)), len(TEST_NAMES))
        changes = []
        empty = deepcopy(original); empty['tests'] = []; changes.append(empty)
        repeated = deepcopy(original); repeated['tests'].append(repeated['tests'][0]); changes.append(repeated)
        disabled = deepcopy(original); disabled['tests'][0]['properties'] = [{'name':'DISABLED','value':True}]; changes.append(disabled)
        no_command = deepcopy(original); no_command['tests'][0]['command'] = []; changes.append(no_command)
        override = deepcopy(original); override['tests'][0]['properties'] = [{'name':'ENVIRONMENT','value':['LD_LIBRARY_PATH=/other']}]; changes.append(override)
        for property_name,value in [('WILL_FAIL',True),('PASS_REGULAR_EXPRESSION',['PASS'])]:
            changed = deepcopy(original); changed['tests'][0]['properties'] = [{'name':property_name,'value':value}]; changes.append(changed)
        for value in changes:
            with self.subTest(value=value['tests'][:1]), self.assertRaises(ValueError):
                suite.discovery_tests(value)

    def test_fault_wrapper_is_explicit_and_build_bound(self):
        build = Path('/build')
        command = [TREE_CMAKE, '-E', 'env',
                   'LD_PRELOAD=/build/libcugeo_geometry_cuda_runtime_faults.so',
                   '/build/cugeo_geometry_cuda_sdk_cuda_status_faults']
        test = dict(name='sdk_cuda_status_faults', command=command)
        client, files, wrapper = suite.command_artifacts(test, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        self.assertEqual(client, ['/build/cugeo_geometry_cuda_sdk_cuda_status_faults'])
        self.assertEqual(files, [Path(command[0]).resolve(), build / 'libcugeo_geometry_cuda_runtime_faults.so'])
        self.assertEqual(wrapper['method'], 'cmake_env')
        self.assertEqual(wrapper['injector'], '/build/libcugeo_geometry_cuda_runtime_faults.so')
        changes = [dict(test, command=command[:4])]
        for index, token in [(0, '/usr/bin/env'), (2, 'arbitrary'),
                             (3, 'LD_LIBRARY_PATH=/elsewhere'),
                             (3, command[3] + ':/elsewhere.so'),
                             (3, 'LD_PRELOAD=/build/libcugeo_geometry_cuda_unapproved.so'),
                             (3, 'LD_PRELOAD=libcugeo_geometry_cuda_runtime_faults.so'),
                             (3, 'LD_PRELOAD=/build/libcugeo_geometry_cuda.so'),
                             (3, 'LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libm.so.6'),
                             (4, '/elsewhere/client'), (4, 'client')]:
            changed = deepcopy(test); changed['command'][index] = token; changes.append(changed)
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                suite.command_artifacts(changed, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)

    def test_arguments_after_an_injected_client_are_the_clients(self):
        build = Path('/build')
        command = [TREE_CMAKE, '-E', 'env', 'LD_PRELOAD=/build/libcugeo_geometry_cuda_allocation_faults.so',
                   '/build/cugeo_geometry_cuda_sdk_point_region_reduction', 'wide_lane_state_capacity_fallback']
        client, _, wrapper = suite.command_artifacts(
            dict(name='sdk_point_region_reduction_lane_fallback', command=command), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        self.assertEqual(client, command[4:])
        self.assertEqual(wrapper['injector'], '/build/libcugeo_geometry_cuda_allocation_faults.so')

    def test_cmake_script_wrapper_runs_its_client_after_the_separator(self):
        build, source = Path('/build'), Path('/source')
        command = [TREE_CMAKE, '-DPRELOAD=/build/libcugeo_geometry_cuda_late_h2d_copies.so',
                   '-DPROOF_DIR=/build/late_h2d', '-P', str(source / 'cmake/RunLateH2d.cmake'), '--',
                   '/build/cugeo_geometry_cuda_late_h2d_probe', '--attributes']
        test = dict(name='sdk_late_h2d_probe', command=command)
        client, files, wrapper = suite.command_artifacts(test, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        self.assertEqual(client, command[6:])
        self.assertEqual(files[1:], [source / 'cmake/RunLateH2d.cmake', build / 'libcugeo_geometry_cuda_late_h2d_copies.so'])
        self.assertEqual(wrapper['method'], 'cmake_script')
        script_only = [command[0], '-DBUILD_DIR=/build', '-P', str(source / 'tests/installed/Check.cmake')]
        self.assertEqual(suite.command_artifacts(dict(name='interface', command=script_only), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)[0], [])
        changes = [command[:5] + ['/build/cugeo_geometry_cuda_late_h2d_probe'], command[:5] + ['--', '/elsewhere/probe'],
                   command[:4], [command[0], 'PRELOAD=x', *command[3:]],
                   [command[0], '-DPRELOAD=/build/libcugeo_geometry_cuda_unapproved.so', *command[2:]],
                   [command[0], '-DPRELOAD=/elsewhere/libcugeo_geometry_cuda_late_h2d_copies.so', *command[2:]]]
        for changed in changes:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)

    def test_sanitizer_wrapper_runs_its_build_client(self):
        build = Path('/build')
        with tempfile.TemporaryDirectory() as temp:
            sanitizer = Path(temp) / 'compute-sanitizer'
            sanitizer.write_bytes(b'sanitizer')
            runner = Path(temp) / 'run_compute_sanitizer.sh'
            runner.write_bytes(b'runner')
            prefix = ['/bin/sh', str(runner), str(sanitizer)]
            options = ['--tool', 'memcheck', '--error-exitcode', '9']
            client = ['/build/cugeo_geometry_cuda_sdk_proximity_claim_order', 'small', 'small_wide']
            command = [*prefix, *options, *client]
            test = dict(name='sdk_proximity_claim_order_memcheck', command=command)
            self.assertEqual(suite.command_artifacts(test, build, cmake=TREE_CMAKE, ctest=TREE_CTEST),
                             (client, [sanitizer.resolve(), runner.resolve()],
                              dict(method='compute_sanitizer', wrapper=str(sanitizer.resolve()), injector=None)))
            self.assertEqual(suite.command_artifacts(test, build, cmake=None, ctest=None),
                             suite.command_artifacts(test, build, cmake=TREE_CMAKE, ctest=TREE_CTEST))
            shaped = dict(test, command=[*command, '-P'])
            self.assertEqual(suite.command_artifacts(shaped, build, cmake=None, ctest=None)[0], [*client, '-P'])
            renamed = Path(temp) / 'other-tool'
            renamed.write_bytes(b'sanitizer')
            other_runner = Path(temp) / 'run_other.sh'
            other_runner.write_bytes(b'runner')
            leak = [*command[:7], '--leak-check', 'full', *client]
            self.assertEqual(suite.command_artifacts(dict(test, command=leak), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)[0], client)
            for code in ('1', '99', '255'):
                changed = [*prefix, *options[:3], code, *client]
                self.assertEqual(suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)[0], client)
            for code in ('0', '256', '-1', '09', 'x'):
                changed = [*prefix, *options[:3], code, *client]
                with self.subTest(code=code), self.assertRaisesRegex(ValueError, 'unrecognized native sanitizer option'):
                    suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
            for changed in ([*prefix, *options[:2], *client], [*prefix, *client]):
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'no nonzero --error-exitcode'):
                    suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
            # A sanitizer outside the runner would count an attach failure as a finding.
            for changed in ([str(sanitizer), *options, *client], ['/bin/sh', str(other_runner), str(sanitizer), *options, *client],
                            ['/bin/sh', str(Path(temp) / 'missing' / runner.name), str(sanitizer), *options, *client],
                            ['/bin/sh', str(runner), str(Path(temp) / 'missing' / sanitizer.name), *options, *client],
                            ['/bin/sh', str(runner), str(renamed), *options, *client],
                            ['/bin/bash', str(runner), str(sanitizer), *options, *client],
                            [*prefix, *options, '/elsewhere/client'], [*prefix, *options],
                            [*prefix, *options[:1], 'unknown', *options[2:], *client]):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
            for option in (['--suppressions', '/elsewhere/rules'], ['--suppressions=/elsewhere/rules.xml'],
                           ['--injection-path=/opt/elsewhere'], ['--injection-path', '/opt/elsewhere'],
                           ['--injection-path=/build/injection'], ['--error-exitcode', '0'],
                           ['--error-exitcode', '9'], ['--tool', 'racecheck'], ['--leak-check', 'full', '--leak-check', 'full']):
                changed = [*command[:7], *option, *client]
                with self.subTest(option=option), self.assertRaisesRegex(ValueError, 'unrecognized native sanitizer option'):
                    suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)

    def test_a_sanitizer_test_that_can_report_a_skip_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            sanitizer = Path(temp) / 'compute-sanitizer'
            sanitizer.write_bytes(b'sanitizer')
            runner = Path(temp) / 'run_compute_sanitizer.sh'
            runner.write_bytes(b'runner')
            test = dict(name='sdk_proximity_claim_order_memcheck',
                        command=['/bin/sh', str(runner), str(sanitizer), '--tool', 'memcheck', '--error-exitcode', '9',
                                 '/build/cugeo_geometry_cuda_sdk_proximity_claim_order'])
            self.assertEqual(suite.command_artifacts(test, Path('/build'), cmake=TREE_CMAKE, ctest=TREE_CTEST)[2]['method'],
                             'compute_sanitizer')
            for skip in (dict(name='SKIP_RETURN_CODE', value=77), dict(name='SKIP_REGULAR_EXPRESSION', value=['SKIP'])):
                with self.subTest(skip=skip), self.assertRaisesRegex(ValueError, 'can report a skip'):
                    suite.command_artifacts(dict(test, properties=[skip]), Path('/build'), cmake=TREE_CMAKE,
                                            ctest=TREE_CTEST)

    def test_a_sanitizer_test_with_an_external_defect_waiver_skips_only_with_code_77(self):
        build = Path('/build')
        with tempfile.TemporaryDirectory() as temp:
            sanitizer = Path(temp) / 'compute-sanitizer'
            sanitizer.write_bytes(b'sanitizer')
            runner = Path(temp) / 'run_compute_sanitizer.sh'
            runner.write_bytes(b'runner')
            waiver = ['--external-defect', 'tool-crash', '--exit-status', '139', '--signature', '^fault signal 11 ', '--']
            client = ['/build/cugeo_geometry_cuda_sdk_selected_region_pairs', '--fixture']
            command = ['/bin/sh', str(runner), *waiver, str(sanitizer), '--tool', 'synccheck', '--error-exitcode', '9',
                       *client]
            skip = dict(name='SKIP_RETURN_CODE', value=77)
            test = dict(name='sdk_selected_region_pairs_synccheck', command=command, properties=[skip])
            self.assertEqual(suite.command_artifacts(test, build, cmake=TREE_CMAKE, ctest=TREE_CTEST),
                             (client, [sanitizer.resolve(), runner.resolve()],
                              dict(method='compute_sanitizer', wrapper=str(sanitizer.resolve()), injector=None)))
            for properties in ([], [dict(name='SKIP_RETURN_CODE', value=9)],
                               [skip, dict(name='SKIP_REGULAR_EXPRESSION', value=['SKIP'])]):
                with self.subTest(properties=properties), self.assertRaisesRegex(ValueError, 'can report a skip'):
                    suite.command_artifacts(dict(test, properties=properties), build, cmake=TREE_CMAKE,
                                            ctest=TREE_CTEST)
            unclosed = [part for part in command if part != '--']
            unsigned = [part for part in command if part not in ('--signature', '^fault signal 11 ')]
            for changed, message in ((unclosed, 'malformed sanitizer waiver'),
                                     (unsigned, 'needs one --external-defect')):
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, message):
                    suite.command_artifacts(dict(test, command=changed), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)

    SKIP = 'echo "SKIP CUDA 13.0.88 is before 13.2, which adds cudaMemcpyWithAttributesAsync" && exit 77'

    def skip_stub(self, **changes):
        test = dict(name='sdk_late_h2d_probe_attributes', command=['/bin/sh', '-c', self.SKIP],
                    properties=[dict(name='SKIP_RETURN_CODE', value=77)])
        return {**test, **changes}

    def test_a_skip_stub_runs_nothing_and_anything_else_from_a_shell_is_refused(self):
        build = Path('/build')
        self.assertEqual(suite.command_artifacts(self.skip_stub(), build, cmake=TREE_CMAKE, ctest=TREE_CTEST),
                         ([], [], dict(method='skip_stub', wrapper='/bin/sh', injector=None)))
        sanitizer = self.skip_stub(command=['/bin/sh', '-c', self.SKIP, 'skip', '--tool', 'memcheck',
                                            '/build/cugeo_geometry_cuda_sdk_jobs'])
        self.assertEqual(suite.command_artifacts(sanitizer, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)[2]['method'], 'skip_stub')
        preloaded = self.skip_stub(properties=[dict(name='SKIP_RETURN_CODE', value=77), dict(
            name='ENVIRONMENT', value=['LD_PRELOAD=/build/libcugeo_geometry_cuda_fence_faults.so'])])
        for changed in (self.skip_stub(properties=[]),
                        self.skip_stub(properties=[dict(name='SKIP_RETURN_CODE', value=0)]),
                        self.skip_stub(command=['/bin/sh', '-c', self.SKIP + '; /build/cugeo_geometry_cuda_sdk_jobs']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP $(LD_PRELOAD=/tmp/libunapproved.so '
                                                '/bin/true) unavailable" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP `/bin/true` unavailable" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP ${LD_PRELOAD} unavailable" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP $HOME unavailable" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP a\\" ; /bin/true ; echo \\"b" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', 'echo "SKIP a" ; /bin/true ; echo "b" && exit 77']),
                        self.skip_stub(command=['/bin/sh', '-c', '/build/cugeo_geometry_cuda_sdk_jobs']),
                        self.skip_stub(command=['/bin/bash', '-c', self.SKIP]),
                        self.skip_stub(command=['/usr/bin/python3', '-c', self.SKIP]), preloaded):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'unrecognized native test command'):
                suite.command_artifacts(changed, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)

    def test_tree_problems_name_each_refused_test_and_nothing_else(self):
        build = Path('/build')
        tests = [dict(name='sdk_jobs', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[]),
                 self.skip_stub(),
                 dict(name='sdk_cuda_status_faults', command=[TREE_CMAKE, '-E', 'env',
                      'LD_PRELOAD=/build/libcugeo_geometry_cuda_runtime_faults.so', '/build/cugeo_geometry_cuda_sdk_cuda_status_faults'],
                      properties=[])]
        discovery = dict(kind='ctestInfo', version={'major': 1}, tests=tests)
        self.assertEqual(suite.tree_problems(discovery, build, cmake=TREE_CMAKE, ctest=TREE_CTEST), [])
        residency = dict(name='cugeo_geometry_cuda_dso_residency', properties=[],
                         command=['/build/cugeo_geometry_cuda_dso_residency', '/build/libcugeo_geometry_cuda.so'])
        self.assertEqual(suite.tree_problems(dict(discovery, tests=[*tests, residency]), build, cmake=TREE_CMAKE, ctest=TREE_CTEST), [])
        self.assertEqual(suite.command_artifacts(residency, build, cmake=TREE_CMAKE, ctest=TREE_CTEST), (residency['command'], [], None))
        refused = [dict(name='retired_alias', command=['/build/cugeo_geometry_cuda_dso_residency',
                       '/build/libspatial_query.so'], properties=[]),
                   dict(name='shell', command=['/bin/sh', '-c', 'true'], properties=[]),
                   dict(name='system_preload', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[
                       dict(name='ENVIRONMENT', value=['LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libm.so.6'])]),
                   dict(name='bare_preload', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[
                       dict(name='ENVIRONMENT', value=['LD_PRELOAD=libm.so.6'])]),
                   dict(name='sdk_preload', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[
                       dict(name='ENVIRONMENT', value=['LD_PRELOAD=/build/libcugeo_geometry_cuda.so'])]),
                   dict(name='unbuilt_preload', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[
                       dict(name='ENVIRONMENT', value=['LD_PRELOAD=/build/libunlisted.so'])])]
        problems = suite.tree_problems(dict(discovery, tests=tests + refused), build, cmake=TREE_CMAKE, ctest=TREE_CTEST)
        self.assertEqual([problem.split(': ')[1] for problem in problems], [test['name'] for test in refused])
        self.assertIn('unrecognized native test command wrapper: shell', problems[1])
        self.assertEqual(suite.tree_problems(dict(discovery, tests=[]), build, cmake=TREE_CMAKE, ctest=TREE_CTEST),
                         ['empty native discovery'])
        self.assertEqual(suite.tree_problems(dict(discovery, tests=[*tests, tests[0]]), build, cmake=TREE_CMAKE,
                                             ctest=TREE_CTEST), ['duplicate native tests: sdk_jobs'])
        self.assertEqual(suite.tree_problems(discovery, build, cmake=TREE_CMAKE, ctest=TREE_CTEST), [])

    def test_cmake_wrappers_run_the_trees_cmake_and_never_the_one_on_path(self):
        build = Path('/build')
        env = ['-E', 'env', 'LD_PRELOAD=/build/libcugeo_geometry_cuda_runtime_faults.so', '/build/cugeo_geometry_cuda_sdk_cuda_status_faults']
        script = ['-DPRELOAD=/build/libcugeo_geometry_cuda_late_h2d_copies.so', '-P', '/source/cmake/RunLateH2d.cmake', '--',
                  '/build/cugeo_geometry_cuda_late_h2d_probe']
        which = lambda name: PATH_CMAKE if name == 'cmake' else None
        for form, arguments in (('cmake_env', env), ('cmake_script', script)):
            with patch('shutil.which', side_effect=which):
                accepted = suite.command_artifacts(dict(name='wrapped', command=[TREE_CMAKE, *arguments]), build,
                                                   cmake=TREE_CMAKE, ctest=TREE_CTEST)
                self.assertEqual((accepted[2]['method'], accepted[2]['wrapper']), (form, TREE_CMAKE))
                for other in (PATH_CMAKE, THIRD_CMAKE):
                    with self.subTest(form=form, wrapper=other), self.assertRaisesRegex(
                            ValueError, 'unrecognized native test command wrapper: wrapped'):
                        suite.command_artifacts(dict(name='wrapped', command=[other, *arguments]), build,
                                                cmake=TREE_CMAKE, ctest=TREE_CTEST)
                self.assertEqual(suite.command_artifacts(dict(name='wrapped', command=[PATH_CMAKE, *arguments]),
                                                         build, cmake=PATH_CMAKE, ctest=TREE_CTEST)[2]['wrapper'],
                         PATH_CMAKE)
        discovery = dict(kind='ctestInfo', version={'major': 1}, properties=[], tests=[
            dict(name='wrapped', command=[PATH_CMAKE, *env], properties=[])])
        self.assertEqual(suite.tree_problems(discovery, build, cmake=PATH_CMAKE, ctest=TREE_CTEST), [])
        self.assertEqual(len(suite.tree_problems(discovery, build, cmake=TREE_CMAKE, ctest=TREE_CTEST)), 1)

    def test_a_wrapper_is_refused_by_name_when_the_tree_names_no_program(self):
        """The shape of a wrapper, not its program's name, decides: a cmake that is not called ``cmake`` is one."""
        build = Path('/build')
        for program in (TREE_CMAKE, '/opt/tree-configure/bin/cmake3', '/opt/tree-configure/bin/cmake-3.28'):
            for tail in (['-E', 'env', '/build/cugeo_geometry_cuda_sdk_jobs'], ['-DBUILD_DIR=/build', '-P', '/s/x.cmake']):
                wrapped = dict(name='wrapped', command=[program, *tail], properties=[])
                with self.subTest(program=program, tail=tail), self.assertRaisesRegex(
                        ValueError, 'cmake wrapper but the tree names no CMAKE_COMMAND: wrapped'):
                    suite.command_artifacts(wrapped, build, cmake=None, ctest=TREE_CTEST)
        preloaded = dict(name='sdk_host_allocator', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[
            dict(name='ENVIRONMENT', value=['LD_PRELOAD=/build/libcugeo_geometry_cuda_allocation_faults.so'])])
        with self.assertRaisesRegex(ValueError, 'ctest_environment test but the tree names no CMAKE_CTEST_COMMAND: '
                                    'sdk_host_allocator'):
            suite.command_artifacts(preloaded, build, cmake=TREE_CMAKE, ctest=None)
        self.assertEqual(suite.command_artifacts(preloaded, build, cmake=None, ctest=TREE_CTEST)[2]['wrapper'],
                         TREE_CTEST)
        direct = dict(name='sdk_jobs', command=['/build/cugeo_geometry_cuda_sdk_jobs'], properties=[])
        self.assertEqual(suite.command_artifacts(direct, build, cmake=None, ctest=None), (direct['command'], [], None))

    def test_the_trees_programs_are_read_from_its_cache_and_a_missing_one_is_refused_by_name(self):
        read = {'CMAKE_COMMAND': suite.tree_cmake, 'CMAKE_CTEST_COMMAND': suite.tree_ctest}
        other = {'CMAKE_COMMAND': 'CMAKE_CTEST_COMMAND', 'CMAKE_CTEST_COMMAND': 'CMAKE_COMMAND'}
        for entry, function in read.items():
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as temp:
                build = Path(temp)
                with self.assertRaisesRegex(ValueError, f'CMakeCache.txt is unreadable, so its {entry} is unknown'):
                    function(build)
                (build / 'CMakeCache.txt').mkdir()
                with self.assertRaisesRegex(ValueError, f'{entry} is unknown'):
                    function(build)
                (build / 'CMakeCache.txt').rmdir()
                for text in ('', f'{other[entry]}:INTERNAL=/opt/tree/bin/x\n', f'//{entry}:INTERNAL=/x\n',
                             f'# {entry}:INTERNAL=/opt/tree/bin/x\n', f'{entry}:INTERNAL=\n', f'{entry}:INTERNAL=x\n'):
                    (build / 'CMakeCache.txt').write_text(text)
                    with self.subTest(text=text), self.assertRaisesRegex(ValueError, f'no absolute {entry}'):
                        function(build)
                (build / 'CMakeCache.txt').write_text(f'{other[entry]}:INTERNAL=/o/x\n{entry}:INTERNAL=/opt/tree/bin/y\n')
                self.assertEqual(function(build), '/opt/tree/bin/y')


class ReplayProtocolTests(unittest.TestCase):
    """The admitted wrapper's executable and input closure comes from actual configured CTest metadata."""
    SCRIPT = 'replay_checks.py'
    FIXTURE = 'replay-fixture'
    FILES = ('rows.tsv', 'pairs.tsv', 'oracle.tsv')
    EXTRA = ()
    TIER = 'merge'

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.source = Path(temporary.name)
        cls.build = cls.source / 'build'
        cls.uv = cls.source / 'uv'
        cls.python = cls.source / 'python'
        cls.uv.symlink_to(shutil.which('uv'))
        cls.python.symlink_to(sys.executable)
        sdk = ROOT / 'backends/cuda'
        (cls.source / 'CMakeLists.txt').write_text(f'''cmake_minimum_required(VERSION 3.25)
project(protocol_metadata NONE)
enable_testing()
set(BUILD_TESTING ON)
set(CUGEO_GEOMETRY_CUDA_TEST_UV "{cls.uv}" CACHE FILEPATH "")
set(CUGEO_GEOMETRY_CUDA_TEST_PYTHON "{cls.python}" CACHE FILEPATH "")
include("{sdk}/cmake/TestRegistration.cmake")
include("{sdk}/cmake/TestTiers.cmake")
cugeo_geometry_cuda_add_test(NAME preparation_pair_replay_protocol
  COMMAND "${{CUGEO_GEOMETRY_CUDA_TEST_UV}}" run --no-project --no-config
    --python "${{CUGEO_GEOMETRY_CUDA_TEST_PYTHON}}" "${{CUGEO_GEOMETRY_CUDA_TEST_PYTHON}}"
    "{suite.REPLAY_STUDY}/{cls.SCRIPT}"
    "${{CMAKE_CURRENT_BINARY_DIR}}/cugeo_geometry_cuda_preparation_coverage_study"
    "{suite.REPLAY_STUDY}/{cls.FIXTURE}"
  LABELS gpu preparation {'tier:'+cls.TIER if cls.TIER != 'merge' else ''} TIMEOUT 60)
spatial_assign_test_tiers("${{CMAKE_CURRENT_SOURCE_DIR}}")
''')
        subprocess.run(['cmake', '-S', str(cls.source), '-B', str(cls.build), '-G', 'Ninja'],
                       capture_output=True, text=True, check=True)
        cls.cmake, cls.ctest = suite.tree_cmake(cls.build), suite.tree_ctest(cls.build)
        cls.discovery = json.loads(subprocess.check_output(
            [cls.ctest, '--test-dir', str(cls.build), '--show-only=json-v1'], text=True))
        cls.test = suite.discovery_tests(cls.discovery)[0]

    def artifacts(self, test):
        return suite.command_artifacts(test, self.build, cmake=self.cmake, ctest=self.ctest)

    def test_actual_ctest_metadata_records_the_native_client_and_complete_protocol_inputs(self):
        client, files, wrapper = self.artifacts(self.test)
        self.assertEqual(client, [str(self.build / 'cugeo_geometry_cuda_preparation_coverage_study')])
        self.assertEqual(files, [self.uv.resolve(), self.python.resolve(), suite.REPLAY_STUDY / self.SCRIPT,
                                *(suite.REPLAY_STUDY / self.FIXTURE / name for name in self.FILES), *self.EXTRA])
        self.assertEqual(wrapper, dict(method='uv_python_protocol', wrapper=str(self.uv.resolve()), injector=None))
        self.assertEqual(suite.tree_problems(self.discovery, self.build, cmake=self.cmake, ctest=self.ctest), [])
        labels = next(p['value'] for p in self.test['properties'] if p['name'] == 'LABELS')
        self.assertIn('tier:'+self.TIER, labels)

    def test_unknown_commands_modes_paths_arguments_and_outcome_overrides_are_refused(self):
        command = self.test['command']
        changes = []
        for index, value in ((0, '/other/uv'), (1, 'exec'), (2, '--project'),
                             (3, '--config-file'), (4, '--with'), (5, '/other/python'),
                             (6, '/other/python'), (7, str(suite.REPLAY_STUDY / 'run.py')),
                             (8, str(self.build / 'other_client')), (8, '/elsewhere/client'),
                             (9, str(suite.REPLAY_STUDY / 'fixtures')), (9, self.FIXTURE),
                             (9, str(suite.REPLAY_STUDY / ('point-fixture' if self.FIXTURE=='replay-fixture' else 'replay-fixture')))):
            changed = deepcopy(self.test); changed['command'][index] = value; changes.append(changed)
        for changed_command in (command[:-1], command + ['--check-replay'], command + ['--mode', 'arbitrary']):
            changes.append(dict(self.test, command=changed_command))
        for property_name, value in (('ENVIRONMENT', ['PYTHONPATH=/other']), ('SKIP_RETURN_CODE', 77),
                                     ('SKIP_REGULAR_EXPRESSION', ['SKIP'])):
            changed = deepcopy(self.test); changed['properties'].append(dict(name=property_name, value=value))
            changes.append(changed)
        for changed in changes:
            with self.subTest(command=changed['command'], properties=changed['properties']), self.assertRaises(ValueError):
                self.artifacts(changed)

    def test_missing_configured_executable_or_cache_refuses_the_protocol(self):
        self.python.unlink()
        try:
            with self.assertRaises(ValueError):
                self.artifacts(self.test)
        finally:
            self.python.symlink_to(sys.executable)
        cache = self.build / 'CMakeCache.txt'
        original = cache.read_bytes()
        try:
            cache.write_text('')
            with self.assertRaises(ValueError):
                self.artifacts(self.test)
        finally:
            cache.write_bytes(original)


class PointReplayProtocolTests(ReplayProtocolTests):
    SCRIPT = 'point_checks.py'
    FIXTURE = 'point-fixture'
    FILES = ('rows.tsv', 'oracle.tsv', 'locations.tsv', 'manifest.json', 'capture.sql')


class RelateReplayProtocolTests(ReplayProtocolTests):
    SCRIPT = 'relate_checks.py'
    FIXTURE = 'relate-fixture'
    FILES = ('rows.tsv', 'pairs.tsv', 'intersects.tsv', 'within.tsv', 'contains.tsv', 'covers.tsv',
             'coveredby.tsv', 'touches.tsv', 'manifest.json', 'capture.sql', 'numeric-pairs.tsv',
             'numeric-intersects.tsv', 'numeric-within.tsv', 'numeric-contains.tsv', 'numeric-covers.tsv',
             'numeric-coveredby.tsv', 'numeric-touches.tsv', 'null-pairs.tsv', 'null-intersects.tsv',
             'null-within.tsv', 'null-contains.tsv', 'null-covers.tsv', 'null-coveredby.tsv', 'null-touches.tsv')


class RelateConcurrencyProtocolTests(RelateReplayProtocolTests):
    SCRIPT = 'relate_concurrency.py'
    EXTRA = (suite.REPLAY_STUDY / 'relate_checks.py', ROOT / 'tools/gpu_run', *suite.CI_STEP_METADATA_FILES)
    TIER = 'on-demand'

    def test_namespace_entry_records_no_native_executable_and_exact_helpers(self):
        with (self.source / 'CMakeLists.txt').open('a') as cmake:
            cmake.write(f'''
cugeo_geometry_cuda_add_test(NAME namespace_characterization
  COMMAND "${{CUGEO_GEOMETRY_CUDA_TEST_UV}}" run --no-project --no-config
    --python "${{CUGEO_GEOMETRY_CUDA_TEST_PYTHON}}" "${{CUGEO_GEOMETRY_CUDA_TEST_PYTHON}}"
    "{suite.REPLAY_STUDY}/relate_namespace.py" "${{CMAKE_CURRENT_BINARY_DIR}}"
  LABELS gpu preparation tier:on-demand RUN_SERIAL TIMEOUT 30)
''')
        subprocess.run([self.cmake, '-S', str(self.source), '-B', str(self.build)], check=True, capture_output=True)
        listing = json.loads(subprocess.check_output([self.ctest, '--test-dir', str(self.build),
                                                     '--show-only=json-v1'], text=True))
        test = next(t for t in listing['tests'] if t['name'] == 'namespace_characterization')
        client, files, wrapper = self.artifacts(test)
        self.assertEqual(client, [])
        self.assertEqual(files, [self.uv.resolve(), self.python.resolve(), suite.REPLAY_STUDY / 'relate_namespace.py',
                                suite.REPLAY_STUDY / 'relate_concurrency.py', ROOT / 'tools/gpu_run', *suite.CI_STEP_METADATA_FILES])
        for args in ([*test['command'], '--mode'], [*test['command'][:-1], '/elsewhere']):
            with self.assertRaises(ValueError):
                self.artifacts(dict(test, command=args))


if __name__ == '__main__':
    unittest.main()
