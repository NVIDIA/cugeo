# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functional namespace-characterization controls with real children and modeled driver/CLI boundaries."""
import ctypes
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import uuid

from test_gpu_run import load_gpu_run

STUDY = Path(__file__).resolve().parents[2] / 'backends/cuda/benchmarks/coverage-study'
sys.path.insert(0, str(STUDY))
import relate_namespace as ns

DEVICE = 'GPU-5a91d822-8d4c-45b9-a3ee-82317d643eb9'
INDEX_ZERO = 'GPU-d6ad5923-a889-4f4c-9b8b-4bf189351f9c'
ENV = dict(CUGEO_CI_STEP='cugeo-ci-12-34-step-abcd', CUGEO_CI_PIPELINE='12', CUGEO_CI_JOB='34',
           CUDA_VISIBLE_DEVICES=DEVICE)
HOST, PARENT, INIT = 800002, 800001, 800000


class Platform:
    def __init__(self, root, mode):
        self.state, self.events = root / 'context', root / 'events'
        self.mode, self.child, self.token = mode, None, None
        self.original = ns.cohort.blocked
        self.held_reads = 0
        self.replace_driver = False

    def blocked(self, command):
        if self.replace_driver:
            command = self.command()
        self.child, self.token = self.original(command)
        return self.child, self.token

    def command(self):
        create = "raise OSError('library unavailable')" if self.mode == 'library' else \
            "raise ValueError('cuCtxCreate_v2 status 999')" if self.mode == 'context' else \
            "os._exit(8)" if self.mode == 'premature' else \
            "import signal; signal.pause()" if self.mode == 'hang' else \
            f"state.write_text('active'); events.write_text('create\\n'); return None, None, expected"
        code = f'''import sys,os
from pathlib import Path
sys.path.insert(0,{str(STUDY)!r})
import relate_namespace as n
state,events=Path({str(self.state)!r}),Path({str(self.events)!r})
def create(expected):
    {create}
def destroy(driver,context):
    state.unlink()
    with events.open('a') as f: f.write('destroy\\n')
n.create_context,n.destroy_context=create,destroy
n.context_child({DEVICE!r})
'''
        return [sys.executable, '-c', code]

    def run(self, command, **kwargs):
        if '--held' in command:
            text = ''
        elif '--version' in command:
            text = 'unavailable' if self.mode == 'version' else 'NVML version : modeled-nvml\n'
        elif any(arg.startswith('--query-gpu=') for arg in command):
            text = f'{DEVICE}, modeled GPU, modeled-driver\n'
        elif command[1:2] == ['inspect']:
            text = json.dumps([dict(Config=dict(Image='registry@sha256:pin', Labels={
                'org.cugeo.ci-pipeline': '12', 'org.cugeo.ci-job': '34', 'org.cugeo.ci-role': 'step'}),
                State=dict(Pid=INIT), Image='sha256:image')])
        elif command[1:2] == ['top']:
            if self.mode == 'denied':
                raise PermissionError('own-container listing denied')
            rows = [f'{INIT} 1 init', f'{PARENT} {INIT} parent']
            if self.child.poll() is None:
                if self.mode != 'missing':
                    rows.append(f'{HOST} {PARENT} python {self.token}')
                if self.mode == 'collision':
                    rows.append(f'{self.child.pid} {INIT} other')
            text = 'PID PPID COMMAND\n'+'\n'.join(rows)+'\n'
        else:
            active = self.state.exists()
            if self.mode == 'exited' and self.events.exists():
                active = True
            pid = self.child.pid if self.mode in ('local', 'collision') else HOST
            if self.mode == 'foreign':
                pid = 900000
            text = f'{pid}, context-child, {DEVICE}\n' if active else ''
            if self.mode == 'duplicate' and active:
                text += text
            if self.mode == 'transient' and active:
                self.held_reads += 1
                if self.held_reads == 2:
                    text = ''
        return subprocess.CompletedProcess(command, 0, text, '')


class NamespaceTests(unittest.TestCase):
    def test_namespace_metadata_execution_stays_out_of_the_library_reader(self):
        commands = []
        original = ns.Budget.read
        def read(budget, command, **options):
            commands.append(command)
            return original(budget, command, **options)
        owner = ns.cohort.ci_image_run
        with patch.object(ns.Budget, 'read', new=read), \
                patch.object(owner, 'docker_lines', wraps=owner.docker_lines) as queries:
            status, targets, children, records = self.entry_visibility(DEVICE)
        self.assertEqual((status, children), (0, 1))
        self.assertEqual(queries.call_count, 5)
        self.assertFalse(any(command[1:2] in (['inspect'], ['top']) for command in commands))
        self.assertTrue(all(command[0] in (sys.executable, 'nvidia-smi') for command in commands))
        self.assertEqual(set(targets), {DEVICE})
        self.assertTrue(any(r['event'] == 'characterization' for r in records))

    def entry_visibility(self, visibility, returned=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            platform = Platform(root, 'host')
            platform.replace_driver = True
            original = platform.run
            targets = []
            def run(command, **kwargs):
                if any(arg.startswith(('--query-gpu=', '--query-compute-apps=')) for arg in command):
                    target = command[command.index('-i') + 1]
                    targets.append(target)
                    if any(arg.startswith('--query-gpu=') for arg in command):
                        device = returned or (INDEX_ZERO if target == '0' else DEVICE)
                        return subprocess.CompletedProcess(command, 0, f'{device}, modeled GPU, modeled-driver\n', '')
                return original(command, **kwargs)
            env = dict(ENV, CUGEO_CI_COMMIT='1' * 40,
                       CUDA_DEVICE_ORDER='PCI_BUS_ID')
            env['CUDA_VISIBLE_DEVICES'] = visibility
            if visibility is None:
                del env['CUDA_VISIBLE_DEVICES']
            output = io.StringIO()
            def child(command):
                self.assertEqual(command[-1], DEVICE)
                self.assertEqual(dict(os.environ), inherited)
                return platform.blocked(command)
            with patch.dict(os.environ, env, clear=True), patch.object(sys, 'argv', ['diagnostic', str(root)]), \
                    patch.object(ns.subprocess, 'run', side_effect=run), \
                    patch.object(ns.cohort, 'blocked', side_effect=child) as blocked, \
                    patch.object(ns.signal, 'signal'), patch.object(ns.signal, 'alarm'), patch('sys.stdout', output):
                inherited = dict(os.environ)
                status = ns.main()
                self.assertEqual(dict(os.environ), inherited)
            if platform.child:
                self.assertIsNotNone(platform.child.poll())
            return status, targets, blocked.call_count, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_regression_inherited_uuid_targets_identity_and_all_context_samples(self):
        status, targets, children, records = self.entry_visibility(DEVICE)
        self.assertTrue(targets)
        self.assertEqual(set(targets), {DEVICE})
        self.assertEqual((status, children), (0, 1))
        self.assertEqual([r['phase'] for r in records if r['event'] == 'namespace_sample'],
                         ['before', 'held', 'after_exit'])
        self.assertTrue(any(r.get('query_target') == DEVICE and r.get('cuda_visible_devices') == DEVICE for r in records))

    def test_regression_unproven_visibility_never_starts_context(self):
        for value in (None, '', '0', '0,1', DEVICE + ',' + INDEX_ZERO, DEVICE + ',',
                      'GPU-5a91', 'GPU-' + 'f' * 36, ' ' + DEVICE, 'MIG-' + DEVICE[4:]):
            with self.subTest(visibility=value):
                status, targets, children, records = self.entry_visibility(value)
                self.assertEqual((status, children), (1, 0))
                self.assertEqual(targets, [])
                self.assertFalse(any(r['event'] == 'characterization' for r in records))

    def test_regression_conflicting_identity_never_starts_context(self):
        status, targets, children, _ = self.entry_visibility(DEVICE, returned=INDEX_ZERO)
        self.assertEqual((status, children), (1, 0))
        self.assertEqual(targets, [DEVICE])

    def functional(self, mode):
        with tempfile.TemporaryDirectory() as temporary:
            platform = Platform(Path(temporary), mode)
            budget = ns.Budget()
            output = io.StringIO()
            error = None
            with patch.object(ns.subprocess, 'run', side_effect=platform.run), \
                    patch.object(ns.cohort, 'blocked', side_effect=platform.blocked), \
                    patch('sys.stdout', output):
                observer = ns.cohort.Observer(Mock(), ENV, bound=budget.bound)
                try:
                    ns.observe(observer, budget, DEVICE, platform.command(), load_gpu_run())
                except (OSError, ValueError, TimeoutError) as caught:
                    error = caught
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertIsNotNone(platform.child.poll())
            self.assertTrue(platform.child.stdout.closed)
            self.assertTrue(platform.child.stdin.closed)
            self.assertLessEqual(budget.counts['nvml'], 6)
            self.assertLessEqual(budget.counts['top'], 4)
            self.assertEqual(budget.counts['inspect'], 1)
            events = platform.events.read_text().splitlines() if platform.events.exists() else []
            self.assertLessEqual(events.count('create'), 1)
            return error, records, events

    def test_owned_host_and_local_lifecycle_correlations_authorize_no_comparison(self):
        for mode in ('host', 'local'):
            with self.subTest(mode=mode):
                error, records, events = self.functional(mode)
                self.assertIsNone(error)
                result, = [r for r in records if r['event'] == 'characterization']
                self.assertEqual(result['representation'], mode)
                self.assertIs(result['comparison_allowed'], False)
                self.assertIn('unestablished', result['scope'])
                self.assertEqual(events, ['create', 'destroy'])
                mapping, = [r for r in records if r['event'] == 'namespace_mapping']
                self.assertEqual(mapping['child']['ppid'], os.getpid())
                self.assertGreater(mapping['child']['start_ticks'], 0)
                self.assertTrue(mapping['child']['pid_namespace'].startswith('pid:['))
                self.assertEqual(mapping['host_child'], HOST)
                samples = [r for r in records if r['event'] == 'namespace_sample']
                self.assertEqual([r['phase'] for r in samples], ['before', 'held', 'after_exit'])
                self.assertEqual(len(samples[1]['before']), 1)

    def test_foreign_collision_duplicate_and_exited_evidence_never_becomes_ownership(self):
        for mode in ('foreign', 'collision', 'duplicate', 'exited', 'transient'):
            with self.subTest(mode=mode):
                error, records, events = self.functional(mode)
                self.assertIsInstance(error, ValueError)
                self.assertFalse(any(r['event'] == 'characterization' for r in records))
                self.assertEqual(events, ['create', 'destroy'])
                samples = [r for r in records if r['event'] == 'namespace_sample']
                self.assertEqual(len(samples), 3)
                if mode == 'duplicate':
                    self.assertEqual(len(samples[1]['before']), 2)
                    self.assertEqual(samples[1]['before'][0], samples[1]['before'][1])
                if mode == 'transient':
                    self.assertEqual(len(samples[1]['before']), 1)
                    self.assertEqual(samples[1]['after'], [])

    def test_ambiguous_equal_pid_domains_and_unavailable_process_records_fail(self):
        record = dict(pid=12, name='child', gpu_uuid=DEVICE)
        samples = [dict(before=[], after=[]), dict(before=[record], after=[record], container_processes={}),
                   dict(before=[], after=[])]
        with self.assertRaises(ValueError):
            ns.characterize(samples, 12, 12)
        for text in ('N/A', f'12, child\n', f'12, child, GPU-other\n'):
            with self.assertRaises(ValueError):
                ns.process_records(text, DEVICE)

    def test_unavailable_mapping_denial_library_and_premature_exit_cleanup(self):
        for mode in ('missing', 'denied', 'library', 'context', 'premature'):
            with self.subTest(mode=mode):
                error, records, events = self.functional(mode)
                self.assertIsNotNone(error)
                self.assertFalse(any(r['event'] == 'characterization' for r in records))
                self.assertEqual(events, [])
                cleanup, = [r for r in records if r['event'] == 'child_cleanup']
                self.assertIsInstance(cleanup['returncode'], int)
                if mode in ('library', 'context'):
                    output = ''.join(r['combined'] for r in records if r['event'] == 'child_output')
                    self.assertEqual(json.loads(output)['event'], 'context_error')

    def test_deadline_query_limits_and_timeout_output_are_fail_closed(self):
        for command, kind, limit in ((['modeled-metadata', 'inspect'], 'inspect', 1),
                                     (['modeled-metadata', 'top'], 'top', 4),
                                     (['nvidia-smi', '--query-compute-apps=pid'], None, 6)):
            budget = ns.Budget()
            with patch.object(ns.subprocess, 'run', return_value=subprocess.CompletedProcess(command, 0, '', '')) as run:
                for _ in range(limit):
                    budget.bound(kind) if kind else budget.read(command)
                with self.assertRaises(ValueError):
                    budget.bound(kind) if kind else budget.read(command)
                expected = 0 if kind else limit
                self.assertEqual(run.call_count, expected)
                budget.io_deadline = time.monotonic() - 1
                with self.assertRaises(TimeoutError):
                    budget.read(['other'])
                self.assertEqual(run.call_count, expected)
        with self.assertRaises(ValueError):
            ns.Budget().bound('unrecognized')
        with patch.object(ns.subprocess, 'run', side_effect=subprocess.TimeoutExpired(['tool'], 1, b'out', b'err')), \
                patch.object(ns, 'emit') as emit:
            with self.assertRaises(subprocess.TimeoutExpired):
                ns.Budget().read(['tool'])
            self.assertEqual(emit.call_args.kwargs['stdout'], 'out')
            self.assertEqual(emit.call_args.kwargs['stderr'], 'err')

    def test_context_child_deadline_kills_only_the_owned_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            platform = Platform(Path(temporary), 'host')
            command = [sys.executable, '-c', f'''import os,signal,sys
from pathlib import Path
sys.path.insert(0,{str(STUDY)!r})
import relate_namespace as n
Path({str(platform.state)!r}).write_text('active')
n.emit('context_ready', identity=n.identity(os.getpid()), uuid={DEVICE!r})
signal.pause()
''']
            bystander = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read(1)'],
                                         stdin=subprocess.PIPE)
            threads = set(threading.enumerate())
            observed = []
            output = io.StringIO()
            original = platform.run
            def read(command, **kwargs):
                if any(arg.startswith('--query-compute-apps=') for arg in command) and platform.state.exists():
                    begin = time.monotonic()
                    status = platform.child.wait(timeout=15)
                    observed.append((status, bystander.poll(), time.monotonic() - begin))
                return original(command, **kwargs)
            try:
                budget = ns.Budget()
                with patch.object(ns.subprocess, 'run', side_effect=read), \
                        patch.object(ns.cohort, 'blocked', side_effect=platform.blocked), \
                        patch('sys.stdout', output):
                    observer = ns.cohort.Observer(Mock(), ENV, bound=budget.bound)
                    with self.assertRaises(TimeoutError):
                        ns.observe(observer, budget, DEVICE, command, load_gpu_run())
                self.assertEqual([(status, other) for status, other, _ in observed], [(-signal.SIGKILL, None)])
                self.assertIsNone(bystander.poll())
                self.assertEqual(set(threading.enumerate()), threads)
                self.assertEqual(platform.child.returncode, -signal.SIGKILL)
                self.assertTrue(platform.child.stdout.closed)
                self.assertTrue(platform.child.stdin.closed)
                records = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertFalse(any(r['event'] == 'characterization' for r in records))
                cleanup, = [r for r in records if r['event'] == 'child_cleanup']
                self.assertEqual(cleanup['returncode'], -signal.SIGKILL)
                self.assertTrue(any(r['event'] == 'child_output' and 'context_ready' in r['combined'] for r in records))
                print(f'held-read exit observation: child={observed[0][0]}, bystander={observed[0][1]}, '
                      f'blocked_s={observed[0][2]:.3f}; cleanup complete, no observer thread remains')
            finally:
                if bystander.poll() is None:
                    bystander.kill()
                bystander.wait(timeout=5)
                bystander.stdin.close()

    def test_entry_retains_source_versions_and_prevents_an_automatic_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            platform = Platform(root, 'host')
            platform.replace_driver = True
            env = dict(ENV, CUGEO_CI_COMMIT='1' * 40)
            output = io.StringIO()
            with patch.dict(os.environ, env), patch.object(sys, 'argv', ['diagnostic', str(root)]), \
                    patch.object(ns.subprocess, 'run', side_effect=platform.run), \
                    patch.object(ns.cohort, 'blocked', side_effect=platform.blocked) as blocked, \
                    patch.object(ns.signal, 'signal'), patch.object(ns.signal, 'alarm') as alarm, \
                    patch('sys.stdout', output):
                self.assertEqual(ns.main(), 0)
                self.assertEqual(ns.main(), 1)
                self.assertEqual(blocked.call_count, 1)
                self.assertIn(unittest.mock.call(26), alarm.call_args_list)
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertTrue(any(r['event'] == 'source' and r['commit'] == env['CUGEO_CI_COMMIT'] for r in records))
            device, = [r for r in records if r['event'] == 'device']
            self.assertEqual(device['uuid'], DEVICE)
            self.assertEqual(device['driver_version'], 'modeled-driver')
            self.assertIn('modeled-nvml', device['versions'])
            self.assertTrue(any(r['event'] == 'invalid' for r in records))
            self.assertIsNotNone(platform.child.poll())

    def test_missing_version_or_source_never_starts_a_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            platform = Platform(Path(temporary), 'version')
            env = dict(ENV, CUGEO_CI_COMMIT='1' * 40)
            with patch.dict(os.environ, env), patch.object(sys, 'argv', ['diagnostic', temporary]), \
                    patch.object(ns.subprocess, 'run', side_effect=platform.run), \
                    patch.object(ns.cohort, 'blocked') as blocked, patch.object(ns.signal, 'signal'), \
                    patch.object(ns.signal, 'alarm'), patch.object(ns, 'emit'):
                self.assertEqual(ns.main(), 1)
                blocked.assert_not_called()
                with patch.dict(os.environ, {'CUGEO_CI_COMMIT': ''}):
                    self.assertEqual(ns.main(), 1)
                blocked.assert_not_called()

    def test_driver_boundary_creates_one_context_and_launches_no_application_kernel(self):
        driver = Mock()
        driver.cuInit.return_value = driver.cuDeviceGet.return_value = driver.cuCtxCreate_v2.return_value = 0
        driver.cuCtxDestroy_v2.return_value = 0
        def get_uuid(pointer, device):
            ctypes.memmove(pointer, uuid.UUID(DEVICE[4:]).bytes, 16)
            return 0
        driver.cuDeviceGetUuid.side_effect = get_uuid
        with patch.object(ns.ctypes, 'CDLL', return_value=driver):
            library, context, actual = ns.create_context(DEVICE)
            ns.destroy_context(library, context)
        self.assertEqual(actual, DEVICE)
        self.assertEqual([c[0] for c in driver.method_calls],
                         ['cuInit', 'cuDeviceGet', 'cuDeviceGetUuid', 'cuCtxCreate_v2', 'cuCtxDestroy_v2'])
        with patch.object(ns.ctypes, 'CDLL', side_effect=OSError('missing library')), self.assertRaises(OSError):
            ns.create_context(DEVICE)
        driver.cuCtxCreate_v2.reset_mock()
        with patch.object(ns.ctypes, 'CDLL', return_value=driver), self.assertRaises(ValueError):
            ns.create_context('GPU-00000000-0000-0000-0000-000000000002')
        driver.cuCtxCreate_v2.assert_not_called()


if __name__ == '__main__':
    unittest.main()
