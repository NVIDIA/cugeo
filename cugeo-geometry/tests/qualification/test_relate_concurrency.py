# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host controls for the bounded replay experiment; CUDA answers are never substituted."""
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_gpu_run import load_gpu_run

STUDY = Path(__file__).resolve().parents[2] / 'backends/cuda/benchmarks/coverage-study'
spec = importlib.util.spec_from_file_location('relate_concurrency', STUDY / 'relate_concurrency.py')
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
DEVICE = 'GPU-742d084d-18e3-4099-9f80-9df5a07b6f22'
INDEX_ZERO = 'GPU-851ef7c9-05a4-4fcb-bec6-b794b609a8d4'
ENV = dict(CUGEO_CI_STEP='cugeo-ci-12-34-step-abcd', CUGEO_CI_PIPELINE='12', CUGEO_CI_JOB='34',
           CUDA_VISIBLE_DEVICES=DEVICE)


def facts():
    return [dict(Config=dict(Image='registry/image@sha256:digest', Labels={
        'org.cugeo.ci-pipeline': '12', 'org.cugeo.ci-job': '34', 'org.cugeo.ci-role': 'step'}),
        State=dict(Pid=700000), Image='sha256:image')]


class RelateConcurrencyTests(unittest.TestCase):
    def test_metadata_execution_belongs_to_the_root_owner_by_default(self):
        def client(command, **options):
            text = json.dumps(facts()) if command[1] == 'inspect' else 'PID PPID COMMAND\n700000 1 init\n'
            return subprocess.CompletedProcess(command, 0, text, '')
        owner = experiment.ci_image_run
        with patch.object(owner.subprocess, 'run', side_effect=client) as executed, \
                patch.object(owner, 'docker_lines', wraps=owner.docker_lines) as queries, \
                patch.object(experiment, 'read', wraps=experiment.read) as library:
            observer = experiment.Observer(Mock(), ENV)
            self.assertEqual(observer.top(), {700000: (1, ['init'])})
            self.assertEqual(executed.call_count, 2)
            self.assertEqual(queries.call_count, 2)
            library.assert_not_called()

    def entry(self, visibility, returned=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            probe = root / 'probe'
            probe.touch()
            (root / 'pairs.tsv').write_text('stored occurrence\n')
            targets = []
            original = experiment.importlib.machinery.SourceFileLoader.exec_module
            def load(loader, module):
                original(loader, module)
                def identity(device, query, deadline):
                    targets.append(('identity', device))
                    return [f'{returned or (INDEX_ZERO if device == "0" else DEVICE)}, modeled GPU, 8.6']
                def processes(device, deadline):
                    targets.append(('process', device))
                    return []
                def quiet(device, deadline):
                    targets.append(('quiet', device))
                    return 0
                module.nvidia_smi, module.compute_processes, module.utilization = identity, processes, quiet
            def metadata(kind, *args, timeout):
                if kind == 'inspect':
                    return [json.dumps(facts())]
                return ['PID PPID COMMAND', '700000 1 init']
            def arms(command, observer, gpu, occurrences):
                observer.quiet()
                self.assertEqual(dict(os.environ), inherited)
                return 0
            env = dict(ENV, CUDA_DEVICE_ORDER='PCI_BUS_ID')
            env['CUDA_VISIBLE_DEVICES'] = visibility
            if visibility is None:
                del env['CUDA_VISIBLE_DEVICES']
            with patch.dict(os.environ, env, clear=True), \
                    patch.object(sys, 'argv', ['diagnostic', str(probe), str(root)]), \
                    patch.object(experiment, 'read', return_value=''), \
                    patch.object(experiment.ci_image_run, 'docker_lines', side_effect=metadata), \
                    patch.object(experiment.importlib.machinery.SourceFileLoader, 'exec_module', new=load), \
                    patch.object(experiment, 'experiment', side_effect=arms) as run, \
                    patch.object(experiment.signal, 'signal'), patch.object(experiment.signal, 'alarm'), \
                    patch.object(experiment, 'emit') as emit:
                inherited = dict(os.environ)
                status = experiment.main()
                self.assertEqual(dict(os.environ), inherited)
                return status, targets, run.call_count, emit.call_args_list

    def test_regression_inherited_uuid_targets_identity_process_and_quiet(self):
        status, targets, arms, records = self.entry(DEVICE)
        self.assertTrue(targets)
        self.assertEqual({target for _, target in targets}, {DEVICE})
        self.assertEqual({kind for kind, _ in targets}, {'identity', 'process', 'quiet'})
        self.assertEqual((status, arms), (0, 1))
        self.assertTrue(any(r.kwargs.get('query_target') == DEVICE and
                            r.kwargs.get('cuda_visible_devices') == DEVICE for r in records))

    def test_regression_unproven_visibility_never_starts_cohort(self):
        for value in (None, '', '0', '0,1', DEVICE + ',' + INDEX_ZERO, DEVICE + ',',
                      'GPU-742d', 'GPU-' + 'f' * 36, ' ' + DEVICE, 'MIG-' + DEVICE[4:]):
            with self.subTest(visibility=value):
                status, targets, arms, _ = self.entry(value)
                self.assertEqual((status, arms), (1, 0))
                self.assertEqual(targets, [])

    def test_regression_conflicting_identity_never_starts_cohort(self):
        status, targets, arms, _ = self.entry(DEVICE, returned=INDEX_ZERO)
        self.assertEqual((status, arms), (1, 0))
        self.assertEqual(targets, [('identity', DEVICE)])

    def test_regression_exiting_child_is_transient_not_foreign(self):
        with subprocess.Popen([sys.executable, '-c',
                               'import sys; print("ready", flush=True); sys.stdin.buffer.read(1)'],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            self.assertEqual(child.stdout.readline(), 'ready\n')
            with patch.object(experiment.ci_image_run, 'docker_lines', return_value=[json.dumps(facts())]):
                observer = experiment.Observer(Mock(), ENV)

            def nvml(device, deadline):
                if child.poll() is None:
                    child.communicate('x', timeout=5)
                    return [child.pid]
                return []

            def top():
                rows = subprocess.check_output(['ps', '-o', 'pid=,ppid=', '-p',
                                                f'{os.getpid()},{child.pid}'], text=True)
                return {int(pid): (int(parent), []) for pid, parent in
                        (line.split() for line in rows.splitlines())}

            observer.gpu.compute_processes.side_effect = nvml
            with patch.object(observer, 'top', side_effect=top), patch.object(experiment, 'emit') as emit:
                self.assertEqual(observer.sample({'solo': os.getpid()}), set())
                self.assertEqual(emit.call_args.kwargs['transient'], [child.pid])
                self.assertEqual(emit.call_args.kwargs['owned'], {})

    def test_regression_arriving_child_is_uncertain_until_stable(self):
        with subprocess.Popen([sys.executable, '-c',
                               'import sys; print("ready", flush=True); sys.stdin.buffer.read(1)'],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            try:
                self.assertEqual(child.stdout.readline(), 'ready\n')
                with patch.object(experiment.ci_image_run, 'docker_lines', return_value=[json.dumps(facts())]):
                    observer = experiment.Observer(Mock(), ENV)
                observer.gpu.compute_processes.side_effect = [[], [child.pid], [child.pid], [child.pid]]
                rows = {child.pid: (os.getpid(), []), os.getpid(): (os.getppid(), [])}
                with patch.object(observer, 'top', return_value=rows), patch.object(experiment, 'emit') as emit:
                    self.assertEqual(observer.sample({'solo': os.getpid()}), set())
                    self.assertEqual(emit.call_args.kwargs['transient'], [child.pid])
                    self.assertEqual(observer.sample({'solo': os.getpid()}), {'solo'})
                    self.assertEqual(emit.call_args.kwargs['transient'], [])
            finally:
                child.communicate('x', timeout=5)

    def test_regression_blind_solo_timeout_cannot_support_a_conclusion(self):
        original = experiment.blocked
        children = []

        def blocked(command):
            child, token = original(command)
            children.append(child)
            return child, token

        observer = Mock()
        observer.map_child.side_effect = lambda token: (children[-1].pid, os.getpid())
        observer.sample.return_value = set()
        with patch.object(experiment, 'blocked', side_effect=blocked), \
                patch.object(experiment, 'ARM_SECONDS', 0.1), patch.object(experiment, 'emit') as emit:
            with self.assertRaisesRegex(ValueError, 'no owned CUDA-process observation'):
                experiment.experiment([sys.executable, '-c', 'import signal; signal.pause()'],
                                      observer, load_gpu_run(), 1)
            self.assertFalse(any(call.args[0] == 'outcome' for call in emit.call_args_list))
        self.assertTrue(all(child.poll() is not None and child.stdout.closed for child in children))

    def test_regression_blind_solo_exit_cannot_reach_comparison(self):
        original = experiment.blocked
        children = []

        def blocked(command):
            child, token = original(command)
            children.append(child)
            return child, token

        observer = Mock()
        observer.map_child.side_effect = lambda token: (children[-1].pid, os.getpid())
        observer.sample.return_value = set()
        with patch.object(experiment, 'blocked', side_effect=blocked), \
                patch.object(experiment, 'protocol_result', wraps=experiment.protocol_result) as comparison:
            with self.assertRaisesRegex(ValueError, 'no owned CUDA-process observation'):
                experiment.arm_group(('solo_after',), [sys.executable, '-c', 'pass'],
                                     observer, load_gpu_run(), os.getpid(), 1)
            comparison.assert_not_called()
        self.assertTrue(all(child.poll() is not None and child.stdout.closed for child in children))

    def test_host_pid_mapping_and_overlap_use_only_verified_own_container(self):
        top = 'PID PPID COMMAND\n700000 1 init\n700001 700000 driver\n700002 700001 python nonce\n'
        with patch.object(experiment.ci_image_run, 'docker_lines', side_effect=[[json.dumps(facts())], top.splitlines()]) as read:
            observer = experiment.Observer(Mock(), ENV)
            self.assertEqual(observer.map_child('nonce'), (700002, 700001))
            self.assertEqual(read.call_args_list[1].args,
                             ('top', ENV['CUGEO_CI_STEP'], '-eo', 'pid,ppid,args'))
            self.assertEqual(read.call_args_list[1].kwargs, dict(timeout=5))
        observer.gpu.compute_processes.return_value = [700003, 700005]
        with patch.object(observer.metadata, '_read', return_value=top + '700003 700002 cuda\n700004 700001 python\n700005 700004 cuda\n'):
            rows = observer.top()
        with patch.object(observer, 'top', return_value=rows):
            self.assertEqual(observer.sample(dict(left=700002, right=700004)), {'left', 'right'})
            for pids in ([os.getpid()], [999999], [700003, 999999]):
                observer.gpu.compute_processes.return_value = pids
                with self.subTest(pids=pids), self.assertRaisesRegex(ValueError, 'foreign or unmapped'):
                    observer.sample(dict(left=700002, right=700004))

    def test_mismatched_labels_and_denied_access_stop_before_any_arm(self):
        foreign = facts()
        foreign[0]['Config']['Labels']['org.cugeo.ci-job'] = '35'
        for answer in ([json.dumps(foreign)], PermissionError('denied')):
            with patch.object(experiment.ci_image_run, 'docker_lines', side_effect=[answer]) as read, \
                    patch.object(experiment, 'arm_group') as arm:
                with self.assertRaises((ValueError, PermissionError)):
                    experiment.Observer(Mock(), ENV)
                arm.assert_not_called()
                self.assertEqual(read.call_count, 1)
        observer = Mock()
        observer.quiet.side_effect = ValueError('unavailable observation')
        with patch.object(experiment, 'arm_group') as arm, self.assertRaises(ValueError):
            experiment.experiment([], observer, Mock(), 1)
        arm.assert_not_called()

    def test_empty_ambiguous_and_wrong_namespace_process_lists_refuse(self):
        with patch.object(experiment.ci_image_run, 'docker_lines', return_value=[json.dumps(facts())]):
            observer = experiment.Observer(Mock(), ENV)
        for text in ('', 'PID PPID COMMAND\n', 'PID COMMAND\n1 init\n',
                     'PID PPID COMMAND\n1 0 init\n1 0 duplicate\n'):
            with self.subTest(text=text), patch.object(observer.metadata, '_read', return_value=text), self.assertRaises(ValueError):
                observer.top()
        for rows in ({700000: (1, ['init'])},
                     {700000: (1, ['init']), 700002: (700001, ['nonce']), 700003: (700001, ['nonce'])}):
            with patch.object(observer, 'top', return_value=rows), self.assertRaises(ValueError):
                observer.map_child('nonce')
        with patch.object(observer.metadata, '_read', return_value='PID PPID COMMAND\n1 0 init\n'), \
                self.assertRaises(ValueError):
            observer.top()

    def test_nonquiet_gpu_and_incomplete_protocol_outputs_refuse(self):
        with patch.object(experiment.ci_image_run, 'docker_lines', return_value=[json.dumps(facts())]):
            observer = experiment.Observer(Mock(), ENV)
        observer.gpu.utilization.return_value = 6
        observer.gpu.QUIET_UTILIZATION_PERCENT = 5
        with patch.object(observer, 'sample', return_value=set()), self.assertRaises(ValueError):
            observer.quiet()
        for text in ('', '0 areal relation replay protocol checks passed; stored oracle has 1 occurrences\n'):
            with self.assertRaises(ValueError):
                experiment.protocol_result(text, 1)
        start = dict(event='start', check=1, expected_returncode=0)
        end = dict(event='end', check=1, returncode=0)
        def trace(a, b):
            return 'CTEST_FULL_OUTPUT\n'+json.dumps(a)+'\n'+json.dumps(b)+'\n'+ \
                '1 areal relation replay protocol checks passed; stored oracle has 1 occurrences\n'
        self.assertEqual(experiment.protocol_result(trace(start, end), 1), dict(checks=1, occurrences=1))
        with self.assertRaises(ValueError):
            experiment.protocol_result(trace(dict(start, expected_returncode=1), end), 1)
        self.assertEqual(experiment.protocol_result(trace(start, end), 1), dict(checks=1, occurrences=1))

    def test_preflight_denial_and_ctest_retry_start_zero_arms(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            probe = root / 'probe'
            probe.touch()
            fixture = root / 'fixture'
            fixture.mkdir()
            output = io.StringIO()
            with patch.object(sys, 'argv', ['diagnostic', str(probe), str(fixture)]), \
                    patch.object(experiment, 'read', return_value=''), \
                    patch.object(experiment, 'Observer', side_effect=PermissionError('denied')) as observer, \
                    patch.object(experiment, 'experiment') as arms, \
                    patch.object(experiment.signal, 'signal'), patch.object(experiment.signal, 'alarm'), \
                    patch('sys.stdout', output):
                self.assertEqual(experiment.main(), 1)
                self.assertEqual(experiment.main(), 1)
                observer.assert_called_once()
                arms.assert_not_called()
            self.assertEqual(output.getvalue().splitlines()[0], 'CTEST_FULL_OUTPUT')
            self.assertTrue((root / 'relate-concurrency-attempt.json').is_file())

    def test_real_host_timeout_and_missing_overlap_cleanup_children(self):
        gpu = load_gpu_run()
        original = experiment.blocked
        children = []

        def blocked(command):
            child, token = original(command)
            children.append(child)
            return child, token

        observer = Mock()
        observer.map_child.side_effect = lambda token: (children[-1].pid, 900000)
        observer.sample.return_value = {'solo'}
        with patch.object(experiment, 'blocked', side_effect=blocked):
            with patch.object(experiment, 'ARM_SECONDS', 0.1):
                statuses = experiment.arm_group(('solo',), [sys.executable, '-c', 'import time; time.sleep(30)'],
                                                observer, gpu, 900000, 1)
            self.assertEqual(statuses, {'solo': 124})
            observer.sample.return_value = set()
            with self.assertRaisesRegex(ValueError, 'no observed CUDA-process overlap'):
                experiment.arm_group(('left', 'right'), [sys.executable, '-c', 'pass'],
                                     observer, gpu, 900000, 1)
            observer.sample.return_value = {'solo'}
            with self.assertRaisesRegex(ValueError, 'failed with status 7'):
                experiment.arm_group(('solo',), [sys.executable, '-c', 'import sys; sys.exit(7)'],
                                     observer, gpu, 900000, 1)
            observer.sample.side_effect = ValueError('observation denied')
            with self.assertRaisesRegex(ValueError, 'observation denied'):
                experiment.arm_group(('solo',), [sys.executable, '-c', 'import time; time.sleep(30)'],
                                     observer, gpu, 900000, 1)
        self.assertTrue(all(child.poll() is not None and child.stdout.closed for child in children))

    def test_single_attempt_arm_bound_and_reading_rules(self):
        observer = Mock()
        observer.map_child.return_value = (700002, 700001)
        for responses, expected, count in (
                ([{'solo_before': 124}], 1, 1),
                ([{'solo_before': 0}, {'pair_left': 124, 'pair_right': 0}, {'solo_after': 0}], 1, 3),
                ([{'solo_before': 0}, {'pair_left': 0, 'pair_right': 0}, {'solo_after': 0}], 0, 3)):
            with patch.object(experiment, 'arm_group', side_effect=responses) as arm:
                self.assertEqual(experiment.experiment([], observer, Mock(), 1), expected)
                self.assertEqual(arm.call_count, count)
                self.assertLessEqual(sum(len(call.args[0]) for call in arm.call_args_list), 4)


if __name__ == '__main__':
    unittest.main()
