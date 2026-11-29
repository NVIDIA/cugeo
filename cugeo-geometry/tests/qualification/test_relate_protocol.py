# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relation protocol diagnostics identify blocked children and retain status failures."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest

STUDY = Path(__file__).resolve().parents[2] / 'backends/cuda/benchmarks/coverage-study'


class RelateProtocolTraceTests(unittest.TestCase):
    def test_blocked_child_has_flushed_argv_and_wrong_status_still_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observed = root / 'argv.json'
            child = root / 'probe with "quotes"'
            release = root / 'release'
            child.write_text(f'''#!{sys.executable}
import json,time
from pathlib import Path
import sys
Path({str(observed)!r}).write_text(json.dumps(sys.stdin.readline().rstrip('\\n').split('\\t')))
while not Path({str(release)!r}).exists(): time.sleep(0.01)
sys.stdout.write('23\\towned raw result\\n'); sys.stdout.flush()
sys.stdin.read()
''')
            child.chmod(0o755)
            driver = '''import runpy, sys
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
except AssertionError as error:
    print(error.args[0], file=sys.stderr)
    sys.exit(42)
'''
            command = [sys.executable, '-c', driver, str(STUDY / 'relate_checks.py'), str(child),
                       str(STUDY / 'relate-fixture')]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) as protocol:
                try:
                    prefix = ''
                    while prefix.count('\n') < 2:
                        ready, _, _ = select.select([protocol.stdout], [], [], 10)
                        self.assertTrue(ready, 'missing flushed marker/start while child blocks')
                        chunk = os.read(protocol.stdout.fileno(), 65536)
                        self.assertTrue(chunk, 'protocol exited before marker/start')
                        prefix += chunk.decode()
                    marker, start_line = prefix.splitlines()
                    self.assertEqual(marker, 'CTEST_FULL_OUTPUT')
                    start = json.loads(start_line)
                    self.assertIsNone(protocol.poll())
                    self.assertEqual(start['event'], 'start')
                    self.assertEqual(start['phase'], 'probe')
                    self.assertEqual(start['expected_returncode'], 0)
                    release.touch()
                    output, errors = protocol.communicate(timeout=10)
                finally:
                    if protocol.poll() is None:
                        protocol.kill()
                        protocol.communicate()
            self.assertEqual(start['argv'][1:], json.loads(observed.read_text()))
            end = json.loads(output)
            self.assertEqual((end['event'], end['phase'], end['check']),
                             ('end', 'probe', start['check']))
            self.assertEqual(end['returncode'], 23)
            self.assertIsInstance(end['elapsed_s'], float)
            self.assertEqual(protocol.returncode, 42, errors)
            self.assertIn('owned raw result', errors)


def load_protocol():
    spec = importlib.util.spec_from_file_location('relate_checks', STUDY / 'relate_checks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ServeProtocolTests(unittest.TestCase):
    """The protocol accepts a probe's `--serve` replies and exit only when they are exactly framed and clean."""

    def fake(self, root, exit_status=0):
        """A probe that answers each request with its JSON string argument, exits at EOF or after an unterminated reply."""
        path = root / 'probe'
        path.write_text(f'''#!{sys.executable}
import json,sys
for line in sys.stdin:
    reply=json.loads(line.rstrip('\\n'))
    sys.stdout.write(reply)
    sys.stdout.flush()
    if not reply.endswith('\\n'): break
sys.exit({exit_status})
''')
        path.chmod(0o755)
        return path

    def test_exact_replies_and_clean_exit_are_accepted(self):
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            with protocol.Probe(self.fake(Path(temporary))) as probe:
                for code, text in ((0, 'gpu=x relation_pairs=1'), (1, ''), (2, '')):
                    result = probe.run([json.dumps(f'{code}\t{text}\n')])
                    self.assertEqual((result.returncode, result.stdout), (code, text + '\n' if text else ''))

    def test_shared_request_helper_reuses_child_across_expected_error(self):
        # backends/cuda/benchmarks/coverage-study/README.md: all checks share one process.
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            child = Path(temporary) / 'probe'
            child.write_text(f'''#!{sys.executable}
import json,os,signal,sys
signal.alarm(10)
for request,line in enumerate(sys.stdin,1):
    print(f'{{int(line)}}\t{{json.dumps([os.getpid(),request])}}',flush=True)
''')
            child.chmod(0o755)
            probe = protocol.Probe(child)
            observed = []
            statuses = (0, 2, 0)
            try:
                with probe, contextlib.redirect_stdout(io.StringIO()):
                    for check, status in enumerate(statuses, 1):
                        result = protocol.run_probe([str(child), str(status)], status, check, probe)
                        observed.append((result.returncode, *json.loads(result.stdout)))
            finally:
                if probe.process.poll() is None:
                    probe.process.kill()
                probe.process.wait(timeout=5)
            self.assertEqual(observed, [(status, probe.process.pid, request)
                                        for request, status in enumerate(statuses, 1)])

    def test_malformed_replies_are_rejected_including_error_statuses(self):
        protocol = load_protocol()
        for reply in ('1\n', '1', '0', '1 text\n', 'x\ttext\n', '\ttext\n', '-1\ttext\n', '1\ttext'):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as temporary:
                with protocol.Probe(self.fake(Path(temporary))) as probe:
                    with self.assertRaises(AssertionError), contextlib.redirect_stdout(io.StringIO()):
                        protocol.run_probe(['probe', json.dumps(reply)], 1, 1, probe)

    def test_output_after_the_last_reply_is_rejected_at_exit(self):
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(AssertionError):
                with protocol.Probe(self.fake(Path(temporary))) as probe:
                    probe.run([json.dumps('1\ta\nstray\n')])

    def test_nonzero_exit_after_valid_replies_is_rejected(self):
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(AssertionError):
                with protocol.Probe(self.fake(Path(temporary), exit_status=7)) as probe:
                    probe.run([json.dumps('0\tok\n')])

    def test_exit_check_does_not_replace_a_pending_error(self):
        protocol = load_protocol()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(KeyError):
                with protocol.Probe(self.fake(Path(temporary), exit_status=7)):
                    raise KeyError('pending')


if __name__ == '__main__':
    unittest.main()
