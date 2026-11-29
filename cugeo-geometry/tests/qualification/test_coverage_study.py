# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity guards for the stored coverage and supplied-pair oracles and their inputs."""
import importlib.util
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'backends/cuda/benchmarks/coverage-study'
spec = importlib.util.spec_from_file_location('coverage_study', STUDY / 'fixture_inputs.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class NativeProgressTests(unittest.TestCase):
    def test_native_progress_is_visible_before_the_protocol_child_exits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ready = root / 'ready'
            probe = root / 'probe'
            marker = json.dumps(dict(event='native_begin', phase='modeled_wait', call='barrier')) + '\n'
            release = root / 'release'
            probe.write_text(f'''#!{sys.executable}
import os,sys,time
from pathlib import Path
sys.stderr.write({marker!r}); sys.stderr.flush()
sys.stdin.readline()
Path({str(ready)!r}).write_text(str(os.getpid()))
while not Path({str(release)!r}).exists(): time.sleep(0.01)
sys.stdout.write('7\\traw native result\\n'); sys.stdout.flush()
sys.stdin.read()
''')
            probe.chmod(0o755)
            outer = subprocess.Popen([sys.executable, str(STUDY / 'relate_checks.py'),
                                      str(probe), str(STUDY / 'relate-fixture')],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                deadline = time.monotonic() + 10
                while not ready.exists():
                    self.assertIsNone(outer.poll())
                    if time.monotonic() >= deadline:
                        self.fail('modeled child did not reach its release barrier')
                    time.sleep(0.01)
                self.assertIsNone(outer.poll())
                self.assertTrue(select.select([outer.stdout], [], [], 0)[0])
                full, first = os.read(outer.stdout.fileno(), 65536).decode().split('\n', 1)
                self.assertEqual(full, 'CTEST_FULL_OUTPUT')
                self.assertEqual(json.loads(first)['event'], 'start')
                self.assertTrue(select.select([outer.stderr], [], [], 0)[0],
                                'child flushed its marker before the barrier but protocol withheld it')
                self.assertEqual(outer.stderr.readline(), marker)
                self.assertIsNone(outer.poll())
            finally:
                try:
                    release.touch()
                    stdout, stderr = outer.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(outer.pid, signal.SIGKILL)
                    outer.communicate(timeout=5)
                    raise
            self.assertEqual(outer.returncode, 1)
            records = [json.loads(line) for line in (first + stdout).splitlines()]
            self.assertEqual([(r['event'], r['check']) for r in records], [('start', 1), ('end', 1)])
            self.assertEqual(records[0]['expected_returncode'], 0)
            self.assertEqual(records[1]['returncode'], 7)
            self.assertIn('raw native result', stderr)

    def test_native_status_stdout_and_inherited_environment_remain_exact(self):
        spec = importlib.util.spec_from_file_location('relate_protocol', STUDY / 'relate_checks.py')
        protocol = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(protocol)
        env = dict(CUDA_VISIBLE_DEVICES='GPU-348b7766-c2b5-4c5c-8bb6-22c5e9823322',
                   CUDA_DEVICE_ORDER='PCI_BUS_ID', RELATE_TEST_INHERITED='retained')
        code = f'''import os,sys
for key,value in {env!r}.items(): assert os.environ[key]==value
assert os.environ['CUGEO_RELATE_TRACE']=='1'
sys.stdout.write('unmodified result\\n')
sys.exit(int(sys.argv[1]))
'''
        with patch.dict(os.environ, env):
            original = dict(os.environ)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                for status in (0, 7):
                    result = protocol.run_probe([sys.executable, '-c', code, str(status)], status, 1)
                    self.assertEqual((result.returncode, result.stdout), (status, 'unmodified result\n'))
                with self.assertRaises(AssertionError):
                    protocol.run_probe([sys.executable, '-c', code, '7'], 0, 1)
                result = protocol.run_probe([sys.executable, '-c', code, '7'], 7, 1)
                self.assertEqual((result.returncode, result.stdout), (7, 'unmodified result\n'))
            self.assertEqual(dict(os.environ), original)


class StoredCoverageOracleTests(unittest.TestCase):
    def test_stored_coverage_oracle_matches_its_inputs(self):
        study.check_smoke(STUDY / 'fixtures')

    def test_stored_replay_oracle_matches_its_inputs(self):
        study.check_replay(STUDY / 'replay-fixture')

    def test_stored_relate_oracle_matches_its_inputs(self):
        study.check_relate(STUDY / 'relate-fixture')

    def test_relate_oracle_rejects_changed_or_missing_inputs_and_answers(self):
        with tempfile.TemporaryDirectory() as name:
            fixture = Path(name) / 'relate-fixture'
            shutil.copytree(STUDY / 'relate-fixture', fixture)
            for path in fixture.iterdir():
                original = path.read_bytes()
                changed_file = original + b'\n'
                if path.name == 'manifest.json':
                    manifest = json.loads(original)
                    manifest['kind'] = 'other'
                    changed_file = json.dumps(manifest).encode()
                for changed in (changed_file, None):
                    if changed is None:
                        path.unlink()
                    else:
                        path.write_bytes(changed)
                    with self.subTest(file=path.name, missing=changed is None), self.assertRaises((ValueError, OSError)):
                        study.check_relate(fixture)
                    path.write_bytes(original)

    def test_relation_generation_allows_source_drift_but_evidence_rejects_it(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            sdk = STUDY.parents[1]
            source, build = root / 'sdk', root / 'build'
            generator = (STUDY / 'relate_instrument.cmake').read_text()
            paths = re.findall(r'"((?:src|include|benchmarks)/[^"]+)"', generator)
            self.assertTrue(paths)
            paths += ['src/fragments/point_region_group.cuh',
                      'benchmarks/coverage-study/instrument.cmake',
                      'benchmarks/coverage-study/relate_instrument.cmake']
            for relative in dict.fromkeys(paths):
                target = source / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sdk / relative, target)
            (source / 'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.28)\nproject(relate_metadata NONE)\n'
                'include(benchmarks/coverage-study/instrument.cmake)\n'
                'include(benchmarks/coverage-study/relate_instrument.cmake)\n')

            def configure(code):
                result = subprocess.run(['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja'],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode == 0, code == 0, result.stdout + result.stderr)
                if code == 0:
                    digest = hashlib.sha256((build / 'relate-source-sha256.txt').read_bytes()).hexdigest()
                    emitted = (build / 'relate_source_identity.h').read_text()
                    self.assertEqual(re.search(r'"([a-f0-9]{64})"', emitted).group(1), digest)
                return result.stderr

            configure(0)
            identity = build / 'relate-source-sha256.txt'
            baseline = identity.read_bytes()
            receipt = root / 'receipt.json'
            receipt.write_text(json.dumps({'source_sha256': hashlib.sha256(baseline).hexdigest()}))

            def evidence(code):
                result = subprocess.run([sys.executable, str(STUDY / 'fixture_inputs.py'), '--check-relate-source',
                                         str(identity), '--source-receipt', str(receipt)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)

            generated = [*build.glob('*.cuh'), build / 'relate_source_identity.h', identity]
            self.assertTrue(generated)
            historical = (1_000_000_000, 1_000_000_000)
            for path in generated:
                os.utime(path, ns=historical)
            stable = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in generated}
            configure(0)
            for path in generated:
                with self.subTest(unchanged_output=path.name):
                    self.assertEqual(path.read_bytes(), stable[path][0])
                    self.assertEqual(path.stat().st_mtime_ns, stable[path][1])
            for path in generated:
                expected = path.read_bytes()
                path.unlink()
                configure(0)
                self.assertEqual(path.read_bytes(), expected)
            changed = source / 'src/geometry/region_relate.cuh'
            original_changed = changed.read_bytes()
            observed = build / 'observed_region_relate.cuh'
            os.utime(observed, ns=historical)
            old_output = observed.read_bytes(), observed.stat().st_mtime_ns
            changed.write_bytes(original_changed + b'\n')
            configure(0)
            self.assertNotEqual(observed.read_bytes(), old_output[0])
            self.assertNotEqual(observed.stat().st_mtime_ns, old_output[1])
            self.assertNotEqual(identity.read_bytes(), baseline)
            evidence(1)
            changed.write_bytes(original_changed)
            configure(0)
            self.assertEqual(observed.read_bytes(), old_output[0])
            self.assertEqual(identity.read_bytes(), baseline)
            evidence(0)
            header = source / 'include/cugeo/geometry/cuda/api.h'
            original = header.read_bytes()
            header.write_bytes(original + b'\n')
            configure(0)
            self.assertNotEqual(identity.read_bytes(), baseline)

            evidence(1)
            header.write_bytes(original)
            configure(0)
            self.assertEqual(identity.read_bytes(), baseline)
            evidence(0)
            for relative in ('src/runtime/runtime.h', 'benchmarks/coverage-study/relate_work.cuh'):
                changed = source / relative
                contents = changed.read_bytes()
                changed.write_bytes(contents + b'\n')
                configure(0)
                self.assertNotEqual(identity.read_bytes(), baseline)
                evidence(1)
                changed.write_bytes(contents)
                configure(0)
                self.assertEqual(identity.read_bytes(), baseline)
            header.unlink()
            configure(1)
            header.write_bytes(original)
            anchor = source / 'src/geometry/region_relate.cuh'
            original_anchor = anchor.read_text()
            for replacement in ('const bool missing_crosses_ray =', ''):
                anchor.write_text(original_anchor.replace('const bool crosses_ray =', replacement, 1))
                self.assertIn('instrumentation point missing', configure(1))
            anchor.write_text(original_anchor)
            configure(0)
            self.assertEqual(identity.read_bytes(), baseline)
            evidence(0)
            for data in ('{}', '{"source_sha256":"invalid"}', '{'):
                receipt.write_text(data)
                evidence(1)
            receipt.unlink()
            evidence(1)
            receipt.write_text(json.dumps({'source_sha256': hashlib.sha256(baseline).hexdigest()}))
            for payload in (b'', b'unrecognized inventory\n', baseline + baseline):
                identity.write_bytes(payload)
                evidence(1)
            identity.unlink()
            evidence(1)
            configure(0)
            evidence(0)

    def test_stored_point_oracle_matches_its_inputs(self):
        study.check_point(STUDY / 'point-fixture')

    def test_point_oracle_rejects_changed_or_missing_source_roles_inputs_and_answers(self):
        with tempfile.TemporaryDirectory() as name:
            fixture = Path(name) / 'point-fixture'
            shutil.copytree(STUDY / 'point-fixture', fixture)
            study.check_point(fixture)
            for filename in ('rows.tsv', 'oracle.tsv', 'locations.tsv', 'capture.sql', 'manifest.json'):
                path = fixture / filename
                original = path.read_bytes()
                changed_file = original+b'\n'
                if filename=='manifest.json':
                    manifest = json.loads(original)
                    manifest['point_rows'] += 1
                    changed_file = json.dumps(manifest).encode()
                for changed in (changed_file, None):
                    if changed is None:
                        path.unlink()
                    else:
                        path.write_bytes(changed)
                    with self.subTest(file=filename, missing=changed is None), self.assertRaises((ValueError, OSError)):
                        study.check_point(fixture)
                    path.write_bytes(original)

    def test_replay_oracle_rejects_changed_or_missing_inputs_and_answers(self):
        with tempfile.TemporaryDirectory() as name:
            fixture = Path(name) / 'replay-fixture'
            shutil.copytree(STUDY / 'replay-fixture', fixture)
            for filename in ('rows.tsv', 'pairs.tsv', 'oracle.tsv', 'capture.sql'):
                path = fixture / filename
                original = path.read_bytes()
                for changed in (original + b'\n', None):
                    if changed is None:
                        path.unlink()
                    else:
                        path.write_bytes(changed)
                    with self.subTest(file=filename, missing=changed is None), self.assertRaises((ValueError, OSError)):
                        study.check_replay(fixture)
                    path.write_bytes(original)
