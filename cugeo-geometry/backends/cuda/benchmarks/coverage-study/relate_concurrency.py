# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand solo/pair/solo relation protocol experiment; no retries or acceptance claim.

Arguments are the built probe and stored relation fixture. Requires existing GPU admission and the
CI step's Docker socket, name and exact pipeline/job labels. Docker top supplies host PID ancestry.
A single full inherited CUDA_VISIBLE_DEVICES UUID selects every identity/process/quiet query without
changing visibility. Missing or ambiguous assignment and conflicting returned identity fail closed.
A blocked nonce child maps this process into that namespace before any protocol starts. Unavailable
mapping, foreign CUDA processes, failed quiet checks or unobserved pair overlap invalidate the run.
Two NVML reads bracket the Docker snapshot; only persistent PIDs receive ownership attribution.
Transient PIDs remain uncertain in the log, not evidence of ownership or absolute isolation. Every
arm needs an attributable persistent PID before its status can support a comparison.
Every protocol retains its 60-second cap and complete stdout/stderr. JSON records go to CTest's log.
An exclusive-create receipt beside the probe prevents a CTest timeout retry from starting more arms.
"""
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import time
import uuid

STUDY = Path(__file__).resolve().parent
GPU_RUN = STUDY.parents[3] / 'tools/gpu_run'
ARM_SECONDS = 60
sys.path.insert(0, str(STUDY.parents[4] / 'tools'))
import ci_image_run

GATE = 'import os,sys; sys.stdin.buffer.read(1); os.execvp(sys.argv[2],sys.argv[2:])'


def emit(event, **fields):
    print(json.dumps(dict(event=event, monotonic_s=time.monotonic(), **fields)), flush=True)


def read(command):
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=5).stdout


def assigned_device(env):
    """The single full inherited GPU UUID, unchanged; other visibility forms raise ValueError."""
    value = env.get('CUDA_VISIBLE_DEVICES', '')
    if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', value):
        raise ValueError('CUDA_VISIBLE_DEVICES must name one full GPU UUID')
    return value


def ancestor(pid, root, rows):
    seen = set()
    while pid in rows and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        pid = rows[pid][0]
    return False


class Observer:
    def __init__(self, gpu, env, bound=None):
        self.gpu = gpu
        self.device_uuid = assigned_device(env)
        emit('device_assignment', cuda_visible_devices=env['CUDA_VISIBLE_DEVICES'],
             cuda_device_order=env.get('CUDA_DEVICE_ORDER'), query_target=self.device_uuid)
        self.metadata = ci_image_run.StepMetadata(env, bound=bound)
        emit('container', **self.metadata.facts)

    def verify_device(self, device_uuid):
        if device_uuid.lower() != self.device_uuid.lower():
            raise ValueError('queried GPU UUID conflicts with inherited CUDA_VISIBLE_DEVICES')

    def top(self):
        return self.metadata.processes()

    def map_child(self, token):
        rows = self.top()
        matches = [pid for pid, (_, argv) in rows.items() if token in argv]
        if len(matches) != 1:
            raise ValueError('blocked nonce child has no unique host PID')
        return matches[0], rows[matches[0]][0]

    def sample(self, roots):
        before = set(self.gpu.compute_processes(self.device_uuid, time.monotonic() + 5))
        rows = self.top()
        after = set(self.gpu.compute_processes(self.device_uuid, time.monotonic() + 5))
        owned, unmapped = {}, []
        for pid in sorted(before & after):
            arms = [name for name, root in roots.items() if ancestor(pid, root, rows)]
            if len(arms) != 1:
                unmapped.append(pid)
            else:
                owned[pid] = arms[0]
        emit('cuda_processes', query_target=self.device_uuid, nvml_before=sorted(before), nvml_after=sorted(after),
             transient=sorted(before ^ after), unmapped=unmapped, owned=owned)
        if unmapped:
            raise ValueError(f'persistent foreign or unmapped CUDA host PIDs {unmapped}')
        return set(owned.values())

    def quiet(self):
        self.sample({})
        utilization = self.gpu.utilization(self.device_uuid, time.monotonic() + 5)
        if utilization > self.gpu.QUIET_UTILIZATION_PERCENT:
            raise ValueError('GPU is not quiet')
        emit('quiet', query_target=self.device_uuid, utilization_percent=utilization)


def blocked(command):
    token = uuid.uuid4().hex
    child = subprocess.Popen([sys.executable, '-c', GATE, token, *command], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    return child, token


def protocol_result(text, occurrences):
    records = [json.loads(line) for line in text.splitlines() if line.startswith('{"event":')]
    starts = [r for r in records if r['event'] == 'start']
    ends = [r for r in records if r['event'] == 'end']
    summary = re.findall(r'^(\d+) areal relation replay protocol checks passed; stored oracle has (\d+) occurrences$',
                         text, re.M)
    if len(summary) != 1 or tuple(map(int, summary[0])) != (len(ends), occurrences) or not ends:
        raise ValueError('missing or incomplete protocol comparison summary')
    if len(starts) != len(ends) or any((a['check'], a['expected_returncode']) != (b['check'], b['returncode'])
                                       for a, b in zip(starts, ends)):
        raise ValueError('incomplete probe phases or unexpected return status')
    return dict(checks=len(ends), occurrences=occurrences)


def arm_group(names, command, observer, gpu, host_parent, occurrences):
    children, roots, statuses, output = {}, {}, {}, {}
    selector = selectors.DefaultSelector()
    overlap = False
    observed = set()
    try:
        for name in names:
            child, token = blocked(['timeout', '--kill-after=5s', str(ARM_SECONDS), *command])
            children[name] = (child, gpu.Guard(child.pid, 5))
            host, parent = observer.map_child(token)
            if parent != host_parent:
                raise ValueError('protocol launcher host ancestry differs')
            roots[name] = host
            output[name] = bytearray()
            selector.register(child.stdout, selectors.EVENT_READ, name)
            emit('mapped', arm=name, local_pid=child.pid, host_pid=host, host_parent=parent)
        begin = time.monotonic()
        for name, (child, _) in children.items():
            emit('arm_start', arm=name, argv=command, deadline_s=begin + ARM_SECONDS)
            child.stdin.write(b'x')
            child.stdin.close()
        next_sample = begin
        while selector.get_map() or len(statuses) < len(children):
            for key, _ in selector.select(0.05):
                chunk = os.read(key.fileobj.fileno(), 65536)
                if chunk:
                    output[key.data].extend(chunk)
                    emit('output', arm=key.data, text=chunk.decode(errors='replace'))
                else:
                    selector.unregister(key.fileobj)
            now = time.monotonic()
            if now >= next_sample:
                sampled = observer.sample(roots)
                observed.update(sampled)
                overlap |= len(sampled) == len(names)
                next_sample = now + 1
            for name, (child, _) in children.items():
                if name not in statuses:
                    status = child.poll()
                    if status is not None:
                        statuses[name] = status
                        emit('arm_end', arm=name, returncode=status, elapsed_s=time.monotonic() - begin)
        if len(names) == 2 and not overlap:
            raise ValueError('no observed CUDA-process overlap between concurrent arms')
        if missing := set(names) - observed:
            raise ValueError(f'no owned CUDA-process observation for arms {sorted(missing)}')
        for name, status in statuses.items():
            if status == 0:
                emit('comparison', arm=name, **protocol_result(output[name].decode(), occurrences))
            elif status != 124:
                raise ValueError(f'protocol {name} failed with status {status}; comparison invalid')
        return statuses
    finally:
        selector.close()
        for child, guard in children.values():
            gpu.end_group(child.pid, child, 5)
            guard.release()
            child.wait()
            child.stdout.close()
            if not child.stdin.closed:
                child.stdin.close()


def experiment(command, observer, gpu, occurrences):
    observer.quiet()
    marker, token = blocked([sys.executable, '-c', 'pass'])
    try:
        host, parent = observer.map_child(token)
        emit('namespace_mapping', local_child=marker.pid, local_parent=os.getpid(), host_child=host,
             host_parent=parent)
    finally:
        marker.communicate(b'x', timeout=5)
    result = {}
    for names in (('solo_before',), ('pair_left', 'pair_right'), ('solo_after',)):
        observer.quiet()
        statuses = arm_group(names, command, observer, gpu, parent, occurrences)
        result.update(statuses)
        if len(names) == 1 and any(statuses.values()):
            emit('outcome', interpretation='solo failure: sharing unnecessary', statuses=result)
            return 1
    failed = any(result.values())
    emit('outcome', interpretation='concurrent-only timeout: controlled condition, historical sharing unknown'
         if failed else 'all pass: no cause identified; stop repetitions', statuses=result)
    return int(failed)


def main():
    print('CTEST_FULL_OUTPUT', flush=True)
    def interrupted(signum, frame):
        raise RuntimeError(f'diagnostic interrupted by signal {signum}')
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(signum, interrupted)
    signal.alarm(220)
    try:
        loader = importlib.machinery.SourceFileLoader('relate_gpu_run', str(GPU_RUN))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        gpu = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gpu
        loader.exec_module(gpu)
        read([sys.executable, str(GPU_RUN), '--held'])
        read(['timeout', '--version'])
        probe, fixture = (Path(p).resolve(strict=True) for p in sys.argv[1:])
        with (probe.parent / 'relate-concurrency-attempt.json').open('x') as receipt:
            json.dump(dict(pipeline=os.environ.get('CUGEO_CI_PIPELINE'), job=os.environ.get('CUGEO_CI_JOB'),
                           commit=os.environ.get('CUGEO_CI_COMMIT'), monotonic_s=time.monotonic()), receipt)
        observer = Observer(gpu, os.environ)
        identity = gpu.nvidia_smi(observer.device_uuid, '--query-gpu=uuid,name,compute_cap', time.monotonic() + 5)
        if len(identity) != 1:
            raise ValueError('missing identity of assigned GPU')
        device_uuid, name, capability = (field.strip() for field in identity[0].split(','))
        observer.verify_device(device_uuid)
        if capability != '8.6':
            raise ValueError('experiment requires the admitted SM86 GPU UUID')
        emit('device', uuid=device_uuid, query_target=observer.device_uuid, name=name, compute_capability=capability)
        command = [sys.executable, str(STUDY / 'relate_checks.py'), str(probe), str(fixture)]
        occurrences = len((fixture / 'pairs.tsv').read_text().splitlines())
        return experiment(command, observer, gpu, occurrences)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        emit('invalid', reason=str(error))
        return 1
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    sys.exit(main())
