# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand owned-context PID characterization; argv names only the CTest build directory.

One nonce-mapped child creates one driver context and launches no application kernels or protocols.
The shared observer resolves one full inherited CUDA_VISIBLE_DEVICES UUID without changing visibility;
identity/process queries use it, and the child's visible CUDA ordinal 0 must report the same UUID.
Six NVML process reads bracket three own-container snapshots, with one mapping snapshot and one
label-checked inspection. The overall limit is 30s including cleanup; the context child is killed
after 5s if it has not exited. Missing/ambiguous evidence fails, with raw records retained.
A unique lifecycle correlation characterizes only this child. It neither establishes foreign-process
visibility nor excludes numeric PID collisions; comparison is never authorized and no cohort follows.
The child has combined stdout/stderr, logged as such. A receipt prevents automatic CTest retries.
"""
import csv
import ctypes
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import threading
import time
import uuid

import relate_concurrency as cohort

emit = cohort.emit
CONTEXT_SECONDS = 5


class Budget:
    def __init__(self):
        self.deadline = time.monotonic() + 30
        self.io_deadline = self.deadline - 4
        self.counts = dict(inspect=0, top=0, nvml=0)

    def left(self):
        left = min(self.io_deadline, self.deadline - 4) - time.monotonic()
        if left <= 0:
            raise TimeoutError('characterization observation budget exhausted')
        return left

    def _reserve(self, kind):
        timeout = min(1, self.left())
        if kind in self.counts:
            if self.counts[kind] >= dict(inspect=1, top=4, nvml=6)[kind]:
                raise ValueError(f'{kind} observation count exhausted')
            self.counts[kind] += 1
        return timeout

    def bound(self, kind):
        if kind not in ('inspect', 'top'):
            raise ValueError('unknown own-step metadata budget kind')
        return self._reserve(kind)

    def read(self, command):
        kind = 'nvml' if any(s.startswith('--query-compute-apps=') for s in command) else None
        timeout = self._reserve(kind)
        begin = time.monotonic()
        try:
            result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as error:
            def text(value):
                return value.decode(errors='replace') if isinstance(value, bytes) else value
            emit('query_failure', argv=command, begin_s=begin, end_s=time.monotonic(), reason=str(error),
                 stdout=text(getattr(error, 'stdout', None)), stderr=text(getattr(error, 'stderr', None)))
            raise
        emit('query', argv=command, begin_s=begin, end_s=time.monotonic(), returncode=result.returncode,
             stdout=result.stdout, stderr=result.stderr)
        if result.returncode:
            raise ValueError(f'characterization command failed: {command[0]} status {result.returncode}')
        return result.stdout


def identity(pid):
    root = Path('/proc') / str(pid)
    stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    status = (root / 'status').read_text().splitlines()
    nspid = next((list(map(int, line.split()[1:])) for line in status if line.startswith('NSpid:')), None)
    return dict(pid=pid, ppid=int(stat[1]), start_ticks=int(stat[19]),
                pid_namespace=os.readlink(root / 'ns/pid'), nspid=nspid)


def create_context(expected_uuid):
    driver = ctypes.CDLL('libcuda.so.1')

    def call(name, types, *args):
        function = getattr(driver, name)
        function.argtypes, function.restype = types, ctypes.c_int
        status = function(*args)
        if status:
            raise ValueError(f'{name} status {status}')

    device, context = ctypes.c_int(), ctypes.c_void_p()
    raw_uuid = (ctypes.c_ubyte * 16)()
    call('cuInit', [ctypes.c_uint], 0)
    call('cuDeviceGet', [ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.byref(device), 0)
    call('cuDeviceGetUuid', [ctypes.c_void_p, ctypes.c_int], ctypes.byref(raw_uuid), device)
    actual = 'GPU-' + str(uuid.UUID(bytes=bytes(raw_uuid)))
    if actual.lower() != expected_uuid.lower():
        raise ValueError('visible CUDA device UUID differs from inherited assignment')
    call('cuCtxCreate_v2', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int],
         ctypes.byref(context), 0, device)
    return driver, context, actual


def destroy_context(driver, context):
    driver.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    driver.cuCtxDestroy_v2.restype = ctypes.c_int
    status = driver.cuCtxDestroy_v2(context)
    if status:
        raise ValueError(f'cuCtxDestroy_v2 status {status}')


def context_child(expected_uuid):
    try:
        driver, context, actual = create_context(expected_uuid)
        try:
            emit('context_ready', identity=identity(os.getpid()), uuid=actual)
            if not select.select([sys.stdin.buffer], [], [], CONTEXT_SECONDS)[0] or \
                    sys.stdin.buffer.read(1) != b'x':
                raise TimeoutError('owned context release acknowledgement unavailable')
        finally:
            destroy_context(driver, context)
        emit('context_released')
    except (OSError, ValueError, TimeoutError) as error:
        emit('context_error', reason=str(error))
        raise SystemExit(1)


class Channel:
    def __init__(self, child, budget):
        self.child, self.budget, self.buffer = child, budget, b''

    def event(self, expected):
        while b'\n' not in self.buffer:
            if not select.select([self.child.stdout], [], [], self.budget.left())[0]:
                raise TimeoutError('owned child acknowledgement deadline')
            chunk = os.read(self.child.stdout.fileno(), 65536)
            if not chunk:
                raise ValueError('owned child exited before acknowledgement')
            emit('child_output', combined=chunk.decode(errors='replace'))
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b'\n', 1)
        record = json.loads(line)
        if record.get('event') != expected:
            raise ValueError(f'expected owned child {expected}')
        return record


def process_records(text, device_uuid):
    if text.strip() == 'No running processes found':
        return []
    records = []
    for row in csv.reader(text.splitlines()):
        if len(row) != 3 or not row[0].strip().isdigit() or not row[1].strip() or \
                row[2].strip() != device_uuid or int(row[0]) <= 0:
            raise ValueError('malformed NVML process record')
        records.append(dict(pid=int(row[0]), name=row[1].strip(), gpu_uuid=row[2].strip()))
    return records


def snapshot(phase, observer, budget, device_uuid, child, local, host, parent):
    command = ['nvidia-smi', '--query-compute-apps=pid,process_name,gpu_uuid',
               '--format=csv,noheader,nounits', '-i', observer.device_uuid]
    before = process_records(budget.read(command), device_uuid)
    rows = observer.top()
    after = process_records(budget.read(command), device_uuid)
    record = dict(phase=phase, before=before, after=after, container_processes=rows)
    emit('namespace_sample', **record)
    if phase == 'after_exit':
        if child.poll() is None or host in rows:
            raise ValueError('owned child exit mapping unavailable')
    elif child.poll() is not None or identity(child.pid) != local or rows.get(host, (None,))[0] != parent:
        raise ValueError('owned child identity or mapping changed')
    return record


def characterize(samples, local, host):
    before, held, after = samples
    if any(before[k] or after[k] for k in ('before', 'after')):
        raise ValueError('baseline, exited or transient processes leave scope ambiguous')
    if len(held['before']) != 1 or held['before'] != held['after']:
        raise ValueError('no unique stable owned-context process observation')
    pid = held['before'][0]['pid']
    matches = [kind for kind, number in (('host', host), ('local', local)) if pid == number]
    if len(matches) != 1 or (pid == local and pid != host and pid in held['container_processes']):
        raise ValueError('foreign/unmapped PID or ambiguous numeric namespace collision')
    return dict(representation=matches[0], raw_pid=pid, comparison_allowed=False,
                scope='unestablished; local correspondence does not establish foreign visibility or exclude collisions')


def observe(observer, budget, device_uuid, command, gpu):
    observer.verify_device(device_uuid)
    child, token = cohort.blocked(command)
    guard = timer = None
    try:
        guard = gpu.Guard(child.pid, 0.2)
        local = identity(child.pid)
        if local['ppid'] != os.getpid():
            raise ValueError('context child has unexpected local parent')
        host, parent = observer.map_child(token)
        emit('namespace_mapping', child=local, local_parent=identity(os.getpid()),
             host_child=host, host_parent=parent, nonce=token)
        samples = [snapshot('before', observer, budget, device_uuid, child, local, host, parent)]
        if samples[0]['before'] or samples[0]['after']:
            raise ValueError('nonempty baseline; context not created')
        normal_deadline = budget.io_deadline
        activated = time.monotonic()
        emit('context_start', begin_s=activated, child_deadline_s=activated + CONTEXT_SECONDS)
        budget.io_deadline = min(normal_deadline, activated + CONTEXT_SECONDS - 1)
        timer = threading.Timer(CONTEXT_SECONDS, child.kill)
        timer.start()
        child.stdin.write(b'x')
        child.stdin.flush()
        channel = Channel(child, budget)
        ready = channel.event('context_ready')
        if ready.get('identity') != local or ready.get('uuid') != device_uuid:
            raise ValueError('context readiness identity differs')
        samples.append(snapshot('held', observer, budget, device_uuid, child, local, host, parent))
        child.stdin.write(b'x')
        child.stdin.flush()
        budget.io_deadline = min(normal_deadline, activated + CONTEXT_SECONDS)
        channel.event('context_released')
        child.wait(timeout=budget.left())
        timer.cancel()
        trailing = channel.buffer + child.stdout.read()
        if trailing:
            emit('child_output', combined=trailing.decode(errors='replace'))
        emit('child_exit', returncode=child.returncode, end_s=time.monotonic())
        if child.returncode or trailing:
            raise ValueError('owned context child failed or emitted unexpected output')
        budget.io_deadline = normal_deadline
        samples.append(snapshot('after_exit', observer, budget, device_uuid, child, local, host, parent))
        emit('characterization', **characterize(samples, child.pid, host),
             reading_rule='owned lifecycle correlation only; stop, no cohort or timeout-cause acceptance')
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=max(0.001, budget.deadline - time.monotonic()))
        remaining = child.stdout.read()
        if remaining:
            emit('child_output', combined=remaining.decode(errors='replace'))
        emit('child_cleanup', returncode=child.returncode, end_s=time.monotonic())
        if timer:
            timer.cancel()
            timer.join(timeout=max(0, budget.deadline - time.monotonic()))
        if guard:
            guard.release()
        child.stdin.close()
        child.stdout.close()


def main():
    budget = Budget()
    def interrupted(signum, frame):
        raise TimeoutError(f'characterization interrupted: {signum}')
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    signal.alarm(26)
    try:
        env = os.environ
        if not re.fullmatch('[0-9a-f]{40}', env.get('CUGEO_CI_COMMIT', '')):
            raise ValueError('missing exact CI source')
        emit('source', commit=env['CUGEO_CI_COMMIT'], pipeline=env.get('CUGEO_CI_PIPELINE'),
             job=env.get('CUGEO_CI_JOB'))
        loader = importlib.machinery.SourceFileLoader('namespace_gpu_run', str(cohort.GPU_RUN))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        gpu = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gpu
        loader.exec_module(gpu)
        budget.read([sys.executable, str(cohort.GPU_RUN), '--held'])
        build, = (Path(p).resolve(strict=True) for p in sys.argv[1:])
        with (build / 'relate-namespace-attempt.json').open('x') as receipt:
            json.dump(dict(commit=env['CUGEO_CI_COMMIT'], pipeline=env.get('CUGEO_CI_PIPELINE'),
                           job=env.get('CUGEO_CI_JOB')), receipt)
        observer = cohort.Observer(gpu, env, bound=budget.bound)
        versions = budget.read(['nvidia-smi', '--version'])
        if not re.search(r'(?im)^NVML version\s*:\s*\S+', versions):
            raise ValueError('NVML version unavailable')
        rows = list(csv.reader(budget.read(['nvidia-smi', '--query-gpu=uuid,name,driver_version',
                                          '--format=csv,noheader,nounits', '-i', observer.device_uuid]).splitlines()))
        if len(rows) != 1 or len(rows[0]) != 3 or not all(field.strip() for field in rows[0]):
            raise ValueError('GPU UUID/driver version unavailable')
        device_uuid, name, driver = (field.strip() for field in rows[0])
        observer.verify_device(device_uuid)
        emit('device', uuid=device_uuid, query_target=observer.device_uuid, name=name, driver_version=driver, versions=versions)
        code = 'import sys; sys.path.insert(0,sys.argv[1]); from relate_namespace import context_child; context_child(sys.argv[2])'
        observe(observer, budget, device_uuid, [sys.executable, '-c', code, str(Path(__file__).parent), device_uuid], gpu)
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        emit('invalid', reason=str(error), observations=budget.counts)
        return 1
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    sys.exit(main())
