# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile the glibc allocation observer and public Arrow consumer, then run the producer regression.

Runs in the selected Python environment; the child must inherit GPU admission
from its caller in cuGeo. Missing tools, observer failures and zero comparisons
are errors. The default requires zero outstanding wrappers after full cleanup.
"""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def main():
    import pyarrow
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='pylibcudf-owner-') as directory:
        work = Path(directory)
        for name in ['repro.py', 'bridge.py']:
            shutil.copyfile(source / name, work / name)
        shutil.copyfile(source.parents[1] / 'tools/pylibcudf/manifest.json', work / 'manifest.json')
        compiler = shlex.split(os.environ.get('CXX', 'c++'))
        common = [*compiler, '-std=c++17', '-O2', '-shared', '-fPIC', '-pthread']
        for name, output in [('allocwatch.cpp', 'liballocwatch.so'), ('bridge.cpp', 'libownerbridge.so')]:
            argv = [*common, '-I' + sysconfig.get_path('include'), '-I' + pyarrow.get_include(),
                    '-idirafter', '/usr/include', str(source / name), '-o', str(work / output)]
            print('BUILD', argv, flush=True)
            subprocess.run(argv, check=True)
        env = dict(os.environ, LD_PRELOAD=str(work / 'liballocwatch.so'), PYTHONDONTWRITEBYTECODE='1',
                   CUPY_CACHE_DIR=str(work / 'cupy-cache'), NUMBA_CACHE_DIR=str(work / 'numba-cache'),
                   CUDA_CACHE_PATH=str(work / 'cuda-cache'))
        completed = subprocess.run([sys.executable, '-B', str(work / 'repro.py'), *sys.argv[1:]], env=env)
        return completed.returncode


if __name__ == '__main__':
    sys.exit(main())
