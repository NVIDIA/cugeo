# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build pinned native ERFA only; no Python extension or runtime dependency."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

URL = 'https://files.pythonhosted.org/packages/71/39/63cc8291b0cf324ae710df41527faf7d331bce573899199d926b3e492260/pyerfa-2.0.1.5.tar.gz'
SHA256 = '17d6b24fe4846c65d5e7d8c362dcb08199dc63b30a236aedd73875cc83e1f6c0'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--archive', type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive = a.archive or out/'pyerfa-2.0.1.5.tar.gz'
    if a.archive is None:
        urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('ERFA source SHA-256 mismatch')
    with tarfile.open(archive) as t:
        t.extractall(out, filter='data')
    src = out/'pyerfa-2.0.1.5/liberfa/erfa/src'
    lib = out/'lib'
    lib.mkdir()
    obj = out/'obj'
    obj.mkdir()
    flags = ['-O2', '-fPIC', '-std=c11', '-ffp-contract=off', '-fno-fast-math', '-I'+str(src)]
    excluded = {'t_erfa_c.c', 't_erfa_c_extra.c', 'erfaversion.c'}
    sources = [f for f in sorted(src.glob('*.c')) if f.name not in excluded]
    commands = [['cc', *flags, '-c', str(f), '-o', str(obj/(f.stem+'.o'))] for f in sources]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda cmd: subprocess.run(cmd, check=True, capture_output=True), commands))
    subprocess.run(['ar', 'rcs', str(lib/'liberfa.a'), *map(str, sorted(obj.glob('*.o')))], check=True)
    license_path = out/'pyerfa-2.0.1.5/liberfa/erfa/LICENSE'
    shutil.copy2(license_path, out/'ERFA-LICENSE')
    (out/'BUILD.json').write_text(json.dumps(dict(
        source_url=URL, source_sha256=SHA256, erfa_version='2.0.1', sofa_version='20231011',
        compiler=subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
        flags=flags, commands=commands, excluded=sorted(excluded),
        library_sha256=hashlib.sha256((lib/'liberfa.a').read_bytes()).hexdigest(),
        license_sha256=hashlib.sha256(license_path.read_bytes()).hexdigest(),
        python_extension=False, runtime_python_dependency=False), indent=2)+'\n')
    print(lib/'liberfa.a')


if __name__ == '__main__':
    main()
