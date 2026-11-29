# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize or check module runtime paths in a newly built producer wheel.

With an output argument, auditwheel owns wheel extraction, RECORD regeneration
and repacking. Without one this is read-only validation. No installed module is
changed; every shared module must use only $ORIGIN, and an empty wheel fails.
"""
import argparse
import json
from pathlib import Path
import subprocess

from auditwheel.wheeltools import InWheelCtx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    output = args.output.resolve() if args.output else None
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            parser.error('output wheel exists')
    count = 0
    with InWheelCtx(args.source.resolve()) as context:
        if context.path is None:
            raise ValueError('wheel extraction did not produce a directory')
        for module in context.path.rglob('*.so'):
            if output:
                subprocess.run(['patchelf', '--set-rpath', '$ORIGIN', module], check=True)
            path = subprocess.check_output(['patchelf', '--print-rpath', module], text=True).strip()
            if path != '$ORIGIN':
                raise ValueError(f'module has an external runtime path: {module.relative_to(context.path)}')
            count += 1
        if not count:
            raise ValueError('wheel contains no shared modules')
        context.out_wheel = output
    print(json.dumps({'modules_checked': count, 'runtime_path': '$ORIGIN', 'normalized': bool(output)}))


if __name__ == '__main__':
    main()
