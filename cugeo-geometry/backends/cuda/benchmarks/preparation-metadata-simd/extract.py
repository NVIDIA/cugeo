#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extract the unchanged host prefix of the frozen CUDA encoder."""
import hashlib
import json
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
text = source.read_text()
assert text.count('__global__ void materialize(Parameters parameters)') == 1
prefix = text.split('__global__ void materialize(Parameters parameters)')[0]
assert 'inline Item recognize(' in prefix and 'mismatch|=load_le64' in prefix
destination.write_text(prefix + '} // Original host prefix; device submission deliberately absent.\n')
destination.with_suffix('.receipt.json').write_text(json.dumps({
    'source': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'generated_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
    'operation': 'verbatim prefix ending immediately before materialize, plus namespace close'
}, indent=2) + '\n')
