# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the test-only SDK consumer against an installed public-header package."""

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def load(directory):
    cmake = os.environ.get('CMAKE', shutil.which('cmake'))
    backend = os.environ.get('CUGEO_GEOMETRY_CUDF_LIBRARY')
    default = Path(backend).resolve().parent.parent / 'cugeo-geometry-cuda-sdk' if backend else ROOT / 'build/native/cugeo-geometry-cuda-sdk'
    prefix = Path(os.environ.get('CUGEO_GEOMETRY_CUDA_ROOT', default)).resolve()
    # The CUDA toolkit is the one the SDK was built with: tools/build_native.sh, which owns the layout of its
    # prefix, keeps it in <prefix>/env beside <prefix>/cugeo-geometry-cuda-sdk and passes it as CUDAToolkit_ROOT. Found
    # through PATH instead, an nvcc linked from outside the env gives a root without the toolkit's headers.
    toolkit = prefix.parent / 'env'
    roots = ['-DCUDAToolkit_ROOT=' + str(toolkit)] if toolkit.is_dir() else []
    subprocess.run([cmake, '-S', str(Path(__file__).parent), '-B', str(directory),
                    '-DCMAKE_PREFIX_PATH=' + str(prefix), *roots, '-DPython3_EXECUTABLE=' + sys.executable],
                   check=True)
    subprocess.run([cmake, '--build', str(directory), '--parallel', '2'], check=True)
    images = list(Path(directory).glob('_geometry_maps*.so'))
    if len(images) != 1:
        raise RuntimeError(f'expected one geometry-map consumer: {images}')
    print('GeometryMapConsumer sha256=' + hashlib.sha256(images[0].read_bytes()).hexdigest(), flush=True)
    spec = importlib.util.spec_from_file_location('_geometry_maps', images[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def map_capsules(native, frame):
    # The public cuDF fill/cast is the only nullable-map adaptation, on device.
    sentinel = native.NULL_ROW - (1 << 64) if native.NULL_ROW >= (1 << 63) else native.NULL_ROW
    position = frame['position'].fillna(sentinel).astype('int64').astype('uint64')
    table, _ = position.to_frame().to_pylibcudf()
    column = table.columns()[0]
    return (position, table, column, column.__arrow_c_device_array__())
