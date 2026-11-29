#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The CPython every uv environment of the image and of a run's checkout uses ($UV_PYTHON), and the floor interpreters
# tools/python_floor.py runs: cugeo-geometry's requires-python floor and its tests' 3.10. All are uv-managed.
set -eu
UV_PYTHON_DOWNLOADS=automatic uv python install "$UV_PYTHON" 3.12 3.10
for version in "$UV_PYTHON" 3.12 3.10; do
  uv python find "$version"
done
