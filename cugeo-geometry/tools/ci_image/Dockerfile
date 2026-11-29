# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The context contains only paths declared in image.json so gate builds can run offline.
# The pinned SQL oracle and cugeo-geometry-velox dependencies are supplied separately.
ARG BASE=nvcr.io/nvidia/cuda:13.5.0-base-ubuntu24.04@sha256:8c30b31b13a97ee353c21e666b227dea44f4331d38a221f257de70fc04b437d0
FROM ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv
FROM mambaorg/micromamba:2.3.3@sha256:800e7ade3ffe29c9a9ac2026163131495f8197c3852e572c5835beb4e8a33cd6 AS micromamba
FROM docker:29.1.3-cli@sha256:4fa0ee1f3a7e4354c4ea34558b6d4ee32859baf4973d4c8ccc8e7fe3dd730c04 AS docker

FROM ${BASE}
ARG JOBS=8
ARG DEF=cugeo-geometry/tools/ci_image
# Clear the base runtime's loader path so native builds load CUDA from the toolchain environment.
ENV CUGEO_IMAGE=/opt/cugeo \
    HOME=/opt/cugeo/home \
    UV_CACHE_DIR=/opt/cugeo/uv-cache \
    UV_PYTHON_INSTALL_DIR=/opt/cugeo/python \
    UV_PYTHON=3.13.18 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    RUSTUP_HOME=/opt/cugeo/rustup \
    CARGO_HOME=/opt/cugeo/cargo \
    PATH=/opt/cugeo/cargo/bin:/opt/cugeo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/cugeo/cuda-gdb/bin \
    LD_LIBRARY_PATH= \
    DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8

COPY --from=uv /uv /uvx /usr/local/bin/
COPY --from=micromamba /bin/micromamba /usr/local/bin/micromamba
COPY --from=docker /usr/local/bin/docker /usr/local/bin/docker
COPY ${DEF}/install-base.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-base.sh

COPY ${DEF}/install-python.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-python.sh

COPY cugeo-geometry/rust-toolchain.toml /opt/cugeo/inputs/cugeo-geometry/
COPY ${DEF}/install-rust.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-rust.sh /opt/cugeo/inputs/cugeo-geometry/rust-toolchain.toml

COPY cugeo-geometry/tools/spatialbench_generalization/sedona-env/ /opt/cugeo/inputs/cugeo-geometry/tools/spatialbench_generalization/sedona-env/
COPY ${DEF}/install-sedona.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-sedona.sh /opt/cugeo/inputs/cugeo-geometry/tools/spatialbench_generalization/sedona-env

COPY cugeo-raster/scripts/fetch_test_fixture.sh /opt/cugeo/inputs/cugeo-raster/scripts/
COPY ${DEF}/install-raster-fixture.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-raster-fixture.sh /opt/cugeo/inputs/cugeo-raster/scripts/fetch_test_fixture.sh

ARG CUDF_COMMIT
COPY ${DEF}/install-cudf-repository.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-cudf-repository.sh "$CUDF_COMMIT"

COPY cugeo-geometry/backends/cudf/dependencies/ /opt/cugeo/inputs/cugeo-geometry/backends/cudf/dependencies/
COPY ${DEF}/install-env.sh ${DEF}/cuda-inspection-*.lock /opt/cugeo/setup/
RUN /opt/cugeo/setup/install-env.sh /opt/cugeo/inputs/cugeo-geometry/backends/cudf/dependencies

COPY ${DEF}/fetch-source-archives.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/fetch-source-archives.sh \
    /opt/cugeo/inputs/cugeo-geometry/backends/cudf/dependencies/source-archives.lock

COPY cugeo-geometry/tools/pylibcudf/ /opt/cugeo/inputs/cugeo-geometry/tools/pylibcudf/
COPY ${DEF}/build-pylibcudf.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/build-pylibcudf.sh /opt/cugeo/inputs/cugeo-geometry/tools/pylibcudf "$JOBS"

COPY cugeo-geometry/pyproject.toml cugeo-geometry/uv.lock /opt/cugeo/inputs/cugeo-geometry/
COPY cugeo-proj/pyproject.toml cugeo-proj/uv.lock /opt/cugeo/inputs/cugeo-proj/
COPY ${DEF}/warm-uv-cache.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/warm-uv-cache.sh /opt/cugeo/inputs/cugeo-geometry --all-groups \
    --no-install-package pylibcudf-cu13 --no-install-package cugeo-proj
# python-api runs under the toolchain env's interpreter (tools/run_all_suites.sh), in the environment
# prepare-checkout syncs for it: its locked test group is cached for that interpreter here.
RUN UV_PYTHON=/opt/cugeo/env/bin/python /opt/cugeo/setup/warm-uv-cache.sh /opt/cugeo/inputs/cugeo-geometry \
    --group test --no-install-package pylibcudf-cu13 --no-install-package cugeo-proj
# cugeo-geometry's gate builds cugeo-proj's library and wheel and syncs its test environment (raster-host,
# python-qualification), and builds cugeo-raster's crate.
RUN /opt/cugeo/setup/warm-uv-cache.sh /opt/cugeo/inputs/cugeo-proj --extra test
COPY ${DEF}/install-proj-gpu.sh /opt/cugeo/setup/
RUN sh /opt/cugeo/setup/install-proj-gpu.sh "$JOBS"
COPY cugeo-proj/config/nightly-grids.json /opt/cugeo/setup/nightly-grids.json
COPY cugeo-proj/tools/cugeo_proj_dev/qa/grids.py /opt/cugeo/setup/grids.py
RUN /usr/bin/python3 /opt/cugeo/setup/grids.py fetch /opt/cugeo/proj-grids /opt/cugeo/setup/nightly-grids.json
RUN PROJ_DIR=/opt/cugeo/proj-gpu UV_NO_BINARY_PACKAGE=pyproj \
    /opt/cugeo/setup/warm-uv-cache.sh /opt/cugeo/inputs/cugeo-proj --extra test --extra cu13
# cugeo-proj's wheel test installs the built wheel into a new environment, which resolves the project's
# dependencies from the index rather than the lock: the index answers are cached here.
RUN uv pip install -q --target /tmp/cugeo-proj-dependencies -r /opt/cugeo/inputs/cugeo-proj/pyproject.toml \
    && rm -rf /tmp/cugeo-proj-dependencies
# The checkout builds cugeo-proj before raster. Cache external backends only; the selected base interpreter also
# needs them to build GDAL's bindings against NumPy.
COPY cugeo-raster/pyproject.toml /opt/cugeo/inputs/cugeo-raster/
COPY ${DEF}/raster-python.py /opt/cugeo/setup/
RUN /usr/bin/python3 /opt/cugeo/setup/raster-python.py requirements \
        /opt/cugeo/inputs/cugeo-raster/pyproject.toml build >/tmp/cugeo-raster-build-requires.txt \
    && uv pip install -q --python /usr/bin/python3 --break-system-packages \
        -r /tmp/cugeo-raster-build-requires.txt \
    && rm /tmp/cugeo-raster-build-requires.txt
# cugeo-raster's raster-host suite installs the project's locked runtime dependencies into a private environment
# with `uv pip install --require-hashes` (cugeo-raster/tools/prepare-host-python.py), and its namespace-package test
# installs the built wheel into a new environment, which resolves the project's dependencies from the index rather
# than the lock: both installs ask the index, and its answers and the wheels are cached here.
COPY cugeo-raster/uv.lock /opt/cugeo/inputs/cugeo-raster/
RUN uv export -q --project /opt/cugeo/inputs/cugeo-raster --locked --no-default-groups --no-dev --no-emit-project \
        --prune cugeo-proj \
        --output-file /tmp/cugeo-raster-runtime.txt \
    && uv pip install -q --python /usr/bin/python3 --break-system-packages --no-deps --require-hashes \
        -r /tmp/cugeo-raster-runtime.txt \
    && /usr/bin/python3 /opt/cugeo/setup/raster-python.py requirements \
        /opt/cugeo/inputs/cugeo-raster/pyproject.toml runtime >/tmp/cugeo-raster-external.txt \
    && uv pip install -q --python /usr/bin/python3 --target /tmp/cugeo-raster-resolved \
        -r /tmp/cugeo-raster-external.txt \
    && rm -rf /tmp/cugeo-raster-runtime.txt /tmp/cugeo-raster-external.txt /tmp/cugeo-raster-resolved

COPY cugeo-raster/scripts/generate_jpeg2000_qualification.py /opt/cugeo/inputs/cugeo-raster/scripts/
RUN gdal_version=$(/usr/bin/python3 /opt/cugeo/setup/raster-python.py gdal-version \
        /opt/cugeo/inputs/cugeo-raster/scripts/generate_jpeg2000_qualification.py) \
    && test "$(gdal-config --version)" = "$gdal_version" \
    && uv --no-cache pip install --python /usr/bin/python3 --break-system-packages --no-deps --no-build-isolation \
        --no-binary gdal --reinstall-package gdal "gdal==$gdal_version" \
    && /usr/bin/python3 /opt/cugeo/setup/raster-python.py probe \
        /opt/cugeo/inputs/cugeo-raster/pyproject.toml \
        /opt/cugeo/inputs/cugeo-raster/scripts/generate_jpeg2000_qualification.py

COPY ${DEF}/raster-reference.py ${DEF}/raster-reference.json ${DEF}/raster-reference-requirements.txt /opt/cugeo/
COPY cugeo-raster/docs/qualification-contract.md /opt/cugeo/raster-qualification-contract.md
RUN /usr/bin/python3 /opt/cugeo/raster-reference.py install \
    /opt/cugeo/raster-reference.json /opt/cugeo/rasterio-reference \
    /opt/cugeo/raster-reference-requirements.txt /opt/cugeo/raster-qualification-contract.md
ENV CUGEO_RASTER_RASTERIO_PYTHON=/opt/cugeo/rasterio-reference/bin/python

COPY ${DEF}/install-raster-gpu.sh /opt/cugeo/setup/
RUN sh /opt/cugeo/setup/install-raster-gpu.sh

COPY cugeo-geometry/Cargo.lock /opt/cugeo/inputs/cugeo-geometry/
COPY cugeo-geometry/backends/cuda/bindings/rust/Cargo.lock \
    /opt/cugeo/inputs/cugeo-geometry/backends/cuda/bindings/rust/
COPY cugeo-proj/Cargo.lock /opt/cugeo/inputs/cugeo-proj/
COPY cugeo-raster/Cargo.lock /opt/cugeo/inputs/cugeo-raster/
COPY ${DEF}/fetch-crates.py /opt/cugeo/setup/
RUN uv run -q --no-project python /opt/cugeo/setup/fetch-crates.py /opt/cugeo/inputs/cugeo-geometry/Cargo.lock \
    /opt/cugeo/inputs/cugeo-geometry/backends/cuda/bindings/rust/Cargo.lock \
    /opt/cugeo/inputs/cugeo-proj/Cargo.lock /opt/cugeo/inputs/cugeo-raster/Cargo.lock

COPY ${DEF}/prepare-checkout.sh /opt/cugeo/bin/prepare-checkout
COPY ${DEF}/step.sh /opt/cugeo/bin/cugeo-ci-step
COPY ${DEF}/finish.sh /opt/cugeo/setup/
RUN /opt/cugeo/setup/finish.sh
# The nvcc the native build uses (tools/build_native.sh) is the one on PATH, for the tools that look for nvcc there;
# the gate unsets CUDACXX before its suites (tools/ci_gate.py CLEAN_ENV).
RUN ln -s /opt/cugeo/env/bin/nvcc /opt/cugeo/bin/nvcc
# Every step a run takes in this image is offline: uv and cargo read only the image's caches, and `uv run` keeps the
# environment prepare-checkout synced.
ENV UV_NO_SYNC=1 UV_OFFLINE=1 CARGO_NET_OFFLINE=true
