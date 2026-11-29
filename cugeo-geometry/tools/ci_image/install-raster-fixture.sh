#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The correctness fixture cugeo-raster's fetch_test_fixture.sh ($1) downloads and verifies, at
# /opt/cugeo/fixtures/cugeo-raster/, which prepare-checkout places in a run's checkout.
set -eu
script=$1
mkdir -p "$(dirname "$script")/../tests/data"
"$script"
mkdir -p /opt/cugeo/fixtures/cugeo-raster
mv "$(dirname "$script")/../tests/data/sentinel2_bgr_10m_1001x1001.tif" /opt/cugeo/fixtures/cugeo-raster/
