#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "RunUsdValidationIfPresent.sh requires validator, two assets, and invalid-fixture path" >&2
  exit 2
fi

validator=$1
first_asset=$2
second_asset=$3
invalid_fixture=$4

if [[ ! -f "$first_asset" || ! -f "$second_asset" ]]; then
  echo "UNTESTED: CUDA export assets were not produced"
  exit 77
fi

exec "$validator" "$first_asset" "$second_asset" "$invalid_fixture"
