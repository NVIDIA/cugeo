#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /path/to/nvidia-usd-exchange-source" >&2
  exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repository_root=$(cd "${script_dir}/../.." && pwd -P)
lock_file="${script_dir}/dependency-lock.json"
exchange_source=$(cd "$1" && pwd -P)

if [[ ! -x "${exchange_source}/repo.sh" ]]; then
  echo "Exchange source does not contain an executable repo.sh: ${exchange_source}" >&2
  exit 2
fi

mapfile -t locked < <(
  python3 - "${lock_file}" <<'PY'
import json
import pathlib
import sys

record = json.loads(pathlib.Path(sys.argv[1]).read_text())
exchange = record["usd_exchange"]
print(exchange["version"])
print(exchange["source_commit"])
print(exchange["flavor"])
print(exchange["configuration"])
print(exchange["python_version"])
print(record["openusd"]["version"])
PY
)

exchange_version=${locked[0]}
exchange_commit=${locked[1]}
exchange_flavor=${locked[2]}
exchange_configuration=${locked[3]}
exchange_python=${locked[4]}
openusd_version=${locked[5]}

if [[ ! -d "${exchange_source}/.git" ]]; then
  echo "Exchange source must be a Git checkout so its locked commit can be verified" >&2
  exit 2
fi
observed_commit=$(git -C "${exchange_source}" rev-parse HEAD)
if [[ "${observed_commit}" != "${exchange_commit}" ]]; then
  echo "Exchange source commit mismatch: expected ${exchange_commit}, got ${observed_commit}" >&2
  exit 2
fi

dependency_root="${repository_root}/.deps/usdex/${exchange_version}-${exchange_flavor}-${openusd_version}"
mkdir -p "${dependency_root}/packman-cache"

PM_PACKAGES_ROOT="${dependency_root}/packman-cache" \
  "${exchange_source}/repo.sh" install_usdex \
  -c "${exchange_configuration}" \
  --staging-dir "${dependency_root}/staging" \
  --install-dir "${dependency_root}/runtime" \
  --usd-flavor "${exchange_flavor}" \
  --usd-version "${openusd_version}" \
  --python-version "${exchange_python}" \
  --version "${exchange_version}"

echo "Installed locked OpenUSD Exchange SDK under ${dependency_root}"
