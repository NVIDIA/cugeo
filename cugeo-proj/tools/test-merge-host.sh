#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Test runner: build host cugeo-proj and run its merge-gate host checks, the
# release rectangle C check, generated-file check and Python tests outside the
# PyPROJ oracle tests.
# Usage: tools/test-merge-host.sh <build-dir> <log-dir>
# Exit status: 0 when all checks passed and the tests passed at least one
# test with none failed; 1 otherwise, including when a step could not run.
set -euo pipefail

proj=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ "$#" -eq 2 ] || { echo "usage: $0 <build-dir> <log-dir>" >&2; exit 2; }
build=$(realpath -m -- "$1")
logs=$(realpath -m -- "$2")
target=$build/proj-host
library=$target/cargo/release/libcugeo_proj.so
evidence=$logs/proj-host-evidence
junit=$evidence/pytest.junit.xml

unset UV_PROJECT VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT=$target/venv
rm -rf -- "$target" "$evidence"
mkdir -p "$target" "$evidence"
cd "$proj"

CARGO_TARGET_DIR="$target/cargo" cargo build --release --locked
if [ ! -s "$library" ]; then
  echo "proj host library missing: $library" >&2
  exit 1
fi
cc -std=c11 -Wall -Wextra -Werror -I"$proj/include" \
  "$proj/tests/native_rectangle.c" "$library" \
  -Wl,-rpath,"$target/cargo/release" -o "$target/native-rectangle"
if ! env -u LD_LIBRARY_PATH "$target/native-rectangle" > "$evidence/native-rectangle.log" 2>&1; then
  echo "proj host rectangle check failed: $evidence/native-rectangle.log" >&2
  exit 1
fi
uv sync --locked --extra test --no-install-project

oracle_tests=$(uv run --no-sync python -c \
  'from tools.cugeo_proj_dev.qa.verify import PROJ_ORACLE_TESTS; print(*PROJ_ORACLE_TESTS, sep="\n")')
ignores=()
while IFS= read -r path; do
  [ -f "$path" ] || { echo "proj host oracle test missing: $path" >&2; exit 1; }
  ignores+=("--ignore=$path")
done <<<"$oracle_tests"

failed=0
uv run --no-sync python tools/generate.py --check || { echo "proj generated files check failed" >&2; failed=1; }

set +e
CUGEO_PROJ_LIBRARY="$library" uv run --no-sync python -m pytest -q -rs -p no:cacheprovider \
  --junitxml="$junit" python_tests "${ignores[@]}"
tests_status=$?
set -e
if [ "$tests_status" -ne 0 ]; then
  echo "proj host python tests exited $tests_status" >&2
  failed=1
elif ! uv run --no-sync python - "$junit" <<'PY'
import sys
import xml.etree.ElementTree as ElementTree

suites = list(ElementTree.parse(sys.argv[1]).getroot().iter("testsuite"))
count = {key: sum(int(suite.get(key, "0")) for suite in suites)
         for key in ("tests", "failures", "errors", "skipped")}
passed = count["tests"] - count["failures"] - count["errors"] - count["skipped"]
if not suites or count["failures"] or count["errors"] or passed <= 0:
    raise SystemExit(f"proj host python tests report is empty or failing: {count}")
PY
then
  failed=1
fi
exit "$failed"
