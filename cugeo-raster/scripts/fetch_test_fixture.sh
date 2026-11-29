#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
readonly DESTINATION="${REPOSITORY_ROOT}/tests/data/sentinel2_bgr_10m_1001x1001.tif"
readonly SOURCE_URL="https://raw.githubusercontent.com/mommermi/geotiff_sample/52e65c3e5529d3c5bc51788cec60dc94ba92b80a/sample.tif"
readonly EXPECTED_SHA256="90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce"

digest() {
  sha256sum "$1" | awk '{print $1}'
}

if [[ -f "${DESTINATION}" ]]; then
  readonly EXISTING_SHA256="$(digest "${DESTINATION}")"
  if [[ "${EXISTING_SHA256}" == "${EXPECTED_SHA256}" ]]; then
    echo "fixture already verified: ${DESTINATION}"
    exit 0
  fi
  echo "existing fixture has the wrong SHA-256: ${DESTINATION}" >&2
  echo "expected ${EXPECTED_SHA256}, found ${EXISTING_SHA256}" >&2
  exit 1
fi

readonly TEMPORARY="$(mktemp "${DESTINATION}.tmp.XXXXXX")"
trap 'rm -f -- "${TEMPORARY}"' EXIT

curl --fail --location --retry 3 --output "${TEMPORARY}" "${SOURCE_URL}"
readonly ACTUAL_SHA256="$(digest "${TEMPORARY}")"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
  echo "downloaded fixture has the wrong SHA-256" >&2
  echo "expected ${EXPECTED_SHA256}, found ${ACTUAL_SHA256}" >&2
  exit 1
fi

chmod 0644 "${TEMPORARY}"
mv -- "${TEMPORARY}" "${DESTINATION}"
trap - EXIT
echo "fixture fetched and verified: ${DESTINATION}"
