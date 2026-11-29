// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;
use std::process::Command;

pub fn stage_contract_digest(sdk_root: &Path, scratch: &Path) {
    let header = scratch.join("cugeo/geometry/cuda/contract_digest.h");
    let result = Command::new("cmake")
        .arg(format!("-DSOURCE_ROOT={}", sdk_root.display()))
        .arg(format!("-DOUTPUT_HEADER={}", header.display()))
        .arg("-P")
        .arg(sdk_root.join("cmake/ContractDigest.cmake"))
        .output()
        .expect("start contract digest helper");
    let protocol = String::from_utf8_lossy(&result.stderr);
    let digest = protocol
        .strip_prefix("CONTRACT_DIGEST=")
        .and_then(|s| s.strip_suffix('\n'));
    assert!(
        result.status.success()
            && result.stdout.is_empty()
            && header.is_file()
            && digest.is_some_and(|s| s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
        "contract digest helper: {}",
        String::from_utf8_lossy(&result.stderr)
    );
}
