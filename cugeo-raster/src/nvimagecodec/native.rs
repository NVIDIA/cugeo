// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn apply_support_statuses(
    results: &mut [NvImageCodecBatchResult],
    support_statuses: &[u32],
    batch_rejected: bool,
) -> Result<()> {
    if results.len() != support_statuses.len() {
        return Err(Error::Internal(
            "nvImageCodec support-status count does not match the request count".into(),
        ));
    }
    for (result, support_status) in results.iter_mut().zip(support_statuses) {
        result.support_status = *support_status;
        if batch_rejected {
            result.status = if *support_status == 1 {
                NvImageCodecBatchRequestStatus::CancelledBeforeSubmit
            } else {
                NvImageCodecBatchRequestStatus::Unsupported
            };
        }
    }
    Ok(())
}

fn hex_digest(value: &[u8; 32]) -> String {
    use std::fmt::Write;

    let mut output = String::with_capacity(64);
    for byte in value {
        let _ = write!(output, "{byte:02x}");
    }
    output
}
