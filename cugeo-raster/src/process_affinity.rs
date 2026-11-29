// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};

fn is_creator_process(creator_pid: u32) -> bool {
    creator_pid == std::process::id()
}

pub(crate) fn require_creator_process(creator_pid: u32, owner: &str) -> Result<()> {
    if !is_creator_process(creator_pid) {
        return Err(Error::InvalidArgument(format!(
            "{owner} belongs to another process"
        )));
    }
    Ok(())
}

pub(crate) fn abort_if_inherited(creator_pid: u32) {
    if !is_creator_process(creator_pid) {
        std::process::abort();
    }
}
