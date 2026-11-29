// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::RefusalClass;
use crate::file_query::RejectionLayer;
use std::fmt;

/// A frontend conversion refusal at export, with the supplied message unchanged.
/// It has no native status, SQL code, common cause or device exhaustion.
#[derive(Debug)]
pub struct FrontendExportFailure {
    message: String,
    class: RefusalClass,
    host_memory_exhausted: bool,
}

impl FrontendExportFailure {
    /// An unavailable export capability, without memory exhaustion.
    pub fn missing_capability(message: String) -> Self {
        Self {
            message,
            class: RefusalClass::MissingCapability,
            host_memory_exhausted: false,
        }
    }

    /// A fixed export limit, or host exhaustion when the flag is true.
    pub fn resource_limit(message: String, host_memory_exhausted: bool) -> Self {
        Self {
            message,
            class: RefusalClass::ResourceLimit,
            host_memory_exhausted,
        }
    }

    pub const fn stage(&self) -> &'static str {
        "export"
    }

    pub const fn layer(&self) -> RejectionLayer {
        RejectionLayer::Frontend
    }

    pub const fn refusal_class(&self) -> RefusalClass {
        self.class
    }

    pub const fn sqlstate(&self) -> &'static str {
        self.class.sqlstate(self.host_memory_exhausted)
    }

    pub const fn exhausts_host_memory(&self) -> bool {
        self.host_memory_exhausted
    }
}

impl fmt::Display for FrontendExportFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}
