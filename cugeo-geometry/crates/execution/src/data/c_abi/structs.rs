// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CAbiError {
    code: CugeoGeometryCudfStatusCode,
    subject: &'static str,
}

impl CAbiError {
    pub(crate) const fn new(code: CugeoGeometryCudfStatusCode, subject: &'static str) -> Self {
        Self { code, subject }
    }

    pub const fn code(&self) -> CugeoGeometryCudfStatusCode {
        self.code
    }

    pub const fn subject(&self) -> &'static str {
        self.subject
    }
}

impl fmt::Display for CAbiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "cugeo-geometry-cudf descriptor error {:?}: {}",
            self.code, self.subject
        )
    }
}

impl std::error::Error for CAbiError {}

impl CugeoGeometryCudfIdentity {
    pub const ZERO: Self = Self { hi: 0, lo: 0 };

    pub const fn new(hi: u64, lo: u64) -> Self {
        Self { hi, lo }
    }

    pub const fn is_zero(self) -> bool {
        self.hi == 0 && self.lo == 0
    }
}
