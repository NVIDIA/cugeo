// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::sync::OnceLock;

pub fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let registry: Registry =
            serde_json::from_str(include_str!("../../registry/operations.json"))
                .expect("deserialize checked operation registry");
        registry.validate().expect("validate operation registry");
        registry
    })
}

pub fn registry_digest() -> &'static str {
    env!("CUGEO_PROJ_REGISTRY_SHA256")
}
