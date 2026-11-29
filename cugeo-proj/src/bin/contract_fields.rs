// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Export the registry's Serde field schema for Python validation.
#[path = "../registry/field_schema.rs"]
mod field_schema;
#[allow(dead_code)]
#[path = "../registry/model.rs"]
mod model;

fn main() {
    println!(
        "{}",
        serde_json::to_string_pretty(&field_schema::contract_fields()).unwrap()
    );
}
