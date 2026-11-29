// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;

pub fn oracle(value: &impl Serialize) -> usize {
    let value = serde_json::to_value(value).expect("finite test DTO");
    let mut stack = vec![&value];
    let mut payload = 0usize;
    while let Some(value) = stack.pop() {
        match value {
            serde_json::Value::String(s) => payload = payload.saturating_add(s.len()),
            serde_json::Value::Array(a) => stack.extend(a),
            serde_json::Value::Object(o) => {
                for key in o.keys() {
                    payload = payload.saturating_add(key.len());
                }
                stack.extend(o.values());
            }
            _ => payload = payload.saturating_add(8),
        }
    }
    payload
}
