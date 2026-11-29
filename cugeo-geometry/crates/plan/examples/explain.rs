// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `cargo run -p cugeo-geometry-plan --example explain -- [matrix|normalized|normalized-fixture|schema|explain-fixture]`
//! With no argument, explain the existing grouped spatial query's meaning.
#[path = "../tests/common/mod.rs"]
mod fixture;
use cugeo_geometry_plan::*;

fn main() {
    let plan = fixture::joined(JoinKind::Inner, true);
    let schema = fixture::schema(Shape::Relation);
    let mode = std::env::args().nth(1);
    let mut value = match mode.as_deref() {
        Some("matrix") => catalog::support_matrix(),
        Some("normalized" | "normalized-fixture") => serde_json::to_value(plan).unwrap(),
        Some("schema") => serde_json::to_value(schema).unwrap(),
        None | Some("explain-fixture") => {
            serde_json::to_value(fixture::bound(&plan, &schema).graph()).unwrap()
        }
        _ => {
            eprintln!(
                "usage: explain [matrix|normalized|normalized-fixture|schema|explain-fixture]"
            );
            std::process::exit(2);
        }
    };
    if mode.as_deref() == Some("normalized-fixture") {
        value.as_object_mut().unwrap().remove("schema_digest");
    }
    if mode.as_deref() == Some("explain-fixture") {
        for requirement in value["requirements"].as_array_mut().unwrap() {
            requirement
                .as_object_mut()
                .unwrap()
                .remove("profile_digest");
        }
    }
    println!("{}", serde_json::to_string_pretty(&value).unwrap());
}
