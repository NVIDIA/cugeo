// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::*;

include!("../fixtures/load.rs");

#[test]
fn generated_support_view_matches_rust_authority() {
    let generated: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/spatial-plan-support.json")).unwrap();
    assert_eq!(generated, catalog::support_matrix());
}

#[test]
fn normalized_example_schema_and_explain_snapshot_are_current() {
    let normalized: NormalizedPlan =
        load_grouped_fixture(include_str!("../fixtures/grouped-normalized.json"));
    let declaration: SchemaSnapshot =
        serde_json::from_str(include_str!("../fixtures/grouped-schema.json")).unwrap();
    assert_eq!(normalized, joined(JoinKind::Inner, true));
    assert_eq!(declaration, schema(Shape::Relation));
    let plan = bound(&normalized, &declaration);
    let explain: serde_json::Value =
        load_grouped_fixture(include_str!("../fixtures/grouped-explain.json"));
    assert_eq!(serde_json::to_value(plan.graph()).unwrap(), explain);
}
