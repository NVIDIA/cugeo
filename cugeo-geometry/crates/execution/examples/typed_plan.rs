// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! cargo run -p cugeo-geometry-execution --no-default-features --example typed_plan
//! A host engine supplies this schema snapshot after resolving its own names.
use cugeo_geometry_execution::engine::{EngineBuilder, EngineCount, EngineJoin};
use cugeo_geometry_plan::{catalog::Operation, *};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let schema = SchemaSnapshot {
        version: "example:1".into(),
        inputs: vec![
            InputSchema {
                name: "points".into(),
                fields: vec![field(0, "geom", ValueType::geometry([Family::Point], true))],
                shape: Shape::Relation,
                row_domain: "point-rows".into(),
                active_geometry: Some(FieldId(0)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![
                    field(0, "geom", ValueType::geometry([Family::Polygon], true)),
                    field(1, "id", ValueType::int64(false)),
                ],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(0)),
                host: None,
            },
        ],
        ..Default::default()
    };
    let semantics = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &semantics, &limits);
    let points = builder.read("points")?;
    let zones = builder.read("zones")?;
    let point_geom = builder.field(&builder.source_field(&points, FieldId(0))?)?;
    let zone_geom = builder.field(&builder.source_field(&zones, FieldId(0))?)?;
    let predicate = builder.call(Operation::Intersects, &[&point_geom, &zone_geom])?;
    let joined = builder.join(&points, &zones, EngineJoin::Inner, &predicate)?;
    let zone_id = builder.field(&builder.source_field(&zones, FieldId(1))?)?;
    let grouped = builder.aggregate(
        &joined,
        &[("zone_id", &zone_id)],
        &[("count", EngineCount::Rows)],
    )?;
    let zone_id = builder.field(&builder.output_field(&grouped, 0)?)?;
    let count = builder.field(&builder.output_field(&grouped, 1)?)?;
    let root = builder.project(&grouped, &[("zone_id", &zone_id), ("count", &count)])?;
    match builder.bind(&root)? {
        BindingOutcome::Bound { plan, .. } => println!("{}", plan.explain()),
        other => return Err(format!("unexpected binding outcome: {other:?}").into()),
    }
    Ok(())
}
