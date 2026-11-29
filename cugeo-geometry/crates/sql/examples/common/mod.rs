// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;
pub fn catalog() -> SqlCatalog {
    let mut c = SqlCatalog::default();
    for name in ["points", "zones"] {
        let types = vec![
            ("id", ValueType::int64(true)),
            ("n", ValueType::int32(true)),
            ("flag", ValueType::boolean(true)),
            ("label", ValueType::text(true)),
            ("geom", ValueType::geometry(Family::all(), true)),
        ];
        c.tables.push(SqlTable {
            schema: "sql_v1".into(),
            name: name.into(),
            plain_relation: true,
            geometry_typmods: Default::default(),
            source_types: [
                (0, "pg_catalog", "int8"),
                (1, "pg_catalog", "int4"),
                (2, "pg_catalog", "bool"),
                (3, "pg_catalog", "text"),
                (4, "public", "geometry"),
            ]
            .map(|(id, schema, name)| (FieldId(id), SqlTypeKey::new(schema, name)))
            .into(),
            declaration: InputSchema {
                name: name.into(),
                fields: types
                    .into_iter()
                    .enumerate()
                    .map(|(i, (name, value_type))| Field {
                        id: FieldId(i as u32),
                        name: name.into(),
                        value_type,
                    })
                    .collect(),
                shape: Shape::Relation,
                row_domain: format!("{name}:rows"),
                active_geometry: Some(FieldId(4)),
                host: None,
            },
        });
    }
    c.search_path = vec!["pg_catalog".into(), "sql_v1".into(), "public".into()];
    c
}
