// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn typed_source_catalog(family: Family, srid: Option<u32>) -> SqlCatalog {
    let mut geometry = GeometryTypmod {
        family: Some(family),
        axes: Axes::XY,
        srid: srid.unwrap_or(0),
    }
    .value_type(true);
    if srid == Some(0) {
        let cugeo_geometry_plan::DataType::Geometry(shape) = &mut geometry.data else {
            unreachable!()
        };
        shape.properties[0].value = cugeo_geometry_plan::PropertyState::Absent;
    }
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "shapes",
            "decoded_shapes",
            "source-rows",
            [
                SqlColumnSchema::new("row_id", ValueType::int64(false)),
                SqlColumnSchema::new("g", geometry),
            ],
            [
                (
                    "row_id".into(),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"),
                ),
                (
                    "g".into(),
                    cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                ),
            ]
            .into(),
        )])
        .unwrap();
    catalog
}

#[test]
fn typed_decode_only_families_refuse_fully_demanded_topology() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    for family in [Family::MultiPoint, Family::MultiLineString] {
        for srid in [None, Some(0), Some(4326), Some(999001), Some(999280)] {
            let catalog = typed_source_catalog(family, srid);
            for predicate in [
                "Contains",
                "Within",
                "Intersects",
                "Covers",
                "CoveredBy",
                "Touches",
            ] {
                for sql in [
                    format!("SELECT ST_{predicate}(g, g) FROM shapes"),
                    format!("SELECT g, ST_{predicate}(g, g) FROM shapes"),
                    format!("SELECT row_id FROM shapes WHERE ST_{predicate}(g, g)"),
                    format!(
                        "SELECT ST_{predicate}(renamed, renamed) FROM \
                             (SELECT ST_GeomFromWKB(g) AS renamed FROM shapes) s"
                    ),
                    format!(
                        "SELECT a.row_id FROM shapes a JOIN shapes b ON ST_{predicate}(a.g, b.g)"
                    ),
                ] {
                    for select in options() {
                        let mut config = FileQueryConfig::new(catalog.clone());
                        config.select = select;
                        let error = plan_file_query(
                            &sql,
                            &config,
                            &AnySource,
                            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                        )
                        .err()
                        .unwrap_or_else(|| panic!("planned {family:?}/{srid:?}/{select:?}: {sql}"));
                        assert_eq!(
                            error.stage(),
                            FileQueryStage::PhysicalLowering,
                            "{sql}: {error}"
                        );
                        assert_eq!(error.layer(), RejectionLayer::Planner);
                        assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
                        assert_eq!(error.native_status(), None);
                        for item in ["decoded_shapes.g", &format!("{family:?}")] {
                            assert!(error.to_string().contains(item), "{sql}: {error}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn typed_source_family_checks_preserve_generic_and_partial_demand_paths() {
    let mut checked = 0;
    for family in [
        Family::Point,
        Family::LineString,
        Family::Polygon,
        Family::MultiPoint,
        Family::MultiLineString,
        Family::MultiPolygon,
    ] {
        for srid in [None, Some(0), Some(4326)] {
            let catalog = typed_source_catalog(family, srid);
            let mut queries = vec![
                "SELECT row_id, g, ST_GeomFromWKB(g) FROM shapes".to_owned(),
                "SELECT g, ST_Distance(g, g), ST_DWithin(g, g, 0.0) FROM shapes".to_owned(),
                "SELECT row_id, g FROM shapes WHERE ST_DWithin(g, g, 0.0)".to_owned(),
            ];
            if matches!(family, Family::MultiPoint | Family::MultiLineString) {
                queries.extend([
                    "SELECT ST_Contains(g, g) FROM shapes LIMIT 0".to_owned(),
                    "SELECT ST_Contains(g, g) FROM (SELECT g FROM shapes WHERE row_id > 0) s"
                        .to_owned(),
                    "SELECT CASE WHEN row_id > 0 THEN ST_Contains(g, g) ELSE NULL END FROM shapes"
                        .to_owned(),
                ]);
            } else {
                queries.extend([
                    "SELECT g, ST_Contains(g, g) FROM shapes".to_owned(),
                    "SELECT row_id FROM shapes WHERE ST_Contains(g, g)".to_owned(),
                ]);
            }
            for sql in queries {
                for &select in &options()[..2] {
                    for pushdown in [true, false] {
                        let mut config = FileQueryConfig::new(catalog.clone());
                        config.select = select;
                        let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
                        let planned = if pushdown {
                            plan_file_query(&sql, &config, &AnySource, digest)
                        } else {
                            plan_file_query(&sql, &config, &RangeSource, digest)
                        }
                        .unwrap_or_else(|error| {
                            panic!("{family:?}/{srid:?}/{select:?}: {sql}: {error}")
                        });
                        cugeo_geometry_cases::assert_native_admits(&sql, &planned);
                        result_stream_agreement(&planned).unwrap();
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 0);
}

#[test]
fn typed_geometry_ordinates_and_region_compositions_are_admitted() {
    use cugeo_geometry_execution::data::c_abi::validate_semantic_record_metadata;
    let queries = [
        "SELECT id, ST_X(p), ST_Y(p) FROM placed WHERE ST_X(p) > 0",
        "SELECT id, ST_X(ST_GeomFromWKB(p)), ST_Y(p) FROM placed",
        "SELECT p, COUNT(*) FROM placed GROUP BY p",
        "SELECT id, p, ROW_NUMBER() OVER (ORDER BY id) FROM placed",
        "SELECT a.id, b.id FROM placed a JOIN other b ON ST_Contains(a.r, b.p)",
        "SELECT a.id, b.id FROM placed a JOIN other b ON ST_Within(a.p, b.r) ORDER BY a.id",
        "SELECT COUNT(*) FROM placed a JOIN other b ON ST_Within(a.p, b.r)",
        "SELECT COUNT(*) FROM placed a JOIN other b ON ST_Contains(b.r, a.p)",
    ];
    let mut report = Report::default();
    for (srid, unknown) in [(0, false), (0, true), (4326, false), (999999, false)] {
        let mut catalog = fixed_crs_catalog();
        let relation = catalog
            .tables
            .iter_mut()
            .find(|table| table.name == "placed");
        let relation = relation.expect("typed source");
        relation.geometry_typmods.clear();
        for field in &mut relation.declaration.fields {
            if let cugeo_geometry_plan::DataType::Geometry(shape) = &field.value_type.data {
                let family = *shape.families.iter().next().unwrap();
                field.value_type = GeometryTypmod {
                    family: Some(family),
                    axes: Axes::XY,
                    srid,
                }
                .value_type(true);
                if srid == 0 && !unknown {
                    let cugeo_geometry_plan::DataType::Geometry(shape) = &mut field.value_type.data
                    else {
                        unreachable!()
                    };
                    shape.properties[0].value = cugeo_geometry_plan::PropertyState::Absent;
                }
            }
        }
        let columns: Vec<_> = relation
            .declaration
            .fields
            .iter()
            .map(|field| SqlColumnSchema::new(field.name.clone(), field.value_type.clone()))
            .collect();
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        catalog
            .register_relations([SqlRelationSchema::new(
                "public",
                "other",
                "other",
                "other-rows",
                columns,
                source_types,
            )])
            .unwrap();
        for sql in queries {
            report.check_declared(
                sql,
                sql,
                &catalog,
                &GeometryHints::new(),
                &options()[..2],
                true,
            );
        }
        let config = FileQueryConfig::new(catalog);
        let planned = plan_file_query(
            queries[0],
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap();
        let owned = planned.descriptor();
        let mut compared = 0;
        for (index, _) in owned
            .semantics()
            .iter()
            .enumerate()
            .filter(|(_, record)| record.geometry_family_mask != 0)
        {
            for change in 0..3 {
                compared += 1;
                let mut records = owned.semantics().to_vec();
                let mutated = &mut records[index];
                match change {
                    0 => mutated.geometry_family_mask ^= CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
                    1 => mutated.geometry_srid += 1,
                    _ => mutated.geometry_flags ^= 1,
                }
                assert_eq!(
                    validate_semantic_record_metadata(
                        mutated,
                        owned.semantic_text0_bytes()[index],
                        owned.semantic_text1_bytes()[index]
                    )
                    .unwrap_err()
                    .code(),
                    CugeoGeometryCudfStatusCode::InvalidArgument
                );
                let mut descriptor = owned.descriptor();
                descriptor.semantics = records.as_ptr();
                assert_eq!(
                    native_admission(&descriptor, &[], &[]).unwrap_err().status,
                    cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT
                );
            }
        }
        assert!(compared > 0);
    }
    assert!(report.planned > 0 && report.range_planned > 0);
    assert!(report.refused.is_empty(), "{}", report.refused.join("\n"));
}

#[test]
fn typed_mixed_hulls_admit_point_rows_under_the_native_contract() {
    let declarations = [
        BTreeSet::from([Family::Point, Family::Polygon]),
        Family::all(),
    ];
    let queries = [
        "SELECT ST_Area(ST_ConvexHull(ST_Collect(g))) FROM shapes",
        "SELECT ST_Area(ST_ConvexHull(ST_Collect(g))) FROM shapes LIMIT 0",
        "SELECT row_id, ST_Area(ST_ConvexHull(ST_Collect(g))) FROM shapes GROUP BY row_id",
        "SELECT row_id, ST_Area(ST_ConvexHull(ST_Collect(g))) AS h FROM shapes GROUP BY row_id ORDER BY h DESC LIMIT 2",
        "SELECT ST_Area(ST_ConvexHull(ST_Collect(renamed))) FROM (SELECT ST_GeomFromWKB(g) AS renamed FROM shapes) s",
    ];
    let mut checked = 0;
    for families in declarations {
        for srid in [None, Some(0), Some(4326)] {
            let mut catalog = typed_source_catalog(Family::Point, srid);
            let field = catalog.tables[0]
                .declaration
                .fields
                .iter_mut()
                .find(|f| f.name == "g")
                .unwrap();
            let cugeo_geometry_plan::DataType::Geometry(geometry) = &mut field.value_type.data
            else {
                unreachable!()
            };
            geometry.families = families.clone();
            for select in options() {
                let mut config = FileQueryConfig::new(catalog.clone());
                config.select = select;
                for sql in queries {
                    let planned = plan_file_query(
                        sql,
                        &config,
                        &AnySource,
                        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                    )
                    .unwrap_or_else(|error| {
                        panic!("{families:?}/{srid:?}/{select:?}: {sql}: {error}")
                    });
                    cugeo_geometry_cases::assert_native_admits(sql, &planned);
                    result_stream_agreement(&planned).unwrap();
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0);
}

#[test]
fn typed_families_reach_select_for_family_specific_functions() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    let mut refused = 0;
    for family in [
        Family::Point,
        Family::LineString,
        Family::Polygon,
        Family::MultiPoint,
        Family::MultiLineString,
        Family::MultiPolygon,
        Family::GeometryCollection,
    ] {
        let catalog = typed_source_catalog(family, None);
        for sql in [
            "SELECT row_id, ST_X(g) FROM shapes",
            "SELECT row_id FROM shapes WHERE ST_Y(g) > 0",
            "SELECT row_id, ST_Length(g) FROM shapes",
            "SELECT row_id, ST_Length(ST_MakeLine(g, g)) FROM shapes",
        ] {
            for select in options() {
                let mut config = FileQueryConfig::new(catalog.clone());
                config.select = select;
                match plan_file_query(
                    sql,
                    &config,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                ) {
                    Ok(planned) => cugeo_geometry_cases::assert_native_admits(sql, &planned),
                    Err(error) => {
                        assert_eq!(
                            (error.stage(), error.layer(), error.refusal_class()),
                            (
                                FileQueryStage::PhysicalLowering,
                                RejectionLayer::Planner,
                                Some(RefusalClass::MissingCapability)
                            ),
                            "{family:?}/{select:?}: {sql}: {error}"
                        );
                        refused += 1;
                    }
                }
            }
        }
    }
    assert_ne!(refused, 0);
}

/// ST_Length of a typed geometry column plans wherever ST_Area of it does,
/// for every family a typed column declares: projected, filtered, aggregated
/// and as a sort key, under every Select option, with native admission
/// agreeing. A refusal of either fails with its stage, layer and class.
#[test]
fn typed_length_plans_wherever_area_does() {
    let mut checked = 0;
    for family in [
        Family::Point,
        Family::LineString,
        Family::Polygon,
        Family::MultiPoint,
        Family::MultiLineString,
        Family::MultiPolygon,
        Family::GeometryCollection,
    ] {
        let catalog = typed_source_catalog(family, None);
        for template in [
            "SELECT row_id, {m}(g) AS v FROM shapes",
            "SELECT row_id FROM shapes WHERE {m}(g) > 1",
            "SELECT SUM({m}(g)) FROM shapes",
            "SELECT row_id, {m}(g) / 1000 AS v FROM shapes ORDER BY v DESC, row_id LIMIT 3",
        ] {
            for &select in &options()[..2] {
                let outcome = |measure: &str| {
                    let sql = template.replace("{m}", measure);
                    let mut config = FileQueryConfig::new(catalog.clone());
                    config.select = select;
                    let planned = plan_file_query(
                        &sql,
                        &config,
                        &AnySource,
                        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                    );
                    match planned {
                        Ok(planned) => {
                            cugeo_geometry_cases::assert_native_admits(&sql, &planned);
                            Ok(())
                        }
                        Err(error) => Err(format!(
                            "{sql}: {:?}: {error}",
                            (error.stage(), error.layer(), error.refusal_class())
                        )),
                    }
                };
                let area = outcome("ST_Area");
                let length = outcome("ST_Length");
                assert!(area.is_ok(), "{family:?}/{select:?}: {area:?}");
                assert!(length.is_ok(), "{family:?}/{select:?}: {length:?}");
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

#[test]
fn computed_binary_decode_is_admitted_from_subquery_lineage() {
    let mut catalog = typed_source_catalog(Family::Point, Some(0));
    let table = &mut catalog.tables[0];
    let field = table
        .declaration
        .fields
        .iter_mut()
        .find(|field| field.name == "g")
        .unwrap();
    field.value_type = ValueType::binary(true);
    table.source_types.insert(
        field.id,
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
    );
    for sql in [
        "SELECT ST_X((SELECT g FROM shapes LIMIT 1)) FROM shapes",
        "SELECT ST_GeomFromWKB((SELECT g FROM shapes LIMIT 1)) FROM shapes",
        "SELECT (SELECT g FROM shapes LIMIT 1)::geometry FROM shapes",
    ] {
        let planned = plan_file_query(
            sql,
            &FileQueryConfig::new(catalog.clone()),
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        result_stream_agreement(&planned).unwrap();
    }
}
