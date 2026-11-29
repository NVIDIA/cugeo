// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
            CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        },
        InputId,
    },
    file_query::{
        plan_file_query, FileQueryConfig, FileQueryError, FileQueryStage, PlannedFileQuery,
        RejectionLayer,
    },
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement::{self, Any, Point, Region},
        Fusion, GeometryHints, ObservedCoverage, ObservedFamilies, ObservedFamily, SelectOptions,
        StageImplementation as I,
    },
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn catalog() -> SqlCatalog {
    let source = |name: &str, columns: Vec<SqlColumnSchema>| {
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        SqlRelationSchema::new(
            "public",
            name,
            name,
            format!("{name}-rows"),
            columns,
            source_types,
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "parcels",
                vec![
                    SqlColumnSchema::new("parcel_id", ValueType::int64(false)),
                    SqlColumnSchema::new("boundary", ValueType::binary(true)),
                ],
            ),
            source(
                "zones",
                vec![
                    SqlColumnSchema::new("zone_id", ValueType::int64(false)),
                    SqlColumnSchema::new("name", ValueType::text(true)),
                    SqlColumnSchema::new("area", ValueType::binary(true)),
                ],
            ),
            source(
                "rides",
                vec![
                    SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn masks(entries: &[(&str, &str, u32)]) -> BTreeMap<(String, String), u32> {
    entries
        .iter()
        .map(|(input, column, mask)| ((input.to_string(), column.to_string()), *mask))
        .collect()
}

use std::collections::BTreeMap;

/// Both region columns declared region-only.
fn declared() -> GeometryHints {
    masks(&[
        ("parcels", "boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        (
            "zones",
            "area",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
        ("rides", "origin", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ])
}

/// Statistics that admit no Point in either region column.
fn observed() -> ObservedFamilies {
    masks(&[
        ("parcels", "boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        (
            "zones",
            "area",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
                | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
                | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
    ])
    .into_iter()
    .map(|(key, mask)| {
        (
            key,
            ObservedFamily {
                axes_mask: 0,
                mask,
                coverage: ObservedCoverage::Partial,
                refuted: false,
            },
        )
    })
    .collect()
}

/// Asserts that physical lowering refuses as a missing capability. The
/// refusal carries no reason code; callers check the reason its message names.
fn assert_lowering_refusal(error: &FileQueryError) {
    assert_eq!(
        (error.stage(), error.layer(), error.refusal_class()),
        (
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner,
            Some(RefusalClass::MissingCapability)
        ),
        "{error}"
    );
}

fn plan(
    sql: &str,
    hints: &GeometryHints,
    observed: &ObservedFamilies,
    fusion: Fusion,
) -> Result<PlannedFileQuery<()>, FileQueryError> {
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = hints.clone();
    config.observed_families = observed.clone();
    config.select = SelectOptions::stage_route(fusion);
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
}

/// (input, uniform family, streamed) of every Read that decodes geometry,
/// sorted, under both fusion settings (which must agree).
fn reads(
    sql: &str,
    hints: &GeometryHints,
    observed: &ObservedFamilies,
) -> Vec<(String, Option<FamilyRequirement>, bool)> {
    let [fused, unfused] = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let planned = plan(sql, hints, observed, fusion).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let stage = planned
            .selection()
            .stage_plan()
            .unwrap_or_else(|| panic!("{sql}: not a stage plan"))
            .clone();
        let mut reads: Vec<_> = stage
            .inputs
            .iter()
            .filter(|read| !read.families.is_empty())
            .map(|read| (read.input.clone(), read.uniform(), read.streamed))
            .collect();
        reads.sort_by(|a, b| a.0.cmp(&b.0));
        reads
    });
    assert_eq!(fused, unfused, "{sql}");
    fused
}

fn orientation(sql: &str, hints: &GeometryHints, observed: &ObservedFamilies) -> String {
    let planned = plan(sql, hints, observed, Fusion::Enabled).unwrap();
    let stage = planned.selection().stage_plan().unwrap();
    stage
        .stages
        .iter()
        .find(|s| s.implementation == I::SpatialJoin)
        .unwrap()
        .parameters["orientation"]
        .clone()
}

fn read(
    input: &str,
    family: FamilyRequirement,
    streamed: bool,
) -> (String, Option<FamilyRequirement>, bool) {
    (input.to_owned(), Some(family), streamed)
}

/// ST_Intersects (and the symmetric ST_Touches) over two decided region
/// columns of different tables is a SPATIAL_JOIN of two region sides whatever the evidence (declarations or
/// Point-free observations), operand order, input order, join kind,
/// residuals and consumers: the left input's region side streams and the
/// right input's is resident (the stage indexes it and probes it with the
/// streamed rows).
#[test]
fn two_decided_region_columns_join_with_the_left_side_streaming() {
    let none_hints = GeometryHints::new();
    let none_observed = ObservedFamilies::new();
    let p = "ST_GeomFromWKB(p.boundary)";
    let z = "ST_GeomFromWKB(z.area)";
    for (from, left, right) in [
        ("parcels p JOIN zones z", "parcels", "zones"),
        ("zones z JOIN parcels p", "zones", "parcels"),
        ("parcels p LEFT JOIN zones z", "parcels", "zones"),
        ("zones z LEFT JOIN parcels p", "zones", "parcels"),
    ] {
        for condition in ["ST_Intersects", "ST_Touches"]
            .into_iter()
            .flat_map(|predicate| {
                [
                    format!("{predicate}({p}, {z})"),
                    format!("{predicate}({z}, {p})"),
                    format!("{predicate}({p}, {z}) AND p.parcel_id < z.zone_id"),
                ]
            })
        {
            for sql in [
                format!("SELECT COUNT(*) AS n FROM {from} ON {condition}"),
                format!(
                    "SELECT p.parcel_id, z.zone_id FROM {from} ON {condition} \
                     WHERE p.parcel_id > 3 ORDER BY p.parcel_id, z.zone_id"
                ),
                format!(
                    "SELECT z.zone_id, z.name, COUNT(*) AS n FROM {from} ON {condition} \
                     GROUP BY z.zone_id, z.name ORDER BY n DESC, z.zone_id LIMIT 20"
                ),
                format!(
                    "SELECT p.parcel_id, COUNT(z.zone_id) AS n FROM {from} ON {condition} \
                     GROUP BY p.parcel_id"
                ),
            ] {
                let expected = {
                    let mut expected = vec![read(left, Region, true), read(right, Region, false)];
                    expected.sort_by(|a, b| a.0.cmp(&b.0));
                    expected
                };
                for (hints, observed) in [(&declared(), &none_observed), (&none_hints, &observed())]
                {
                    assert_eq!(reads(&sql, hints, observed), expected, "{sql}");
                    assert_eq!(orientation(&sql, hints, observed), "region_region", "{sql}");
                }
            }
        }
    }
}

/// One side decided a region and the other observed without Points (or the
/// reverse): still two region sides. Nothing decided: the stage observes
/// both sides, resident.
#[test]
fn region_sides_from_mixed_evidence_and_undecided_sides() {
    let sql = "SELECT z.zone_id, COUNT(*) AS n FROM parcels p JOIN zones z \
               ON ST_Intersects(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area)) \
               GROUP BY z.zone_id";
    let parcels_declared = masks(&[("parcels", "boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON)]);
    let mut zones_observed = observed();
    zones_observed.retain(|(input, _), _| input == "zones");
    assert_eq!(
        reads(sql, &parcels_declared, &zones_observed),
        [read("parcels", Region, true), read("zones", Region, false)]
    );
    // Undecided: both sides decode with the family-discovering decode and
    // stay resident; grouping keys alone make the parcels the Point side.
    let undecided = "SELECT COUNT(*) AS n FROM parcels p JOIN zones z \
                     ON ST_Intersects(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area))";
    assert_eq!(
        reads(undecided, &GeometryHints::new(), &ObservedFamilies::new()),
        [
            ("parcels".to_owned(), Some(Any), false),
            ("zones".to_owned(), Some(Any), false)
        ]
    );
    assert_eq!(
        reads(sql, &GeometryHints::new(), &ObservedFamilies::new()),
        [read("parcels", Point, true), read("zones", Region, false)]
    );
}

/// A Point column joined with a region column is still the point×region
/// join, and its Point side streams.
#[test]
fn a_point_side_beside_region_tables_is_unchanged() {
    let sql = "SELECT z.zone_id, COUNT(*) AS n FROM rides r JOIN zones z \
               ON ST_Intersects(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(z.area)) \
               GROUP BY z.zone_id";
    assert_eq!(
        reads(sql, &declared(), &ObservedFamilies::new()),
        [read("rides", Point, true), read("zones", Region, false)]
    );
}

/// ST_Contains, ST_Within, ST_Covers and ST_CoveredBy over two decided
/// region sides plan exactly as ST_Intersects: a SPATIAL_JOIN of two region
/// sides in either operand order (the stage takes the converse for a
/// resident first operand), the left input streaming. So does ST_DWithin
/// over two region columns (its boxes expanded by the radius).
#[test]
fn directional_predicates_over_two_region_sides_join() {
    let p = "ST_GeomFromWKB(p.boundary)";
    let z = "ST_GeomFromWKB(z.area)";
    for predicate in ["ST_Within", "ST_Contains", "ST_Covers", "ST_CoveredBy"] {
        for (from, left, right) in [
            ("parcels p JOIN zones z", "parcels", "zones"),
            ("zones z LEFT JOIN parcels p", "zones", "parcels"),
        ] {
            for condition in [
                format!("{predicate}({p}, {z})"),
                format!("{predicate}({z}, {p}) AND p.parcel_id <> z.zone_id"),
            ] {
                let sql = format!(
                    "SELECT z.zone_id, COUNT(*) AS n FROM {from} ON {condition} GROUP BY z.zone_id"
                );
                let mut expected = vec![read(left, Region, true), read(right, Region, false)];
                expected.sort_by(|a, b| a.0.cmp(&b.0));
                for (hints, observed) in [
                    (&declared(), &ObservedFamilies::new()),
                    (&GeometryHints::new(), &observed()),
                ] {
                    assert_eq!(reads(&sql, hints, observed), expected, "{sql}");
                    assert_eq!(orientation(&sql, hints, observed), "region_region", "{sql}");
                }
            }
        }
    }
    let sql = "SELECT COUNT(*) AS n FROM parcels p JOIN zones z \
               ON ST_DWithin(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area), 1.0)";
    for (hints, observed) in [
        (&declared(), &ObservedFamilies::new()),
        (&GeometryHints::new(), &observed()),
    ] {
        assert_eq!(
            reads(sql, hints, observed),
            [read("parcels", Region, true), read("zones", Region, false)],
            "{sql}"
        );
        assert_eq!(orientation(sql, hints, observed), "region_region", "{sql}");
    }
}

#[test]
fn an_operand_declared_only_multi_point_or_multi_line_is_refused_when_planned() {
    for (mask, names) in [
        (
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            "MultiLineString",
        ),
        (CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, "MultiPoint"),
        (
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            "MultiPoint|MultiLineString",
        ),
    ] {
        let mut hints = declared();
        hints.insert(("parcels".into(), "boundary".into()), mask);
        for predicate in ["ST_Intersects", "ST_Within", "ST_Contains"] {
            for sql in [
                format!(
                    "SELECT COUNT(*) AS n FROM parcels p JOIN zones z \
                     ON {predicate}(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area))"
                ),
                format!(
                    "SELECT COUNT(*) AS n FROM zones z LEFT JOIN parcels p \
                     ON {predicate}(ST_GeomFromWKB(z.area), ST_GeomFromWKB(p.boundary))"
                ),
                format!(
                    "SELECT COUNT(*) AS n FROM rides r JOIN parcels p \
                     ON {predicate}(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(p.boundary))"
                ),
                format!(
                    "SELECT p.parcel_id, z.zone_id FROM parcels p JOIN zones z \
                     ON {predicate}(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area)) \
                     ORDER BY p.parcel_id, z.zone_id"
                ),
            ] {
                let error = plan(&sql, &hints, &ObservedFamilies::new(), Fusion::Enabled)
                    .err()
                    .unwrap_or_else(|| panic!("planned: {sql}"));
                assert_lowering_refusal(&error);
                let message = error.to_string();
                assert!(
                    message.contains(&format!("parcels.boundary is declared {mask:#x} ({names})")),
                    "{error}"
                );
                assert!(
                    message.contains("a spatial join operand is a Point, LineString, Polygon or MultiPolygon geometry"),
                    "{error}"
                );
            }
        }
    }
    // Shapes that need not decode every row of the declared Read plan, and
    // the rows they do decode decide: a filtered side (the filter keeps no
    // row here), a LIMIT above the join (LIMIT 0 decodes none), a semi-join,
    // and a region self-join of a filtered relation.
    let mut hints = declared();
    hints.insert(
        ("parcels".into(), "boundary".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
    );
    for sql in [
        "SELECT COUNT(*) AS n FROM (SELECT * FROM parcels WHERE parcel_id < 0) p \
         JOIN zones z ON ST_Intersects(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area))",
        "SELECT p.parcel_id, z.zone_id FROM parcels p JOIN zones z \
         ON ST_Intersects(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area)) LIMIT 0",
        "SELECT z.zone_id FROM zones z WHERE EXISTS (SELECT 1 FROM parcels p \
         WHERE ST_Intersects(ST_GeomFromWKB(z.area), ST_GeomFromWKB(p.boundary)))",
        "WITH c AS (SELECT * FROM parcels WHERE parcel_id < 0 AND parcel_id > 0) \
         SELECT a.parcel_id, b.parcel_id, \
         ST_Area(ST_Intersection(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))) \
         FROM c a JOIN c b ON a.parcel_id < b.parcel_id \
         AND ST_Intersects(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            plan(sql, &hints, &ObservedFamilies::new(), fusion)
                .unwrap_or_else(|e| panic!("{sql} ({fusion:?}): {e}"));
        }
    }
    // The same region self-join over every row of the Read refuses.
    let sql = "SELECT a.parcel_id, b.parcel_id, \
               ST_Area(ST_Intersection(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))) \
               FROM parcels a JOIN parcels b ON a.parcel_id < b.parcel_id \
               AND ST_Intersects(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let error = plan(sql, &hints, &ObservedFamilies::new(), fusion)
            .err()
            .unwrap_or_else(|| panic!("planned ({fusion:?}): {sql}"));
        assert_lowering_refusal(&error);
        assert!(
            error
                .to_string()
                .contains("parcels.boundary is declared 0x8 (MultiPoint)"),
            "{fusion:?}: {error}"
        );
    }
    // A declaration that also allows an executable family still plans: its
    // rows are checked by the decode.
    let mut hints = declared();
    hints.insert(
        ("parcels".into(), "boundary".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
    );
    let sql = "SELECT COUNT(*) AS n FROM parcels p JOIN zones z \
               ON ST_Within(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area))";
    assert!(plan(sql, &hints, &ObservedFamilies::new(), Fusion::Enabled).is_ok());
}

const TOPOLOGY: [&str; 6] = [
    "ST_Intersects",
    "ST_Contains",
    "ST_Within",
    "ST_Covers",
    "ST_CoveredBy",
    "ST_Touches",
];

/// (implementation, orientation) of every join stage of a plan.
fn joins(sql: &str, hints: &GeometryHints, fusion: Fusion) -> Vec<(I, String)> {
    let planned =
        plan(sql, hints, &ObservedFamilies::new(), fusion).unwrap_or_else(|e| panic!("{sql}: {e}"));
    planned
        .selection()
        .stage_plan()
        .unwrap()
        .stages
        .iter()
        .filter(|s| s.implementation == I::SpatialJoin)
        .map(|s| {
            (
                s.implementation,
                s.parameters.get("orientation").cloned().unwrap_or_default(),
            )
        })
        .collect()
}

/// A self-join of one region column under every topology predicate,
/// keyless, keyed by a strict key comparison or LEFT, is one region×region
/// SPATIAL_JOIN, with or without fused regions: of two decided region sides
/// when the column is declared, observed (both decodes family-discovering,
/// nothing streamed) when it is not. The area of each pair's intersection is
/// measured without the overlay under every predicate.
#[test]
fn a_region_self_join_is_a_spatial_join_under_every_topology_predicate() {
    let undeclared = GeometryHints::new();
    for predicate in TOPOLOGY {
        let on = format!("{predicate}(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))");
        for sql in [
            format!("SELECT a.parcel_id, b.parcel_id FROM parcels a JOIN parcels b ON {on}"),
            format!(
                "SELECT a.parcel_id, b.parcel_id FROM parcels a JOIN parcels b \
                 ON a.parcel_id < b.parcel_id AND {on}"
            ),
            format!(
                "SELECT a.parcel_id, COUNT(b.parcel_id) AS n FROM parcels a \
                 LEFT JOIN parcels b ON {on} GROUP BY a.parcel_id"
            ),
        ] {
            for (hints, orientation) in [(&declared(), "region_region"), (&undeclared, "observed")]
            {
                let want = vec![(I::SpatialJoin, orientation.to_owned())];
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    assert_eq!(joins(&sql, hints, fusion), want, "{sql}");
                }
            }
            let family = |hints: &GeometryHints| {
                reads(&sql, hints, &ObservedFamilies::new())
                    .into_iter()
                    .map(|(_, family, streamed)| (family, streamed))
                    .collect::<Vec<_>>()
            };
            assert_eq!(family(&declared()), vec![(Some(Region), false); 2], "{sql}");
            assert_eq!(family(&undeclared), vec![(Some(Any), false); 2], "{sql}");
        }
        let sql = format!(
            "SELECT a.parcel_id, b.parcel_id, \
             ST_Area(ST_Intersection(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))) AS x \
             FROM parcels a JOIN parcels b ON a.parcel_id < b.parcel_id AND {on}"
        );
        let planned = plan(&sql, &declared(), &ObservedFamilies::new(), Fusion::Enabled)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let facts = cugeo_geometry_cases::native_stage_facts(&planned.descriptor().descriptor())
            .unwrap_or_else(|refusal| panic!("{sql}: {refusal}"));
        assert!(
            facts.iter().any(|fact| fact.fact == "overlap_areas"),
            "{sql}: {facts:?}"
        );
    }
}

/// A join whose region operand is derived row-locally from another join's
/// PAIRS (a three-way join) is a region×region SPATIAL_JOIN probing with
/// those pairs against a resident region side, under every topology
/// predicate and whichever join comes first: a point×region join, a region
/// self-join (whose column query-shape evidence never makes a Point) or a
/// region×region join.
#[test]
fn a_region_side_from_another_joins_pairs_joins_a_resident_region_side() {
    let undeclared = GeometryHints::new();
    for predicate in TOPOLOGY {
        let second = format!("{predicate}(ST_GeomFromWKB(b.boundary), ST_GeomFromWKB(z.area))");
        for sql in [
            format!(
                "SELECT r.ride_id, z.zone_id FROM rides r JOIN parcels b \
                 ON ST_Within(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(b.boundary)) \
                 JOIN zones z ON {second}"
            ),
            format!(
                "SELECT a.parcel_id, z.zone_id FROM parcels a JOIN parcels b \
                 ON ST_Intersects(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary)) \
                 JOIN zones z ON {second}"
            ),
            format!(
                "SELECT y.zone_id, z.zone_id FROM zones y JOIN parcels b \
                 ON ST_Covers(ST_GeomFromWKB(y.area), ST_GeomFromWKB(b.boundary)) \
                 JOIN zones z ON {second}"
            ),
        ] {
            for hints in [&declared(), &undeclared] {
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    let stages = joins(&sql, hints, fusion);
                    assert_eq!(stages.len(), 2, "{sql}: {stages:?}");
                    assert!(
                        stages.iter().all(|(i, _)| *i == I::SpatialJoin),
                        "{sql}: {stages:?}"
                    );
                    // Undeclared, the first join's direction may make
                    // the shared column a speculated Point side (the data
                    // refutes that at the decode and the adapter plans
                    // again); declared, both sides are regions.
                    if !hints.is_empty() {
                        assert_eq!(stages[1].1, "region_region", "{sql}: {stages:?}");
                    }
                }
            }
        }
    }
}

/// Parquet statistics of every row group that bound an operand to
/// MultiPoint/MultiLineString (no executable join family) refuse the join
/// when planned, as the same declaration does; statistics that miss a row
/// group bound nothing and leave the rows to the decode.
#[test]
fn an_operand_observed_only_multi_point_or_multi_line_is_refused_when_planned() {
    for (mask, names) in [
        (
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            "MultiLineString",
        ),
        (CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, "MultiPoint"),
    ] {
        for coverage in [ObservedCoverage::Complete, ObservedCoverage::Partial] {
            let observed: ObservedFamilies = [(
                ("parcels".to_owned(), "boundary".to_owned()),
                ObservedFamily {
                    axes_mask: 0,
                    mask,
                    coverage,
                    refuted: false,
                },
            )]
            .into_iter()
            .collect();
            for sql in [
                "SELECT COUNT(*) AS n FROM parcels p JOIN zones z \
                 ON ST_Intersects(ST_GeomFromWKB(p.boundary), ST_GeomFromWKB(z.area))",
                "SELECT COUNT(*) AS n FROM parcels a JOIN parcels b \
                 ON ST_Intersects(ST_GeomFromWKB(a.boundary), ST_GeomFromWKB(b.boundary))",
                "SELECT COUNT(*) AS n FROM rides r JOIN parcels p \
                 ON ST_Within(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(p.boundary))",
            ] {
                let result = plan(sql, &GeometryHints::new(), &observed, Fusion::Enabled);
                if coverage == ObservedCoverage::Partial {
                    assert!(result.is_ok(), "{sql}: {result:?}", result = result.err());
                    continue;
                }
                let error = result.err().unwrap_or_else(|| panic!("planned: {sql}"));
                assert_lowering_refusal(&error);
                assert!(
                    error.to_string().contains(&format!(
                        "parcels.boundary holds only {mask:#x} ({names}) by the Parquet \
                         statistics of every row group"
                    )),
                    "{error}"
                );
            }
        }
    }
}

/// A per-row region column filtered by any topology predicate against a
/// constant region, in either operand order, plans with the column decoded
/// as regions and its Read streamed (the stage pairs each chunk's rows with
/// the constant through a region-pair cursor); a per-row Point column takes
/// ST_Touches against a constant region too, and a region column plans
/// against a constant Point (indexed as a single-vertex row) the same way.
#[test]
fn topology_filters_against_a_constant_region_plan() {
    let constant = "ST_GeomFromText('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))')";
    let area = "ST_GeomFromWKB(z.area)";
    for predicate in TOPOLOGY {
        for condition in [
            format!("{predicate}({area}, {constant})"),
            format!("{predicate}({constant}, {area})"),
        ] {
            let sql = format!("SELECT z.zone_id FROM zones z WHERE {condition}");
            for (hints, observed) in [
                (&declared(), &ObservedFamilies::new()),
                (&GeometryHints::new(), &observed()),
            ] {
                assert_eq!(
                    reads(&sql, hints, observed),
                    [read("zones", Region, true)],
                    "{sql}"
                );
            }
        }
    }
    let sql = format!(
        "SELECT COUNT(*) AS n FROM rides r WHERE ST_Touches(ST_GeomFromWKB(r.origin), {constant})"
    );
    assert_eq!(
        reads(&sql, &declared(), &ObservedFamilies::new()),
        [read("rides", Point, true)],
        "{sql}"
    );
    for predicate in TOPOLOGY {
        let sql = format!(
            "SELECT z.zone_id FROM zones z WHERE {predicate}({area}, ST_GeomFromText('POINT(1 1)'))"
        );
        assert_eq!(
            reads(&sql, &declared(), &ObservedFamilies::new()),
            [read("zones", Region, true)],
            "{sql}"
        );
    }
}

/// A topology predicate whose operands are one per-row column against
/// itself, or two geometry columns of one row, is evaluated row by row in
/// the Read's stage, as a projected value, a filter or a join conjunct
/// beside an equality key or a spatial join predicate, over whichever
/// families the column holds: declared or observed region rows decode as
/// regions and Point rows as Points, the single Read streaming either way,
/// and an undecided column decodes as
/// Points (a decode that meets another family replans with the families it
/// observed). A column declared to hold only MultiPoint is refused when
/// planned.
#[test]
fn a_topology_predicate_of_one_column_against_itself_plans_per_row() {
    let boundary = "ST_GeomFromWKB(p.boundary)";
    let origin = "ST_GeomFromWKB(r.origin)";
    for predicate in TOPOLOGY {
        for sql in [
            format!("SELECT p.parcel_id, {predicate}({boundary}, {boundary}) AS v FROM parcels p"),
            format!("SELECT p.parcel_id FROM parcels p WHERE {predicate}({boundary}, {boundary})"),
        ] {
            for (hints, observed, family) in [
                (declared(), ObservedFamilies::new(), Region),
                (GeometryHints::new(), observed(), Region),
            ] {
                assert_eq!(
                    reads(&sql, &hints, &observed),
                    [read("parcels", family, true)],
                    "{sql}"
                );
            }
            assert_eq!(
                reads(&sql, &GeometryHints::new(), &ObservedFamilies::new()),
                [read("parcels", Point, true)],
                "{sql}"
            );
        }
        let sql = format!("SELECT r.ride_id, {predicate}({origin}, {origin}) AS v FROM rides r");
        assert_eq!(
            reads(&sql, &declared(), &ObservedFamilies::new()),
            [read("rides", Point, true)],
            "{sql}"
        );
        let sql = format!(
            "SELECT p.parcel_id, {predicate}(ST_GeomFromWKB(q.boundary), {boundary}) AS v \
             FROM parcels p JOIN parcels q ON p.parcel_id = q.parcel_id"
        );
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            plan(&sql, &declared(), &ObservedFamilies::new(), fusion)
                .unwrap_or_else(|e| panic!("{sql} ({fusion:?}): {e}"));
        }
        // A join conjunct of one column against itself, beside an equality
        // key or a spatial join predicate, INNER or LEFT.
        for sql in [
            format!(
                "SELECT p.parcel_id, q.parcel_id FROM parcels p JOIN parcels q \
                 ON p.parcel_id = q.parcel_id AND {predicate}({boundary}, {boundary})"
            ),
            format!(
                "SELECT p.parcel_id, z.zone_id FROM parcels p LEFT JOIN zones z \
                 ON p.parcel_id = z.zone_id AND {predicate}(ST_GeomFromWKB(z.area), ST_GeomFromWKB(z.area))"
            ),
            format!(
                "SELECT p.parcel_id, z.zone_id FROM parcels p JOIN zones z \
                 ON ST_Intersects({boundary}, ST_GeomFromWKB(z.area)) AND {predicate}({boundary}, {boundary})"
            ),
        ] {
            for (hints, observed) in [
                (declared(), ObservedFamilies::new()),
                (GeometryHints::new(), observed()),
                (GeometryHints::new(), ObservedFamilies::new()),
            ] {
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    plan(&sql, &hints, &observed, fusion)
                        .unwrap_or_else(|e| panic!("{sql} ({fusion:?}): {e}"));
                }
            }
        }
    }
    let mut hints = declared();
    hints.insert(
        ("parcels".into(), "boundary".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
    );
    let sql =
        format!("SELECT p.parcel_id, ST_Intersects({boundary}, {boundary}) AS v FROM parcels p");
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let error = plan(&sql, &hints, &ObservedFamilies::new(), fusion)
            .err()
            .unwrap_or_else(|| panic!("planned ({fusion:?}): {sql}"));
        assert_lowering_refusal(&error);
        let message = error.to_string();
        assert!(
            message.contains("parcels.boundary is declared 0x8 (MultiPoint)"),
            "{error}"
        );
        assert!(
            message.contains("a per-pair topology predicate pairs Point, LineString, Polygon and MultiPolygon operands"),
            "{error}"
        );
    }
}

/// What makes `parcels.boundary` a region column, with the other columns
/// declared: a declaration of Polygon, of LineString, Polygon and
/// MultiPolygon, or of MultiPolygon (none admits a Point); statistics
/// admitting no Point; and the observation the adapter plans with after a
/// Polygon row refuted the assumed Point decode of an undeclared column.
fn region_evidence() -> Vec<(GeometryHints, ObservedFamilies)> {
    let mut others = declared();
    others.remove(&("parcels".to_owned(), "boundary".to_owned()));
    let declaring = |mask: u32| {
        let mut hints = others.clone();
        hints.insert(("parcels".into(), "boundary".into()), mask);
        (hints, ObservedFamilies::new())
    };
    let observing = |coverage: ObservedCoverage, refuted: bool| {
        let observed = [(
            ("parcels".to_owned(), "boundary".to_owned()),
            ObservedFamily {
                axes_mask: 0,
                mask: CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                coverage,
                refuted,
            },
        )]
        .into_iter()
        .collect();
        (others.clone(), observed)
    };
    vec![
        declaring(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        declaring(
            CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
                | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
                | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
        declaring(CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON),
        observing(ObservedCoverage::Complete, false),
        observing(ObservedCoverage::Partial, true),
    ]
}

/// ST_Buffer results of the other input: of a region column, and of a Point
/// column.
const BUFFERED: [(&str, &str); 2] = [
    ("zones z", "ST_Buffer(ST_GeomFromWKB(z.area), 1.0)"),
    ("rides z", "ST_Buffer(ST_GeomFromWKB(z.origin), 0.5)"),
];

/// A region column against an ST_Buffer result of the other input pairs as
/// two region operands under every topology predicate, in either operand
/// order, in INNER, LEFT, EXISTS and NOT EXISTS joins with either input
/// preserved, whatever evidence makes it a region column: one SPATIAL_JOIN,
/// with the column decoded as regions, never as Points, and streamed as the
/// probe side while the computed side is resident.
#[test]
fn a_region_column_joins_a_buffered_operand_as_two_regions() {
    let boundary = "ST_GeomFromWKB(p.boundary)";
    for (hints, observed) in region_evidence() {
        for (table, buffered) in BUFFERED {
            let mut statements = Vec::new();
            for predicate in TOPOLOGY {
                for call in [
                    format!("{predicate}({boundary}, {buffered})"),
                    format!("{predicate}({buffered}, {boundary})"),
                ] {
                    statements.push(format!(
                        "SELECT p.parcel_id FROM parcels p JOIN {table} ON {call}"
                    ));
                }
            }
            let call = format!("ST_Intersects({boundary}, {buffered})");
            statements.extend([
                format!("SELECT p.parcel_id FROM parcels p LEFT JOIN {table} ON {call}"),
                format!("SELECT p.parcel_id FROM parcels p WHERE EXISTS (SELECT 1 FROM {table} WHERE {call})"),
                format!("SELECT p.parcel_id FROM parcels p WHERE NOT EXISTS (SELECT 1 FROM {table} WHERE {call})"),
                format!("SELECT z.* FROM {table} LEFT JOIN parcels p ON {call}"),
                format!("SELECT z.* FROM {table} WHERE EXISTS (SELECT 1 FROM parcels p WHERE {call})"),
                format!("SELECT z.* FROM {table} WHERE NOT EXISTS (SELECT 1 FROM parcels p WHERE {call})"),
            ]);
            for sql in statements {
                let label = format!("{sql} {hints:?} {observed:?}");
                let reads = reads(&sql, &hints, &observed);
                assert!(reads.contains(&read("parcels", Region, true)), "{label}");
                assert!(
                    reads
                        .iter()
                        .all(|(input, _, streamed)| input == "parcels" || !streamed),
                    "{label}"
                );
                let planned = plan(&sql, &hints, &observed, Fusion::Enabled).unwrap();
                let stages = &planned.selection().stage_plan().unwrap().stages;
                assert_eq!(
                    stages
                        .iter()
                        .filter(|stage| stage.implementation == I::SpatialJoin)
                        .count(),
                    1,
                    "{label}"
                );
            }
        }
    }
}

/// A region column against a constant ST_Buffer result plans per row under
/// every topology predicate, in either operand order, with the column
/// decoded as regions and streamed: only per-row work reads it.
#[test]
fn a_region_column_against_a_constant_buffer_plans_per_row() {
    let boundary = "ST_GeomFromWKB(p.boundary)";
    let buffered = "ST_Buffer(ST_GeomFromText('POINT(0 0)'), 120.0)";
    for (hints, observed) in region_evidence() {
        for predicate in TOPOLOGY {
            for call in [
                format!("{predicate}({boundary}, {buffered})"),
                format!("{predicate}({buffered}, {boundary})"),
            ] {
                let sql = format!("SELECT p.parcel_id FROM parcels p WHERE {call}");
                assert_eq!(
                    reads(&sql, &hints, &observed),
                    [read("parcels", Region, true)],
                    "{sql} {hints:?} {observed:?}"
                );
            }
        }
    }
}

/// Against an ST_Buffer result, a column declared to hold only MultiPoint
/// or MultiLineString is refused when planned, as against a region column;
/// against a constant buffer, so is a column declared to hold only
/// MultiPoint, MultiLineString or GeometryCollection, or bound by statistics
/// to MultiPoint, filtered or projected, in either operand order; a column
/// no evidence decides keeps the assumed per-row Point decode (a refuted
/// decode replans as a region column, above). Intersects admits an envelope
/// whose result type leaves its row family undecided.
#[test]
fn buffered_join_operands_outside_the_region_pairs_are_refused_or_assumed() {
    let boundary = "ST_GeomFromWKB(p.boundary)";
    let constant = "ST_Buffer(ST_GeomFromText('POINT(0 0)'), 120.0)";
    let mut undeclared = declared();
    undeclared.remove(&("parcels".to_owned(), "boundary".to_owned()));
    let mut evidence: Vec<(GeometryHints, ObservedFamilies, String)> = [
        (CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, "MultiPoint"),
        (
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            "MultiLineString",
        ),
        (
            CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
            "GeometryCollection",
        ),
    ]
    .into_iter()
    .map(|(mask, names)| {
        let mut hints = declared();
        hints.insert(("parcels".into(), "boundary".into()), mask);
        (
            hints,
            ObservedFamilies::new(),
            format!("parcels.boundary is declared {mask:#x} ({names})"),
        )
    })
    .collect();
    evidence.push((
        undeclared.clone(),
        [(
            ("parcels".to_owned(), "boundary".to_owned()),
            ObservedFamily {
                axes_mask: 0,
                mask: CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
                coverage: ObservedCoverage::Complete,
                refuted: false,
            },
        )]
        .into_iter()
        .collect(),
        "parcels.boundary holds only 0x8 (MultiPoint) by the Parquet statistics of every row group"
            .to_owned(),
    ));
    for (hints, observed, named) in &evidence {
        for call in [
            format!("ST_Intersects({boundary}, {constant})"),
            format!("ST_Contains({constant}, {boundary})"),
        ] {
            for sql in [
                format!("SELECT p.parcel_id FROM parcels p WHERE {call}"),
                format!("SELECT p.parcel_id, {call} FROM parcels p"),
            ] {
                let error = plan(&sql, hints, observed, Fusion::Enabled)
                    .err()
                    .unwrap_or_else(|| panic!("planned: {sql} {hints:?} {observed:?}"));
                assert_lowering_refusal(&error);
                assert!(error.to_string().contains(named.as_str()), "{error}");
            }
        }
    }
    for (mask, names) in [
        (
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
            "MultiLineString",
        ),
        (CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, "MultiPoint"),
    ] {
        let mut hints = declared();
        hints.insert(("parcels".into(), "boundary".into()), mask);
        for (table, buffered) in BUFFERED {
            let sql = format!(
                "SELECT p.parcel_id FROM parcels p JOIN {table} ON ST_Intersects({boundary}, {buffered})"
            );
            let error = plan(&sql, &hints, &ObservedFamilies::new(), Fusion::Enabled)
                .err()
                .unwrap_or_else(|| panic!("planned: {sql}"));
            assert_lowering_refusal(&error);
            let message = error.to_string();
            assert!(
                message.contains(&format!("parcels.boundary is declared {mask:#x} ({names})"))
                    && message.contains(
                        "a spatial join operand is a Point, LineString, Polygon or MultiPolygon geometry"
                    ),
                "{error}"
            );
        }
    }
    for (table, buffered) in BUFFERED {
        let sql = format!(
            "SELECT p.parcel_id FROM parcels p JOIN {table} ON ST_Intersects({boundary}, {buffered})"
        );
        assert!(
            reads(&sql, &undeclared, &ObservedFamilies::new())
                .contains(&read("parcels", Point, true)),
            "{sql}"
        );
    }
    let sql = format!(
        "SELECT p.parcel_id FROM parcels p JOIN zones z \
         ON ST_Intersects({boundary}, ST_Envelope(ST_GeomFromWKB(z.area)))"
    );
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        plan(&sql, &declared(), &ObservedFamilies::new(), fusion)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
    }
}
