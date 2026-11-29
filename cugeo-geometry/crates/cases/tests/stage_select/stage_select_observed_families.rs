// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement::{self, Any, Point, Region},
        Fusion, GeometryHints, ObservedCoverage, ObservedFamilies, ObservedFamily, SelectOptions,
        Selection, StageImplementation as I,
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

/// Rides with two WKB columns, depots with one, zones with a WKB boundary;
/// nothing declares a family.
fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            {
                let columns: Vec<_> = (vec![
                    SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin", ValueType::binary(true)),
                    SqlColumnSchema::new("dest", ValueType::binary(true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "rides",
                    "rides",
                    "rides-rows",
                    columns,
                    source_types,
                )
            },
            {
                let columns: Vec<_> = (vec![
                    SqlColumnSchema::new("depot_id", ValueType::int64(false)),
                    SqlColumnSchema::new("site", ValueType::binary(true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "depots",
                    "depots",
                    "depots-rows",
                    columns,
                    source_types,
                )
            },
            {
                let columns: Vec<_> = (vec![
                    SqlColumnSchema::new("zone_id", ValueType::int64(false)),
                    SqlColumnSchema::new("boundary", ValueType::binary(true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "zones",
                    "zones",
                    "zones-rows",
                    columns,
                    source_types,
                )
            },
        ])
        .unwrap();
    catalog
}

fn observation(mask: u32, coverage: ObservedCoverage) -> ObservedFamily {
    ObservedFamily {
        axes_mask: 0,
        mask,
        coverage,
        refuted: false,
    }
}

#[test]
fn complete_xy_point_observation_is_checked_physical_read_evidence() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY, CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD,
    };
    let sql = "SELECT ride_id,ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(dest)))) AS area FROM rides GROUP BY ride_id ORDER BY area DESC,ride_id LIMIT 3";
    for (coverage, axes_mask, refuted, checked) in [
        (ObservedCoverage::Complete, 1, false, true),
        (ObservedCoverage::Partial, 1, false, false),
        (ObservedCoverage::Complete, 0, false, false),
        (ObservedCoverage::Complete, 2, false, false),
        (ObservedCoverage::Complete, 3, true, false),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut config = FileQueryConfig::new(catalog());
            config.select = SelectOptions::stage_route(fusion);
            config.observed_families.insert(
                ("rides".into(), "dest".into()),
                ObservedFamily {
                    mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                    axes_mask,
                    coverage,
                    refuted,
                },
            );
            let planned = plan_file_query(
                sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] },
            )
            .unwrap();
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            let Selection::Stage(stage) = planned.selection() else {
                panic!("stage");
            };
            assert_eq!(stage.inputs[0].checked_point_xy("dest"), checked);
            assert_eq!(stage.inputs[0].program_decoded.contains("dest"), !checked);
            let descriptor = planned.descriptor();
            let facts: Vec<_> = descriptor
                .semantics()
                .iter()
                .filter(|record| {
                    record.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD && record.arguments[7] != 0
                })
                .collect();
            assert_eq!(facts.len(), usize::from(checked));
            assert!(facts
                .iter()
                .all(|record| record.arguments[7] == CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY));
            if checked {
                let raw_sql = sql.replacen("SELECT ride_id,", "SELECT ride_id,COUNT(dest),", 1);
                let raw = plan_file_query(
                    &raw_sql,
                    &config,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] },
                )
                .unwrap();
                cugeo_geometry_cases::assert_native_admits(&raw_sql, &raw);
                let Selection::Stage(stage) = raw.selection() else {
                    panic!("stage");
                };
                assert!(!stage.inputs[0].checked_point_xy("dest"));
                assert!(stage.inputs[0].program_decoded.contains("dest"));
            }
        }
    }
}

/// What the SpatialBench statistics show: Point columns, and a region column
/// whose big-endian Polygon..MultiPolygon range admits multi-part families.
fn statistics(coverage: ObservedCoverage) -> ObservedFamilies {
    let zone_like = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT
        | cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING
        | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    [
        ("rides", "origin", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("rides", "dest", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("depots", "site", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("zones", "boundary", zone_like),
    ]
    .into_iter()
    .map(|(input, column, mask)| {
        (
            (input.to_owned(), column.to_owned()),
            observation(mask, coverage),
        )
    })
    .collect()
}

fn with(
    observed: &ObservedFamilies,
    key: (&str, &str),
    family: ObservedFamily,
) -> ObservedFamilies {
    let mut observed = observed.clone();
    observed.insert((key.0.to_owned(), key.1.to_owned()), family);
    observed
}

fn select(sql: &str, hints: &GeometryHints, observed: &ObservedFamilies) -> Selection {
    let [fused, _unfused] = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog());
        config.geometry_hints = hints.clone();
        config.observed_families = observed.clone();
        config.select = SelectOptions::stage_route(fusion);
        let planned = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        planned.selection().clone()
    });
    fused
}

fn implementations(selection: &Selection) -> Vec<I> {
    selection
        .stage_plan()
        .map(|plan| plan.stages.iter().map(|s| s.implementation).collect())
        .unwrap_or_default()
}

/// (input, uniform family, streamed, partitionable) of every Read that
/// decodes geometry, sorted.
fn reads(selection: &Selection) -> Vec<(String, Option<FamilyRequirement>, bool, bool)> {
    let plan = selection
        .stage_plan()
        .unwrap_or_else(|| panic!("not a stage plan: {}", selection.explain_json()));
    let mut reads: Vec<_> = plan
        .inputs
        .iter()
        .filter(|read| !read.families.is_empty())
        .map(|read| {
            (
                read.input.clone(),
                read.uniform(),
                read.streamed,
                plan.partitionable(&read.input),
            )
        })
        .collect();
    reads.sort_by(|a, b| a.0.cmp(&b.0));
    reads
}

fn read(
    input: &str,
    family: FamilyRequirement,
    streamed: bool,
    partitionable: bool,
) -> (String, Option<FamilyRequirement>, bool, bool) {
    (input.to_owned(), Some(family), streamed, partitionable)
}

/// The observed evidence EXPLAIN lists: (input, column, family, coverage).
fn evidence(selection: &Selection) -> Vec<(String, String, &'static str, ObservedCoverage)> {
    let mut evidence: Vec<_> = selection
        .stage_plan()
        .unwrap()
        .inputs
        .iter()
        .flat_map(|read| {
            read.observed.iter().map(|(column, evidence)| {
                (
                    read.input.clone(),
                    column.clone(),
                    evidence.family,
                    evidence.observed.coverage,
                )
            })
        })
        .collect();
    evidence.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    evidence
}

/// A keyless Point x Point ST_DWithin join over undeclared columns: no query
/// evidence decides its operands, so without observations both sides decode
/// with `Any` and stay resident. Observed Points (complete or partial
/// statistics) make it the grid join of two Point sides: the left side
/// streams and the right side is the (partitionable) grid, in INNER and
/// LEFT forms, either operand order, with a residual, a NULL radius,
/// distances and grouping around it, and in another column of the same
/// table.
#[test]
fn observed_points_stream_and_partition_a_point_dwithin_join() {
    let none = ObservedFamilies::new();
    let site = "ST_GeomFromWKB(d.site)";
    for column in ["origin", "dest"] {
        let point = format!("ST_GeomFromWKB(p.{column})");
        for (from, left, right) in [
            ("rides p JOIN depots d", "rides", "depots"),
            ("depots d JOIN rides p", "depots", "rides"),
            ("rides p LEFT JOIN depots d", "rides", "depots"),
        ] {
            for condition in [
                format!("ST_DWithin({point}, {site}, 10.0)"),
                format!("ST_DWithin({site}, {point}, 0.0)"),
                format!("ST_DWithin({point}, {site}, 2.5) AND p.ride_id > d.depot_id"),
                format!("ST_DWithin({site}, {point}, CAST(NULL AS DOUBLE PRECISION))"),
            ] {
                for sql in [
                    format!("SELECT COUNT(*) AS n FROM {from} ON {condition}"),
                    format!(
                        "SELECT p.ride_id, d.depot_id, ST_Distance({point}, {site}) AS m \
                         FROM {from} ON {condition} WHERE p.ride_id > 3"
                    ),
                    format!(
                        "SELECT d.depot_id, COUNT(p.ride_id) AS n FROM {from} ON {condition} \
                         GROUP BY d.depot_id ORDER BY n DESC, d.depot_id LIMIT 5"
                    ),
                ] {
                    // Grouping by the depot key alone decides the depot as
                    // the region side; nothing else decides these joins.
                    let undecided = select(&sql, &GeometryHints::new(), &none);
                    assert!(
                        sql.contains("GROUP BY")
                            || reads(&undecided).iter().all(|(_, family, streamed, _)| {
                                *family == Some(Any) && !streamed
                            }),
                        "{sql}: {:?}",
                        reads(&undecided)
                    );
                    for coverage in [ObservedCoverage::Complete, ObservedCoverage::Partial] {
                        let selection = select(&sql, &GeometryHints::new(), &statistics(coverage));
                        assert!(
                            implementations(&selection).contains(&I::SpatialJoin),
                            "{sql}"
                        );
                        assert_eq!(
                            reads(&selection),
                            {
                                let mut expected = vec![
                                    read(left, Point, true, false),
                                    read(right, Point, false, true),
                                ];
                                expected.sort_by(|a, b| a.0.cmp(&b.0));
                                expected
                            },
                            "{sql}"
                        );
                        let mut expected = vec![
                            ("depots".to_owned(), "site".to_owned(), "point", coverage),
                            ("rides".to_owned(), column.to_owned(), "point", coverage),
                        ];
                        expected.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
                        assert_eq!(evidence(&selection), expected, "{sql}");
                    }
                }
            }
        }
    }
}

/// A symmetric Intersects join of undeclared columns: observed Points on one
/// side and, on the other, statistics that admit no Point (Polygons beside
/// multi-part families) decide it, so the Point side streams.
#[test]
fn observed_points_decide_a_symmetric_join() {
    let none = ObservedFamilies::new();
    for sql in [
        "SELECT COUNT(*) AS n FROM rides p JOIN zones z \
         ON ST_Intersects(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(z.boundary))",
        "SELECT z.zone_id, p.ride_id FROM zones z JOIN rides p \
         ON ST_Intersects(ST_GeomFromWKB(z.boundary), ST_GeomFromWKB(p.dest)) WHERE p.ride_id < 9",
    ] {
        let undecided = select(sql, &GeometryHints::new(), &none);
        assert!(
            reads(&undecided)
                .iter()
                .all(|(_, family, streamed, _)| *family == Some(Any) && !streamed),
            "{sql}"
        );
        let selection = select(
            sql,
            &GeometryHints::new(),
            &statistics(ObservedCoverage::Partial),
        );
        assert_eq!(
            reads(&selection),
            [
                read("rides", Point, true, false),
                read("zones", Region, false, true)
            ],
            "{sql}"
        );
        let mut sides: Vec<_> = evidence(&selection)
            .into_iter()
            .map(|(input, _, family, _)| (input, family))
            .collect();
        sides.sort();
        assert_eq!(
            sides,
            [
                ("rides".to_owned(), "point"),
                ("zones".to_owned(), "region")
            ],
            "{sql}"
        );
    }
}

/// What the data shows outranks the query's shape: a predicate written the
/// wrong way round (ST_Contains(point, region), ST_Within(region, point))
/// and grouping keys of the Point side leave the Point column on the
/// Point side, so it streams.
#[test]
fn observations_outrank_predicate_direction_and_grouping_keys() {
    let observed = statistics(ObservedCoverage::Complete);
    let observed = with(
        &observed,
        ("zones", "boundary"),
        observation(
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
            ObservedCoverage::Complete,
        ),
    );
    for sql in [
        "SELECT COUNT(*) AS n FROM rides p JOIN zones z \
         ON ST_Contains(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(z.boundary))",
        "SELECT COUNT(*) AS n FROM zones z JOIN rides p \
         ON ST_Within(ST_GeomFromWKB(z.boundary), ST_GeomFromWKB(p.origin))",
    ] {
        // Direction alone decides the ride column as the region side.
        let directed = select(sql, &GeometryHints::new(), &ObservedFamilies::new());
        assert_eq!(
            reads(&directed),
            [
                read("rides", Region, false, true),
                read("zones", Point, true, false)
            ],
            "{sql}"
        );
        let selection = select(sql, &GeometryHints::new(), &observed);
        assert_eq!(
            reads(&selection),
            [
                read("rides", Point, true, false),
                read("zones", Region, false, true)
            ],
            "{sql}"
        );
        let join = selection
            .stage_plan()
            .unwrap()
            .stages
            .iter()
            .find(|stage| stage.implementation == I::SpatialJoin)
            .unwrap();
        assert_eq!(join.parameters["point"], "rides", "{sql}");
    }
    // Grouping by the depot key would make the depot the region side.
    let sql = "SELECT d.depot_id, COUNT(p.ride_id) AS n FROM depots d LEFT JOIN rides p \
               ON ST_DWithin(ST_GeomFromWKB(d.site), ST_GeomFromWKB(p.origin), 0.5) \
               GROUP BY d.depot_id ORDER BY d.depot_id";
    let keyed = select(sql, &GeometryHints::new(), &ObservedFamilies::new());
    assert_eq!(
        reads(&keyed),
        [
            read("depots", Region, false, true),
            read("rides", Point, true, false)
        ]
    );
    // Both are observed Points: the grid join; the preserved (left) side
    // streams and the right side is the partitionable grid.
    let selection = select(sql, &GeometryHints::new(), &observed);
    assert_eq!(
        reads(&selection),
        [
            read("depots", Point, true, false),
            read("rides", Point, false, true)
        ]
    );
}

/// Declarations and operator roles outrank observations: a declared
/// Polygon column observed as Points stays a region side, and a column
/// ST_X reads stays a Point operand whatever its statistics show. Neither
/// is listed as observed evidence.
#[test]
fn declarations_and_operator_roles_outrank_observations() {
    let declared: GeometryHints = [(
        ("zones".to_owned(), "boundary".to_owned()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    )]
    .into_iter()
    .collect();
    let observed = with(
        &statistics(ObservedCoverage::Complete),
        ("zones", "boundary"),
        observation(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, ObservedCoverage::Complete),
    );
    let sql = "SELECT COUNT(*) AS n FROM rides p JOIN zones z \
               ON ST_Intersects(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(z.boundary))";
    let selection = select(sql, &declared, &observed);
    assert_eq!(
        reads(&selection),
        [
            read("rides", Point, true, false),
            read("zones", Region, false, true)
        ]
    );
    assert!(evidence(&selection)
        .iter()
        .all(|(input, ..)| input == "rides"));

    let observed = with(
        &statistics(ObservedCoverage::Complete),
        ("rides", "origin"),
        observation(
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            ObservedCoverage::Complete,
        ),
    );
    let sql = "SELECT ST_X(ST_GeomFromWKB(p.origin)) AS x FROM rides p";
    let selection = select(sql, &GeometryHints::new(), &observed);
    assert_eq!(reads(&selection), [read("rides", Point, true, false)]);
    assert!(evidence(&selection).is_empty());
}

/// Observations of Points beside other families decide nothing: Points
/// mixed with Polygons (as a refuted observation is after its decode met a
/// Polygon) and nothing observed at all plan exactly alike. An observation
/// without Points (multi-part families beside Polygons) decides a region
/// side.
#[test]
fn mixed_and_refuted_observations_decide_nothing() {
    let sql = "SELECT COUNT(*) AS n FROM rides p JOIN depots d \
               ON ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(d.site), 1.0)";
    let unobserved = select(sql, &GeometryHints::new(), &ObservedFamilies::new()).explain_json();
    let partial = statistics(ObservedCoverage::Partial);
    let refuted = ObservedFamily {
        axes_mask: 0,
        mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        coverage: ObservedCoverage::Partial,
        refuted: true,
    };
    let undecided = with(
        &with(&partial, ("rides", "origin"), refuted),
        ("depots", "site"),
        refuted,
    );
    assert_eq!(
        select(sql, &GeometryHints::new(), &undecided).explain_json(),
        unobserved
    );
    let pointless = with(
        &with(
            &partial,
            ("rides", "origin"),
            observation(
                CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                ObservedCoverage::Complete,
            ),
        ),
        ("depots", "site"),
        refuted,
    );
    let selection = select(sql, &GeometryHints::new(), &pointless);
    assert_eq!(
        reads(&selection),
        [
            ("depots".to_owned(), Some(Any), false, false),
            read("rides", Region, false, false)
        ]
    );
    assert_eq!(
        evidence(&selection),
        [(
            "rides".to_owned(),
            "origin".to_owned(),
            "region",
            ObservedCoverage::Complete
        )]
    );
    // One refuted side: the mixed column decides nothing, so no grid join
    // of two Point sides; the other side's observed Points still decide it
    // as the streamed Point side of the generic join.
    let one = with(&partial, ("depots", "site"), refuted);
    let selection = select(sql, &GeometryHints::new(), &one);
    assert_eq!(
        reads(&selection),
        [
            ("depots".to_owned(), Some(Any), false, false),
            read("rides", Point, true, false)
        ]
    );
    assert_eq!(
        evidence(&selection),
        [(
            "rides".to_owned(),
            "origin".to_owned(),
            "point",
            ObservedCoverage::Partial
        )]
    );
}

/// A per-row operand against a literal Polygon defaults to a Point decode,
/// which streams. A column observed to hold Points and Polygons (complete
/// statistics, or a refuted Point observation after its decode met a
/// Polygon) decodes with the family-discovering decode instead: its rows
/// are region rows, Points included, which the literal Intersects filter
/// evaluates. A declaration still wins.
#[test]
fn mixed_observations_decode_a_literal_filter_column_with_any() {
    let sql = "SELECT COUNT(*) AS n FROM rides r WHERE ST_Intersects(ST_GeomFromWKB(r.origin), \
               ST_GeomFromText('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))'))";
    let unobserved = select(sql, &GeometryHints::new(), &ObservedFamilies::new());
    assert_eq!(reads(&unobserved), [read("rides", Point, true, false)]);
    let mixed = observation(
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ObservedCoverage::Complete,
    );
    let refuted = ObservedFamily {
        axes_mask: 0,
        mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        coverage: ObservedCoverage::Partial,
        refuted: true,
    };
    for family in [mixed, refuted] {
        let observed = with(&ObservedFamilies::new(), ("rides", "origin"), family);
        let selection = select(sql, &GeometryHints::new(), &observed);
        assert_eq!(
            reads(&selection),
            [("rides".to_owned(), Some(Any), false, false)],
            "{family:?}"
        );
        assert!(evidence(&selection).is_empty());
    }
    let points = with(
        &ObservedFamilies::new(),
        ("rides", "origin"),
        observation(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, ObservedCoverage::Partial),
    );
    assert_eq!(
        reads(&select(sql, &GeometryHints::new(), &points)),
        [read("rides", Point, true, false)]
    );
}
