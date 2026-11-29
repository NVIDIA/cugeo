// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain test for the streaming rule's consumer check: a Read
//! streams only when every consumer takes its rows as a stream. A join that
//! meets the stream's rows on one input and reads the same Read on the other
//! (a CTE joined to itself, or to a breaker over it) keeps the Read resident,
//! for Point and plain Reads alike; consumers that only meet behind breakers,
//! or joins with other tables, keep it streamed. CPU only.

use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::{GroupedSourceCatalog, RowFilterLiteral},
    planning::physical::select::{FamilyRequirement, Fusion, SelectOptions},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

use crate::{NoPushdown, SizedSources};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

const POINTS: &str = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, \
     ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t)";
const NEAR: &str = "ST_DWithin(s.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)";

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// A source whose every geometry column has row-group bounds, so a planned
/// bbox prune applies at the scan.
struct BoundedSource;

impl GroupedSourceCatalog for BoundedSource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }

    fn prunes_bbox(_source: &(), _column: &str) -> bool {
        true
    }
}

type Reads = Vec<(String, Option<FamilyRequirement>, bool)>;

/// (input, family, streamed) of every Read, in plan order, with fusion on
/// and off; both routes must agree.
fn reads(sql: &str) -> Reads {
    reads_with_sizes(sql, &AnySource)
}

fn reads_with_sizes(sql: &str, sources: &impl GroupedSourceCatalog) -> Reads {
    reads_with_hints(sql, sources, &[])
}

fn reads_with_hints(
    sql: &str,
    sources: &impl GroupedSourceCatalog,
    hints: &[(&str, &str, u32)],
) -> Reads {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    reads_in(&catalog, sql, sources, hints)
}

fn reads_in(
    catalog: &SqlCatalog,
    sql: &str,
    sources: &impl GroupedSourceCatalog,
    hints: &[(&str, &str, u32)],
) -> Reads {
    let mut routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        config.geometry_hints = hints
            .iter()
            .map(|(input, column, mask)| ((input.to_string(), column.to_string()), *mask))
            .collect();
        let planned = plan_file_query(
            sql,
            &config,
            sources,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let plan = planned.selection().stage_plan().unwrap().clone();
        let roles = planned.input_roles();
        plan.inputs
            .iter()
            .map(|read| {
                let streamed = roles
                    .iter()
                    .find(|table| table.reads.contains(&read.read))
                    .unwrap()
                    .streamed;
                assert_eq!(
                    read.streamed, streamed,
                    "Select/binding delivery disagreement: {sql}"
                );
                (read.input.clone(), read.uniform(), streamed)
            })
            .collect::<Reads>()
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    std::mem::take(&mut routes[0])
}

fn trip(
    family: Option<FamilyRequirement>,
    streamed: bool,
) -> (String, Option<FamilyRequirement>, bool) {
    ("trip".to_owned(), family, streamed)
}

fn zone() -> (String, Option<FamilyRequirement>, bool) {
    ("zone".to_owned(), Some(FamilyRequirement::Region), false)
}

const POINT: Option<FamilyRequirement> = Some(FamilyRequirement::Point);

#[test]
fn terminal_read_stays_resident_while_its_projection_can_stream() {
    use cugeo_geometry_execution::{
        engine::EngineBuilder,
        file_query::{prepare_bound_query, BoundQuery, BoundQueryOptions},
    };
    use cugeo_geometry_plan::{
        BindingOutcome, CompilerLimits, Field, FieldId, InputSchema, SchemaSnapshot,
        SemanticEnvironment, Shape, ValueType,
    };

    for name in ["values", "another_source"] {
        let schema = SchemaSnapshot {
            version: "terminal-read-streaming".into(),
            inputs: vec![InputSchema {
                name: name.into(),
                fields: vec![Field {
                    id: FieldId(9),
                    name: "payload".into(),
                    value_type: ValueType::int64(true),
                }],
                shape: Shape::Relation,
                row_domain: format!("{name}-rows"),
                active_geometry: None,
                host: None,
            }],
            ..SchemaSnapshot::default()
        };
        let environment = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        for projected in [false, true] {
            let mut builder = EngineBuilder::new(&schema, &environment, &limits);
            let read = builder.read(name).unwrap();
            let root = if projected {
                let field = builder.source_field(&read, FieldId(9)).unwrap();
                let value = builder.field(&field).unwrap();
                builder.project(&read, &[("output", &value)]).unwrap()
            } else {
                read
            };
            let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
                panic!("the source and its projection must bind")
            };
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let request = BoundQuery {
                    parameters: Vec::new(),
                    plan: plan.clone(),
                    declarations: schema.clone(),
                    semantics: environment.clone(),
                    options: BoundQueryOptions {
                        select: SelectOptions::stage_route(fusion),
                        ..BoundQueryOptions::default()
                    },
                };
                let planned = prepare_bound_query(
                    &request,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                )
                .unwrap();
                cugeo_geometry_cases::assert_native_admits(name, &planned);
                let stage = planned.selection().stage_plan().unwrap();
                let [input] = stage.inputs.as_slice() else {
                    panic!("the fixture must retain exactly its one source Read")
                };
                assert_eq!(input.streamed, projected, "{name}: projected={projected}");
                assert_eq!(planned.input_roles()[0].streamed, projected);
            }
        }
    }
}

#[test]
fn point_cte_joined_to_itself_stays_resident() {
    for sql in [
        format!(
            "{POINTS} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.k = b.k \
             WHERE ST_DWithin(a.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)"
        ),
        format!(
            "{POINTS} SELECT a.c, COUNT(*) AS n FROM s a JOIN s b ON a.c = b.c \
             WHERE a.k < 3000 AND ST_DWithin(b.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), \
             0.45) GROUP BY a.c ORDER BY n DESC, a.c LIMIT 50"
        ),
    ] {
        assert_eq!(reads(&sql), [trip(POINT, false)], "{sql}");
    }
}

#[test]
fn point_cte_joined_to_itself_beside_a_region_stays_resident() {
    for sql in [
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s a JOIN zone z \
             ON ST_Within(a.g, ST_GeomFromWKB(z.z_boundary)) JOIN s b ON a.k = b.k \
             WHERE b.f > 10 GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
        ),
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s a JOIN zone z \
             ON ST_Within(a.g, ST_GeomFromWKB(z.z_boundary)) JOIN s b ON a.k = b.k \
             JOIN zone y ON ST_Within(b.h, ST_GeomFromWKB(y.z_boundary)) \
             WHERE z.z_zonekey <> y.z_zonekey GROUP BY z.z_zonekey \
             ORDER BY n DESC, z.z_zonekey LIMIT 50"
        ),
    ] {
        let read = reads(&sql);
        assert_eq!(read[0], trip(POINT, false), "{sql}");
        assert!(read[1..].iter().all(|r| *r == zone()), "{sql}: {read:?}");
    }
}

/// The stream's rows meet a breaker over the same Read at a join: the
/// breaker's output exists only at the stream's end, so the join cannot run
/// per chunk.
#[test]
fn read_joined_to_a_breaker_over_itself_stays_resident() {
    let points = [
        format!(
            "{POINTS}, x AS (SELECT s.c AS c, COUNT(*) AS m FROM s GROUP BY s.c) \
             SELECT COUNT(*) AS n FROM s JOIN x ON s.c = x.c WHERE x.m > 3 AND {NEAR}"
        ),
        format!(
            "{POINTS}, x AS (SELECT s.c AS c, MAX(s.f) AS m FROM s WHERE {NEAR} GROUP BY s.c) \
             SELECT COUNT(*) AS n FROM s JOIN x ON s.c = x.c WHERE s.f >= x.m"
        ),
    ];
    for sql in &points {
        assert_eq!(reads(sql), [trip(POINT, false)], "{sql}");
    }
    let region = format!(
        "{POINTS}, x AS (SELECT s.c AS c, COUNT(*) AS m FROM s GROUP BY s.c) \
         SELECT z.z_zonekey, SUM(x.m) AS n FROM s JOIN zone z \
         ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) JOIN x ON s.c = x.c \
         GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
    );
    assert_eq!(reads(&region), [trip(POINT, false), zone()]);
    let plain = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c FROM trip t), \
         x AS (SELECT s.c AS c, COUNT(*) AS m FROM s GROUP BY s.c) \
         SELECT COUNT(*) AS n FROM s JOIN x ON s.c = x.c WHERE x.m > 3";
    assert_eq!(reads(plain), [trip(None, false)]);
}

/// Consumers that meet only behind breakers, or joins whose other input
/// reads another table, take the stream.
#[test]
fn read_whose_consumers_meet_behind_breakers_streams() {
    let breakers = |source: &str| {
        format!(
            "{source}, x AS (SELECT s.c AS c, COUNT(*) AS m FROM s GROUP BY s.c), \
             y AS (SELECT s.c AS c, MAX(s.f) AS mf FROM s GROUP BY s.c) \
             SELECT COUNT(*) AS n, SUM(x.m) AS total FROM x JOIN y ON x.c = y.c"
        )
    };
    let points = breakers(
        "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, \
         ST_GeomFromWKB(t.t_pickuploc) AS g FROM trip t WHERE \
         ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), \
         0.45))",
    );
    assert_eq!(reads(&points), [trip(POINT, true)]);
    let plain = breakers(
        "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f FROM trip t)",
    );
    assert_eq!(reads(&plain), [trip(None, true)]);
    let other_table = format!(
        "{POINTS} SELECT COUNT(*) AS n FROM s JOIN customer cu ON s.c = cu.c_custkey WHERE {NEAR}"
    );
    assert_eq!(
        reads(&other_table),
        [trip(POINT, true), ("customer".to_owned(), None, false)]
    );
    let region_cte = "WITH zz AS (SELECT z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS b \
         FROM zone z) SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) JOIN zz c ON a.k = c.k \
         GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50";
    assert_eq!(reads(region_cte), [zone(), trip(POINT, true)]);
}

/// The stream's rows meet the PAIRS of another join (directly, through
/// Filters and Projects, or through a constant join's PAIRS side): those
/// pages drive the join, so its other side (the stream's) must be resident. A breaker over
/// that join's PAIRS is an ordinary resident relation, so the stream takes it.
#[test]
fn read_joined_to_another_joins_pairs_stays_resident() {
    let pairs = "SELECT cu.c_custkey AS ck FROM customer cu JOIN customer cv \
                 ON cu.c_custkey = cv.c_custkey";
    let customers = || ("customer".to_owned(), None, false);
    for sql in [
        format!("{POINTS} SELECT COUNT(*) AS n FROM s JOIN ({pairs}) j ON s.c = j.ck WHERE {NEAR}"),
        format!(
            "{POINTS} SELECT COUNT(*) AS n FROM s JOIN ({pairs} WHERE cu.c_custkey > 5) j \
             ON s.c = j.ck WHERE {NEAR}"
        ),
    ] {
        assert_eq!(
            reads(&sql),
            [trip(POINT, false), customers(), customers()],
            "{sql}"
        );
    }
    // A constant join pages with its PAIRS side.
    for sql in [
        format!(
            "{POINTS} SELECT COUNT(*) AS n FROM s JOIN (SELECT cu.c_custkey AS ck, d.m AS m \
             FROM customer cu JOIN customer cv ON cu.c_custkey = cv.c_custkey \
             CROSS JOIN (SELECT COUNT(*) AS m FROM customer cw) d) j ON s.c = j.ck WHERE {NEAR}"
        ),
        format!(
            "{POINTS} SELECT COUNT(*) AS n FROM s JOIN ({pairs} \
             WHERE cu.c_custkey < (SELECT COUNT(*) FROM customer cw)) j ON s.c = j.ck \
             WHERE {NEAR}"
        ),
    ] {
        assert_eq!(
            reads(&sql),
            [trip(POINT, false), customers(), customers(), customers()],
            "{sql}"
        );
    }
    let grouped = format!(
        "{POINTS} SELECT COUNT(*) AS n FROM s JOIN \
         (SELECT j.ck AS ck, COUNT(*) AS m FROM ({pairs}) j GROUP BY j.ck) g \
         ON s.c = g.ck WHERE {NEAR}"
    );
    assert_eq!(
        reads(&grouped),
        [trip(POINT, true), customers(), customers()],
        "{grouped}"
    );
}

/// A join's PAIRS joined to a breaker over themselves (a pairs CTE joined to
/// its own GROUP BY, once or twice): native runs the root join's page loop
/// again once the breaker is final, which over a streamed input would be a
/// second pass over the stream. So every Read under the root stays resident,
/// whichever join (equality or spatial) is the root; the same pairs joined to
/// a GROUP BY over another table stream.
#[test]
fn pairs_joined_to_a_breaker_over_themselves_stay_resident() {
    let equi = "WITH p AS (SELECT a.t_tripkey AS k, a.t_fare AS f FROM trip a JOIN trip b \
                ON a.t_tripkey = b.t_tripkey)";
    for sql in [
        format!(
            "{equi} SELECT COUNT(*) AS n FROM p JOIN (SELECT k, COUNT(*) AS c FROM p GROUP BY k) g \
             ON p.k = g.k"
        ),
        format!(
            "{equi} SELECT p.k, SUM(g.m) AS s FROM p JOIN (SELECT k, MAX(f) AS m FROM p \
             WHERE f > 5 GROUP BY k) g ON g.k = p.k GROUP BY p.k ORDER BY s DESC, p.k LIMIT 10"
        ),
    ] {
        assert_eq!(reads(&sql), [trip(None, false), trip(None, false)], "{sql}");
    }
    let spatial = "WITH j AS (SELECT t.t_custkey AS ck, z.z_zonekey AS zk FROM trip t JOIN zone z \
                   ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))";
    let grouped = "(SELECT zk, COUNT(*) AS c FROM j GROUP BY zk) g";
    for sql in [
        format!(
            "{spatial} SELECT j.zk, COUNT(*) AS n, SUM(g.c) AS s FROM j JOIN {grouped} \
             ON j.zk = g.zk GROUP BY j.zk ORDER BY n DESC, j.zk LIMIT 50"
        ),
        format!(
            "{spatial}, k AS (SELECT j.zk AS zk FROM j JOIN {grouped} ON j.zk = g.zk) \
             SELECT k.zk, COUNT(*) AS n FROM k JOIN (SELECT zk, COUNT(*) AS c FROM k GROUP BY zk) h \
             ON k.zk = h.zk GROUP BY k.zk ORDER BY n DESC, k.zk LIMIT 50"
        ),
    ] {
        assert_eq!(reads(&sql), [trip(POINT, false), zone()], "{sql}");
    }
    let other_table = format!(
        "{spatial} SELECT COUNT(*) AS n FROM j JOIN (SELECT c_custkey AS ck, COUNT(*) AS c \
         FROM customer GROUP BY c_custkey) g ON j.ck = g.ck"
    );
    assert_eq!(
        reads(&other_table),
        [
            trip(POINT, true),
            zone(),
            ("customer".to_owned(), None, false)
        ],
        "{other_table}"
    );
}

/// requirements.rs: select the largest eligible source, with known sizes
/// before unknown sizes and canonical Read order breaking ties. Merge tier.
#[test]
fn largest_eligible_read_streams_by_source_rows() {
    let sql = "SELECT ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x, \
        ST_X(ST_GeomFromWKB(b.b_boundary)) AS y FROM trip t JOIN building b \
        ON t.t_tripkey = b.b_buildingkey";
    for (sizes, expected) in [
        (vec![("trip", 10), ("building", 100)], "building"),
        (vec![("trip", 100), ("building", 10)], "trip"),
        (vec![("trip", 10), ("building", 10)], "trip"),
        (vec![("building", 0)], "building"),
        (vec![("trip", 0)], "trip"),
        (vec![], "trip"),
    ] {
        let reads = reads_with_sizes(sql, &SizedSources(&sizes));
        let streamed: Vec<_> = reads
            .iter()
            .filter(|read| read.2)
            .map(|read| read.0.as_str())
            .collect();
        assert_eq!(streamed, [expected], "sizes={sizes:?}");
    }
}

/// requirements.rs: both multi-zone shapes stream the largest eligible
/// source and keep other inputs resident. Merge tier, native CPU admission.
#[test]
fn multi_zone_cases_stream_trip() {
    for sql in [
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-multiway/nv-multi-zone-building-trip/query.sql"),
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-multiway/nv-multi-zone-building-trip-counties/query.sql"),
    ] {
        let reads = reads_with_sizes(sql, &SizedSources(&[("zone", 100), ("building", 1000), ("trip", 10000)]));
        assert!(reads.iter().any(|read| read.0 == "trip" && read.2), "{reads:?}");
        assert!(reads.iter().all(|read| read.0 == "trip" || !read.2), "{reads:?}");
    }
}

/// requirements.rs: effective pushed filters keep a source resident before
/// ranking; a logical filter unsupported by its reader leaves streaming available.
#[test]
fn pushed_filters_leave_the_largest_usable_read_streamed() {
    let sql = "SELECT ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_X(ST_GeomFromWKB(b.b_boundary)) \
        FROM trip t JOIN (SELECT * FROM building WHERE b_name = 'x') b ON t.t_tripkey = b.b_buildingkey";
    let sizes = [("trip", 10), ("building", 100)];
    let streamed = |reads: Reads| {
        reads
            .into_iter()
            .filter(|read| read.2)
            .map(|read| read.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        streamed(reads_with_sizes(sql, &SizedSources(&sizes))),
        ["trip"]
    );
    assert_eq!(
        streamed(reads_with_sizes(sql, &NoPushdown(SizedSources(&sizes)))),
        ["building"]
    );
    let plain = "SELECT b_buildingkey FROM building WHERE b_name = 'x'";
    assert!(streamed(reads_with_sizes(plain, &SizedSources(&sizes))).is_empty());
    assert_eq!(
        streamed(reads_with_sizes(plain, &NoPushdown(SizedSources(&sizes)))),
        ["building"]
    );
}

/// requirements.rs permits a usable stream beside a resident row side,
/// including a KNN Point target and a pushed-filter region probe. Merge tier.
#[test]
fn resident_row_sides_do_not_veto_an_eligible_stream() {
    let sql = "SELECT t.t_tripkey FROM trip t JOIN building b ON \
        ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 2, FALSE)";
    assert_eq!(
        reads_with_hints(
            sql,
            &AnySource,
            &[("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)]
        ),
        [trip(POINT, true), ("building".to_owned(), POINT, false)]
    );
    for sql in [
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-multiway/nv-multi-zone-building-trip/query.sql"),
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-multiway/nv-multi-zone-building-trip-counties/query.sql"),
    ] {
        for sizes in [&[][..], &[("zone", 10000), ("building", 1000), ("trip", 10)][..]] {
            let reads = reads_with_hints(sql, &SizedSources(sizes), &[("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON), ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON), ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)]);
            assert!(reads.iter().any(|read| read.0 == "trip" && read.2), "{reads:?}");
            assert!(reads.iter().all(|read| read.0 == "trip" || !read.2), "{reads:?}");
        }
    }
}

struct NoWkb<'a>(SizedSources<'a>);
impl GroupedSourceCatalog for NoWkb<'_> {
    type Source = ();
    fn resolve(&self, relation: &InputId) -> Option<()> {
        self.0.resolve(relation)
    }
    fn row_count(&self, relation: &InputId) -> Option<u64> {
        self.0.row_count(relation)
    }
    fn carries_wkb(_: &()) -> bool {
        false
    }
}

/// requirements.rs applies loaded-family and unread guards before ranking.
#[test]
fn loaded_geometry_and_unread_inputs_keep_their_delivery_guards() {
    let sql = "SELECT ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_IsEmpty(ST_GeomFromWKB(t.t_dropoffloc)), \
        ST_X(ST_GeomFromWKB(b.b_boundary)) FROM trip t JOIN building b ON t.t_tripkey = b.b_buildingkey";
    let sizes = [("trip", 100), ("building", 10)];
    let hints = [("trip", "t_dropoffloc", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON)];
    let streamed = |reads: Reads| {
        reads
            .into_iter()
            .filter(|read| read.2)
            .map(|read| read.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        streamed(reads_with_hints(sql, &SizedSources(&sizes), &hints)),
        ["trip"]
    );
    assert_eq!(
        streamed(reads_with_hints(sql, &NoWkb(SizedSources(&sizes)), &hints)),
        ["building"]
    );
    assert!(streamed(reads("SELECT b_buildingkey FROM building LIMIT 0")).is_empty());
}

/// Effective pushed filters also keep grid reads out of range partitioning.
#[test]
fn pushed_grid_filters_keep_the_grid_resident() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations(serde_json::from_str::<Vec<SqlRelationSchema>>(SCHEMA).unwrap())
        .unwrap();
    let sql = "SELECT t.t_tripkey FROM trip t JOIN (SELECT * FROM building WHERE b_name = 'x') b \
        ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 1.0)";
    let sizes = [("trip", 100), ("building", 10)];
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        config.geometry_hints.insert(
            ("trip".into(), "t_pickuploc".into()),
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        );
        config.geometry_hints.insert(
            ("building".into(), "b_boundary".into()),
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        );
        let planned = plan_file_query(
            sql,
            &config,
            &SizedSources(&sizes),
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap();
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        assert_eq!(planned.partitionable_input(), None);
        let planned = plan_file_query(
            sql,
            &config,
            &NoPushdown(SizedSources(&sizes)),
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap();
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        assert_eq!(planned.partitionable_input(), Some("building"));
    }
}

/// SPATIAL_JOIN's carried-geometry contract keeps Region and undecided
/// consumers resident even when an outer computed operand (a buffer, or
/// its envelope) reads them.
#[test]
fn nested_computed_joins_preserve_consumer_residency() {
    for (predicate, shape) in [
        (
            "ST_Intersects",
            "ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.25)",
        ),
        ("ST_Within", "ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.25)"),
        (
            "ST_Intersects",
            "ST_Envelope(ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.25))",
        ),
        (
            "ST_Within",
            "ST_Envelope(ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.25))",
        ),
    ] {
        let sql = format!("WITH x AS (SELECT t.t_tripkey, {shape} AS g FROM trip t JOIN zone z ON {predicate}(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))) SELECT x.t_tripkey, b.b_buildingkey FROM x JOIN building b ON ST_Intersects(x.g, ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.5))");
        for hints in [
            vec![
                ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                ("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
            ],
            vec![],
        ] {
            let inputs = reads_with_hints(
                &sql,
                &SizedSources(&[("zone", 1000), ("trip", 10), ("building", 1)]),
                &hints,
            );
            assert!(
                !inputs.iter().find(|read| read.0 == "zone").unwrap().2,
                "{sql}: {inputs:?}"
            );
            if hints.is_empty() && predicate == "ST_Intersects" {
                assert!(
                    !inputs.iter().find(|read| read.0 == "trip").unwrap().2,
                    "{sql}: {inputs:?}"
                );
            }
        }
    }
}

/// Computed probe eligibility follows operand decode lineage (Select's
/// joins.rs contract). A Region the result keeps as is through the pair
/// join stays resident, beside a buffer operand or its envelope, and trip,
/// which supplies the computed operand, streams. A Region decoded only as a
/// per-row ST_Buffer operand is a row side: zone, the largest Read, streams
/// and trip stays resident.
#[test]
fn computed_join_nonoperand_region_stays_resident() {
    for operand in [
        "ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.25)",
        "ST_Envelope(ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.25))",
    ] {
        for (payload, zone_streams) in [
            ("ST_GeomFromWKB(z.z_boundary)", false),
            ("ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.5)", true),
        ] {
            let sql = &format!(
                "WITH x AS (SELECT t.t_tripkey, \
            {operand} AS operand, \
            {payload} AS payload_geom \
            FROM trip t JOIN zone z ON t.t_tripkey = z.z_zonekey) \
            SELECT x.t_tripkey, b.b_buildingkey, x.payload_geom FROM x JOIN building b \
            ON ST_Intersects(x.operand, ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.5))"
            );
            let inputs = reads_with_hints(
                sql,
                &SizedSources(&[("zone", 1000), ("trip", 10), ("building", 1)]),
                &[
                    ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                    ("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
                ],
            );
            assert_eq!(
                inputs.iter().find(|read| read.0 == "zone").unwrap(),
                &(
                    "zone".to_owned(),
                    Some(FamilyRequirement::Region),
                    zone_streams
                ),
                "{sql}: {inputs:?}"
            );
            assert_eq!(
                inputs.iter().find(|read| read.0 == "trip").unwrap(),
                &trip(POINT, !zone_streams),
                "{sql}: {inputs:?}"
            );
        }
    }
}

/// Region-pair LEFT joins may stream either input (carried-geometry
/// contract: Region x region topology joins).
#[test]
fn computed_region_left_joins_stream_either_input() {
    let left = "ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.25)";
    let right = "ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.5)";
    for (first, second) in [(left, right), (right, left)] {
        for predicate in ["ST_Intersects", "ST_Contains"] {
            let sql = format!("SELECT t.t_tripkey, t.t_fare, b.b_buildingkey, {left}, {right} FROM trip t LEFT JOIN building b ON {predicate}({first}, {second})");
            for (sizes, moving) in [
                ([("trip", 1000), ("building", 10)], "trip"),
                ([("trip", 10), ("building", 1000)], "building"),
            ] {
                let inputs = reads_with_hints(
                    &sql,
                    &SizedSources(&sizes),
                    &[
                        ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                        ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
                    ],
                );
                assert_eq!(inputs.len(), 2, "{sql}");
                for input in inputs {
                    assert_eq!(input.2, input.0 == moving, "{sql}: {input:?}");
                }
            }
        }
    }
}

/// Filtering joins use either legal moving side; other consumers keep their
/// residency requirements (materialization and semi-anti-joins contracts):
/// a point×region join's region side stays resident, and a Region decoded
/// only as a per-row ST_Buffer operand beside an equality join is a row side
/// that streams as the largest Read.
#[test]
fn computed_filtering_joins_preserve_consumer_residency() {
    for not in ["", "NOT "] {
        let sql = format!("SELECT t.t_tripkey, t.t_fare, ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.25) AS g FROM trip t WHERE {not}EXISTS (SELECT 1 FROM building b WHERE ST_Intersects(ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.25), ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.5)))");
        for (sizes, moving) in [
            ([("trip", 1000), ("building", 10)], "trip"),
            ([("trip", 10), ("building", 1000)], "building"),
        ] {
            let inputs = reads_with_hints(
                &sql,
                &SizedSources(&sizes),
                &[
                    ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                    ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
                ],
            );
            for input in inputs {
                assert_eq!(input.2, input.0 == moving, "{sql}: {input:?}");
            }
        }
        let shared = format!("WITH a AS (SELECT t.t_tripkey, ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.25) AS g FROM trip t) SELECT a.* FROM a WHERE {not}EXISTS (SELECT 1 FROM a b WHERE ST_Intersects(a.g, ST_Buffer(b.g, 0.5)))");
        let shared_inputs = reads(&shared);
        assert!(!shared_inputs.is_empty(), "{shared}");
        assert!(shared_inputs.iter().all(|read| !read.2), "{shared}");
        for (condition, operand, hints, zone_streams) in [
            (
                "t.t_tripkey = z.z_zonekey",
                "t.t_pickuploc",
                vec![
                    ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                    ("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
                ],
                true,
            ),
            (
                "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
                "z.z_boundary",
                vec![
                    ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                    ("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
                ],
                false,
            ),
            (
                "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
                "z.z_boundary",
                vec![],
                false,
            ),
        ] {
            let sql = format!("WITH x AS (SELECT t.t_tripkey, ST_Buffer(ST_GeomFromWKB({operand}), 0.25) AS g, ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.5) AS payload FROM trip t JOIN zone z ON {condition}) SELECT x.* FROM x WHERE {not}EXISTS (SELECT 1 FROM building b WHERE ST_Intersects(x.g, ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.5)))");
            let inputs = reads_with_hints(
                &sql,
                &SizedSources(&[("zone", 1000), ("trip", 10), ("building", 1)]),
                &hints,
            );
            assert_eq!(
                inputs.iter().find(|input| input.0 == "zone").unwrap().2,
                zone_streams,
                "{sql}: {inputs:?}"
            );
            if hints.is_empty() {
                assert!(
                    !inputs.iter().find(|input| input.0 == "trip").unwrap().2,
                    "{sql}: {inputs:?}"
                );
            }
        }
    }
}

const SELF_JOIN: &str = include_str!(
    "../../../../tools/spatialbench_generalization/cases/novel-selfjoin/nv-self-same-customer-close/query.sql"
);

/// The SpatialBench schema with trip registered as `journey` (row domain
/// `journey-rows`), every column prefix `t_` spelled `leg_`.
fn journey_catalog() -> SqlCatalog {
    let mut relations: Vec<serde_json::Value> = serde_json::from_str(SCHEMA).unwrap();
    for relation in &mut relations {
        if relation["name"] == "trip" {
            for key in ["name", "input"] {
                relation[key] = "journey".into();
            }
            relation["row_domain"] = "journey-rows".into();
            let leg = |name: &str| name.replacen("t_", "leg_", 1);
            for column in relation["columns"].as_array_mut().unwrap() {
                column["name"] = leg(column["name"].as_str().unwrap()).into();
            }
            let types = relation["source_types"].as_object().unwrap().clone();
            relation["source_types"] = types
                .into_iter()
                .map(|(name, kind)| (leg(&name), kind))
                .collect::<serde_json::Map<_, _>>()
                .into();
        }
    }
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations(
            serde_json::from_value::<Vec<SqlRelationSchema>>(relations.into()).unwrap(),
        )
        .unwrap();
    catalog
}

/// A spatial literal filter over Binary WKB has Unknown CRS. Row-group
/// boxes do not certify its SRID, so both Reads keep one complete table,
/// under renamed fields and either predicate side. Native CPU admission.
#[test]
fn unknown_crs_bbox_reads_share_one_resident_table() {
    let point = [("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)];
    assert_eq!(
        reads_with_hints(SELF_JOIN, &BoundedSource, &point),
        [trip(POINT, false), trip(POINT, false)]
    );
    assert_eq!(
        reads_with_hints(SELF_JOIN, &AnySource, &point),
        [trip(POINT, false), trip(POINT, false)]
    );
    assert_eq!(
        fallback_in(&spatialbench(), SELF_JOIN, &BoundedSource, &TRIP_POINTS),
        [(vec![0], true), (vec![1], false)]
    );
    let journey = "SELECT COUNT(*) AS repeat_pairs FROM journey x JOIN journey y \
         ON x.leg_custkey = y.leg_custkey AND x.leg_tripkey < y.leg_tripkey \
         AND ST_DWithin(ST_GeomFromWKB(x.leg_pickuploc), ST_GeomFromWKB(y.leg_pickuploc), 0.001) \
         WHERE ST_DWithin(ST_GeomFromWKB(x.leg_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 1.0)";
    let journey_point = [("journey", "leg_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)];
    let leg = |streamed| ("journey".to_owned(), POINT, streamed);
    assert_eq!(
        reads_in(&journey_catalog(), journey, &BoundedSource, &journey_point),
        [leg(false), leg(false)]
    );
    let swapped = journey.replace(
        "WHERE ST_DWithin(ST_GeomFromWKB(x.",
        "WHERE ST_DWithin(ST_GeomFromWKB(y.",
    );
    assert_eq!(
        reads_in(&journey_catalog(), &swapped, &BoundedSource, &journey_point),
        [leg(false), leg(false)]
    );
}

/// requirements.rs: beside a Read of its input that the scan does not
/// narrow, or beside two or more other Reads (eligibility judges a single
/// other Read only), all Reads share one resident table, so the
/// input loads once: a constant side filtered by an integer comparison the
/// scan does not push, an unfiltered self-join, and two text-filtered
/// constant siblings. One text-filtered constant sibling is narrowed: the row
/// side streams. Merge tier, native CPU admission.
#[test]
fn a_read_beside_an_unnarrowed_read_of_its_input_shares_one_table() {
    let point = [("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)];
    let ordered = RADIUS.replace("s.t_tripkey = 7", "s.t_tripkey < 7");
    assert_eq!(
        reads_with_hints(&ordered, &BoundedSource, &point),
        [
            trip(POINT, false),
            trip(Some(FamilyRequirement::Any), false)
        ],
        "{ordered}"
    );
    let unfiltered = SELF_JOIN.split("WHERE").next().unwrap().to_owned();
    assert_eq!(
        reads_with_hints(&unfiltered, &BoundedSource, &point),
        [trip(POINT, false), trip(POINT, false)]
    );
    let point = [("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)];
    let near = |name: &str| {
        format!(
            "ST_DWithin(ST_GeomFromWKB(t.b_boundary), (SELECT ST_GeomFromWKB(s.b_boundary) \
             FROM building s WHERE s.b_name = '{name}' LIMIT 1), 0.01)"
        )
    };
    let streamed = |sql: &str| {
        reads_with_hints(sql, &AnySource, &point)
            .into_iter()
            .map(|read| read.2)
            .collect::<Vec<_>>()
    };
    let one = format!("SELECT COUNT(*) AS n FROM building t WHERE {}", near("x"));
    assert_eq!(streamed(&one), [true, false], "{one}");
    let two = format!("{one} AND {}", near("y"));
    assert_eq!(streamed(&two), [false; 3], "{two}");
}

const RADIUS: &str = include_str!(
    "../../../../tools/spatialbench_generalization/cases/novel-shape/nv-shape-subquery-radius/query.sql"
);

/// requirements.rs: with integer pushes on two Reads that could each stream,
/// Select declines the push of the Read it streams with no integer push, the
/// largest known source; the other Read keeps its push, resident. Merge tier,
/// native CPU admission.
#[test]
fn a_declined_integer_push_follows_the_largest_source() {
    let sql = "SELECT ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x, \
        ST_X(ST_GeomFromWKB(b.b_boundary)) AS y \
        FROM (SELECT * FROM trip WHERE t_custkey = 7) t \
        JOIN (SELECT * FROM building WHERE b_buildingkey = 3) b \
        ON t.t_tripkey = b.b_buildingkey";
    let unfiltered = "SELECT ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x, \
        ST_X(ST_GeomFromWKB(b.b_boundary)) AS y FROM trip t JOIN building b \
        ON t.t_tripkey = b.b_buildingkey";
    for (sizes, expected) in [
        ([("trip", 10), ("building", 100)], "building"),
        ([("trip", 100), ("building", 10)], "trip"),
    ] {
        let streamed = |sql: &str| {
            reads_with_sizes(sql, &SizedSources(&sizes))
                .into_iter()
                .filter(|read| read.2)
                .map(|read| read.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(streamed(unfiltered), [expected], "sizes={sizes:?}");
        assert_eq!(streamed(sql), [expected], "sizes={sizes:?}");
    }
}

/// requirements.rs: in a keyless ST_DWithin join of two Point Reads, each
/// with an integer push, the plan with the pushes streams the Read the plan
/// without them streams, whichever source is larger; the grid side stays
/// resident with its push. Merge tier, native CPU admission.
#[test]
fn a_declined_integer_push_keeps_the_unfiltered_streamed_side_of_a_keyless_join() {
    let hints = [
        ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ];
    let join = |t: &str, b: &str| {
        format!(
            "SELECT t.t_tripkey, b.b_buildingkey FROM {t} t JOIN {b} b \
             ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.01)"
        )
    };
    let unfiltered = join("trip", "building");
    let filtered = join(
        "(SELECT * FROM trip WHERE t_custkey = 7)",
        "(SELECT * FROM building WHERE b_buildingkey = 3)",
    );
    for sizes in [
        vec![("trip", 10), ("building", 100)],
        vec![("trip", 100), ("building", 10)],
        vec![],
    ] {
        let streamed = |sql: &str| {
            reads_with_hints(sql, &SizedSources(&sizes), &hints)
                .into_iter()
                .filter(|read| read.2)
                .map(|read| read.0)
                .collect::<Vec<_>>()
        };
        let expected = streamed(&unfiltered);
        assert_eq!(expected.len(), 1, "sizes={sizes:?}");
        assert_eq!(streamed(&filtered), expected, "sizes={sizes:?}");
    }
}

/// requirements.rs: restoring the other integer pushes can make a third Read
/// eligible (an unfiltered Read of a filtered Read's input, behind an
/// aggregate), and a larger one would stream instead of the Read the plan
/// without the pushes streams; Select then keeps that plan, and the plan with
/// the pushes streams the same Read as the plan without them. Both fusions,
/// native CPU admission. Merge tier.
#[test]
fn a_restored_integer_push_never_moves_the_stream_to_a_third_read() {
    let with = |t: &str, b: &str| {
        format!(
            "WITH tb AS (SELECT t.t_tripkey AS k, ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x, \
             COUNT(*) AS n FROM {t} t JOIN {b} b ON t.t_tripkey = b.b_buildingkey \
             GROUP BY t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc))) \
             SELECT tb.x, ST_X(ST_GeomFromWKB(c.b_boundary)) AS z \
             FROM tb JOIN building c ON tb.k = c.b_buildingkey"
        )
    };
    let unfiltered = with("trip", "building");
    let filtered = with(
        "(SELECT * FROM trip WHERE t_custkey = 7)",
        "(SELECT * FROM building WHERE b_buildingkey = 3)",
    );
    let sizes = [("trip", 10), ("building", 100)];
    let streamed = |sql: &str| {
        reads_with_sizes(sql, &SizedSources(&sizes))
            .into_iter()
            .filter(|read| read.2)
            .map(|read| read.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(streamed(&unfiltered), ["trip"]);
    assert_eq!(streamed(&filtered), ["trip"]);
}

/// requirements.rs: a terminal preserved-domain Read stays resident, and an
/// integer push is declined only where its Read would stream without it, so
/// a terminal Read keeps a declinable push while a projected Read declines it
/// and streams; a push that is not declinable keeps the projected Read
/// resident. Planning never pushes a filter into a Read the root names
/// (`scan_filter.rs`), so the facts are given to Select directly. Merge tier.
#[test]
fn a_terminal_read_keeps_a_declinable_push_resident() {
    use cugeo_geometry_execution::{
        engine::EngineBuilder,
        file_query::{prepare_bound_query, BoundQuery, BoundQueryOptions},
        planning::physical::select::{select_observed, InputMetadata, UniqueKeys},
    };
    use cugeo_geometry_plan::{
        BindingOutcome, CompilerLimits, Field, FieldId, InputSchema, SchemaSnapshot,
        SemanticEnvironment, Shape, ValueType,
    };

    let schema = SchemaSnapshot {
        version: "terminal-read-push".into(),
        inputs: vec![InputSchema {
            name: "values".into(),
            fields: vec![Field {
                id: FieldId(9),
                name: "payload".into(),
                value_type: ValueType::int64(true),
            }],
            shape: Shape::Relation,
            row_domain: "values-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    for projected in [false, true] {
        let mut builder = EngineBuilder::new(&schema, &environment, &limits);
        let read = builder.read("values").unwrap();
        let root = if projected {
            let field = builder.source_field(&read, FieldId(9)).unwrap();
            let value = builder.field(&field).unwrap();
            builder.project(&read, &[("output", &value)]).unwrap()
        } else {
            read
        };
        let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
            panic!("the source and its projection must bind")
        };
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let options = SelectOptions::stage_route(fusion);
            let request = BoundQuery {
                parameters: Vec::new(),
                plan: plan.clone(),
                declarations: schema.clone(),
                semantics: environment.clone(),
                options: BoundQueryOptions {
                    select: options,
                    ..BoundQueryOptions::default()
                },
            };
            let planned = prepare_bound_query(
                &request,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .unwrap();
            let [only] = planned.selection().stage_plan().unwrap().inputs.as_slice() else {
                panic!("the fixture must retain exactly its one source Read")
            };
            let pushed = std::collections::BTreeSet::from([only.read]);
            let streamed = |declinable| {
                let metadata = InputMetadata {
                    pushed_filters: pushed.clone(),
                    declinable_filters: if declinable {
                        pushed.clone()
                    } else {
                        Default::default()
                    },
                    ..InputMetadata::default()
                };
                let selection = select_observed(
                    &plan,
                    planned.physical(),
                    options,
                    &Default::default(),
                    &Default::default(),
                    &UniqueKeys::new(),
                    &metadata,
                );
                let [input] = selection.stage_plan().unwrap().inputs.as_slice() else {
                    panic!("one source Read")
                };
                input.streamed
            };
            assert_eq!(
                streamed(true),
                projected,
                "declinable, projected={projected}"
            );
            assert!(!streamed(false), "not declinable, projected={projected}");
        }
    }
}

/// (input, streamed, scan row filter literal) of every delivered table of
/// `sql` over a source that pushes scan filters, with Point hints for trip's
/// pickup column.
fn filtered_tables(sql: &str) -> Vec<(String, bool, Option<RowFilterLiteral>)> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config.geometry_hints = [(
        ("trip".to_owned(), "t_pickuploc".to_owned()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    )]
    .into_iter()
    .collect();
    let planned = plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .unwrap_or_else(|error| panic!("{sql}: {error}"));
    planned
        .input_roles()
        .into_iter()
        .map(|table| (table.input, table.streamed, table.row_filter))
        .collect()
}

/// requirements.rs: an integer scan filter applies only where its Read is
/// resident without it. A Read that would stream (the plan's only Read, plain
/// or a Point row side) streams with no scan filter, its Filter evaluated per
/// chunk; a constant side keeps its integer filter and the row side streams
/// beside it; a text filter keeps its Read resident. Merge tier, native CPU
/// admission.
#[test]
fn an_integer_filter_never_makes_a_streaming_read_resident() {
    let trip = |streamed, filter| ("trip".to_owned(), streamed, filter);
    for sql in [
        include_str!(
            "../../../../tools/spatialbench_generalization/cases/novel-input/nv-input-star-trip-filter/query.sql"
        ),
        "SELECT ST_X(ST_GeomFromWKB(t_pickuploc)) AS x FROM trip WHERE t_custkey = 7",
        "SELECT t_fare FROM trip WHERE 7 = t_tripkey AND t_fare > 1",
    ] {
        assert_eq!(filtered_tables(sql), [trip(true, None)], "{sql}");
    }
    assert_eq!(
        filtered_tables(RADIUS),
        [
            trip(true, None),
            trip(false, Some(RowFilterLiteral::Integer(7)))
        ]
    );
    assert_eq!(
        filtered_tables("SELECT b_buildingkey FROM building WHERE b_name = 'x'"),
        [(
            "building".to_owned(),
            false,
            Some(RowFilterLiteral::Text("x".to_owned()))
        )]
    );
}

/// requirements.rs: a constant side filtered by an integer equality with a
/// literal is narrowed at the scan (a pushed row filter), so the row side
/// streams beside it: the three SpatialBench constant-side shapes, and the
/// radius shape over another key column, another literal on either side, a
/// 64-bit literal and a 32-bit key. A source that cannot push the filter
/// loads one shared table. Merge tier, native CPU admission.
#[test]
fn a_read_beside_an_integer_filtered_read_of_its_input_streams() {
    let point = [("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT)];
    let streamed = [trip(POINT, true), trip(Some(FamilyRequirement::Any), false)];
    let shared = [
        trip(POINT, false),
        trip(Some(FamilyRequirement::Any), false),
    ];
    let variants = [
        "s.t_custkey = 7",
        "42 = s.t_tripkey",
        "s.t_tripkey = 5000000000",
    ]
    .map(|filter| RADIUS.replace("s.t_tripkey = 7", filter));
    for sql in [
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-shape/nv-shape-subquery-no-row/query.sql"),
        RADIUS,
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-shape/nv-shape-zero-radius/query.sql"),
    ]
    .into_iter()
    .chain(variants.iter().map(String::as_str))
    {
        assert_eq!(reads_with_hints(sql, &AnySource, &point), streamed, "{sql}");
        assert_eq!(
            reads_with_hints(sql, &NoPushdown(SizedSources(&[])), &point),
            shared,
            "{sql}"
        );
    }
    let mut relations: Vec<serde_json::Value> = serde_json::from_str(SCHEMA).unwrap();
    let trip_relation = relations
        .iter_mut()
        .find(|relation| relation["name"] == "trip")
        .unwrap();
    trip_relation["columns"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|column| column["name"] == "t_custkey")
        .unwrap()["value_type"]["data"]["kind"] = "Int32".into();
    trip_relation["source_types"]["t_custkey"]["name"] = "int4".into();
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations(
            serde_json::from_value::<Vec<SqlRelationSchema>>(relations.into()).unwrap(),
        )
        .unwrap();
    let narrow = RADIUS.replace("s.t_tripkey = 7", "s.t_custkey = 7");
    assert_eq!(
        reads_in(&catalog, &narrow, &AnySource, &point),
        streamed,
        "{narrow}"
    );
}

/// The fallback tables of `sql` over `sources`
/// (`PlannedFileQuery::fallback_input_roles`): of each, the plan-order
/// positions of its Reads and whether it streams; the same with fusion on and
/// off. The streamed one binds exactly the Read Select marks
/// `fallback_streamed`.
fn fallback_in(
    catalog: &SqlCatalog,
    sql: &str,
    sources: &impl GroupedSourceCatalog,
    hints: &[(&str, &str, u32)],
) -> Vec<(Vec<usize>, bool)> {
    let mut routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        config.geometry_hints = hints
            .iter()
            .map(|(input, column, mask)| ((input.to_string(), column.to_string()), *mask))
            .collect();
        let planned = plan_file_query(
            sql,
            &config,
            sources,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let plan = planned.selection().stage_plan().unwrap().clone();
        let position = |read| plan.inputs.iter().position(|input| input.read == read);
        let tables: Vec<(Vec<usize>, bool)> = planned
            .fallback_input_roles()
            .iter()
            .map(|table| {
                let reads = table.reads.iter().map(|read| position(*read).unwrap());
                (reads.collect(), table.streamed)
            })
            .collect();
        let marked: Vec<usize> = (0..plan.inputs.len())
            .filter(|index| plan.inputs[*index].fallback_streamed)
            .collect();
        let streamed: Vec<usize> = tables
            .iter()
            .filter(|(_, streamed)| *streamed)
            .flat_map(|(reads, _)| reads.clone())
            .collect();
        assert_eq!(
            marked, streamed,
            "Select/binding fallback disagreement: {sql}"
        );
        tables
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    std::mem::take(&mut routes[0])
}

fn spatialbench() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

const TRIP_POINTS: [(&str, &str, u32); 2] = [
    ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ("trip", "t_dropoffloc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
];

/// requirements.rs: a Read eligible to stream only because the one other
/// Read of its input is its pair-join partner (the two under opposite inputs
/// of a join that emits pairs and whose condition includes a spatial
/// predicate) streams only as the fallback of an execution whose shared
/// table ran out of device memory. The plan keeps one shared resident table
/// of the input; the fallback tables stream the first partner in canonical
/// order (ties of the largest source) in a table of its own, beside its
/// partner's resident table: for an equality join with an ST_DWithin
/// residual (the SpatialBench self-join with its literal filter on the
/// first Read, the drop-off self-join with its literal filter on the second,
/// a LEFT join), a keyless ST_DWithin join, whose resident side may then be
/// partitioned, and such a self-join beside a point×region join, whose
/// region side stays apart. With that point×region join nested as the
/// self-join's right input, the left partner's other input carries pairs
/// and cannot stay resident beside a stream, so the right partner is the
/// fallback stream, with an equality key or without. Merge tier, native CPU
/// admission of every fallback choice.
#[test]
fn a_pair_join_partner_streams_only_as_a_fallback() {
    let dropoff = "SELECT COUNT(*) AS near_dropoffs FROM trip x JOIN trip y \
         ON x.t_custkey = y.t_custkey AND x.t_tripkey <> y.t_tripkey \
         AND ST_DWithin(ST_GeomFromWKB(x.t_dropoffloc), ST_GeomFromWKB(y.t_dropoffloc), 0.002) \
         WHERE ST_DWithin(ST_GeomFromWKB(y.t_dropoffloc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 1.0)";
    let left = "SELECT a.t_tripkey, c.t_tripkey AS other FROM trip a LEFT JOIN trip c \
         ON a.t_custkey = c.t_custkey \
         AND ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(c.t_pickuploc), 0.001)";
    let keyless = "SELECT COUNT(*) AS n FROM trip a JOIN trip b \
         ON ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc), 0.001)";
    let sources = NoPushdown(SizedSources(&[]));
    let catalog = spatialbench();
    for sql in [SELF_JOIN, dropoff, left, keyless] {
        assert_eq!(
            reads_in(&catalog, sql, &sources, &TRIP_POINTS),
            [trip(POINT, false), trip(POINT, false)],
            "{sql}"
        );
        assert_eq!(
            fallback_in(&catalog, sql, &sources, &TRIP_POINTS),
            [(vec![0], true), (vec![1], false)],
            "{sql}"
        );
    }
    let in_zone = "SELECT COUNT(*) AS n FROM trip t \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         JOIN trip u ON u.t_custkey = t.t_custkey \
         AND ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(u.t_pickuploc), 0.01)";
    assert_eq!(
        reads_in(&catalog, in_zone, &sources, &TRIP_POINTS),
        [trip(POINT, false), zone(), trip(POINT, false)]
    );
    assert_eq!(
        fallback_in(&catalog, in_zone, &sources, &TRIP_POINTS),
        [(vec![0], true), (vec![1], false), (vec![2], false)]
    );
    for key in ["u.t_custkey = t.t_custkey AND ", ""] {
        let zone_right = format!(
            "SELECT COUNT(*) AS n FROM trip u JOIN (trip t \
             JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))) \
             ON {key}ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(u.t_pickuploc), 0.01)"
        );
        assert_eq!(
            reads_in(&catalog, &zone_right, &sources, &TRIP_POINTS),
            [trip(POINT, false), trip(POINT, false), zone()],
            "{zone_right}"
        );
        assert_eq!(
            fallback_in(&catalog, &zone_right, &sources, &TRIP_POINTS),
            [(vec![0], false), (vec![1], true), (vec![2], false)],
            "{zone_right}"
        );
    }
}

/// requirements.rs: Reads of one input that are no pair-join partners, or
/// whose stream the narrowing rule already decides, have no fallback
/// stream. The three SpatialBench constant-side shapes (a scalar subquery
/// is no pair-producing join), a SEMI self-join with an ST_DWithin
/// condition, an equality self-join with no spatial predicate whose Points
/// one side decodes per row, and a
/// self-join of resident region operands share one table on a source that
/// pushes no filter; on a source that pushes the constant side's equality
/// filter, the other Read streams as it does without the partner rule.
/// Merge tier, native CPU admission.
#[test]
fn reads_that_are_no_pair_join_partners_have_no_fallback_stream() {
    let catalog = spatialbench();
    let exists = "SELECT COUNT(*) AS n FROM trip a WHERE EXISTS (SELECT 1 FROM trip c \
         WHERE a.t_custkey = c.t_custkey \
         AND ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(c.t_pickuploc), 0.001))";
    let keyed = "SELECT SUM(ST_X(ST_GeomFromWKB(a.t_pickuploc))) AS x FROM trip a JOIN trip c \
         ON a.t_custkey = c.t_custkey AND a.t_tripkey < c.t_tripkey";
    let regions = "SELECT COUNT(*) AS n FROM building a JOIN building b \
         ON ST_Intersects(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(b.b_boundary))";
    let constant_sides = [
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-shape/nv-shape-subquery-no-row/query.sql"),
        RADIUS,
        include_str!("../../../../tools/spatialbench_generalization/cases/novel-shape/nv-shape-zero-radius/query.sql"),
    ];
    let unpushed = NoPushdown(SizedSources(&[]));
    for sql in constant_sides.into_iter().chain([exists, keyed, regions]) {
        let reads = reads_in(&catalog, sql, &unpushed, &TRIP_POINTS);
        assert!(reads.iter().all(|read| !read.2), "{sql}: {reads:?}");
        assert_eq!(
            fallback_in(&catalog, sql, &unpushed, &TRIP_POINTS),
            [],
            "{sql}"
        );
    }
    for sql in constant_sides {
        assert_eq!(
            reads_in(&catalog, sql, &AnySource, &TRIP_POINTS)[0],
            trip(POINT, true),
            "{sql}"
        );
        assert_eq!(
            fallback_in(&catalog, sql, &AnySource, &TRIP_POINTS),
            [],
            "{sql}"
        );
    }
}
