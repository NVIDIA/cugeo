// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The generated query corpus of the admission oracle: chains of two
//! and three relations from a fixed vocabulary (per-row Points, regions,
//! keyed rows, the PAIRS of an equality or spatial join, a breaker over the
//! Points, constants), each joined to an earlier one by every predicate their
//! columns admit (kNN also over computed per-row operands and as a PostgreSQL
//! LATERAL join, trip keys also by a
//! residual-only comparison with no equality key), under counting, a count
//! over a LIMIT whose rows keep no column, grouped top-k and (two relations)
//! ordered consumers, and (two relations) with and without a Point filter;
//! text concatenation and replace over spatial and equality PAIRS,
//! null-extended rows and GROUP BY keys; and two ROW_NUMBER ranks joined by
//! equality.

/// A relation of the vocabulary and the columns joins can use.
struct Item {
    from: &'static str,
    /// Two per-row Point expressions.
    points: Option<(&'static str, &'static str)>,
    region: Option<&'static str>,
    /// A trip key (self joins of the Points).
    trip: Option<&'static str>,
    /// A customer key.
    customer: Option<&'static str>,
    /// A zero-or-one row: joined by CROSS JOIN, filtered on this condition.
    constant: Option<&'static str>,
    key: &'static str,
}

const POINTS: &str = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, \
     ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t)";

const ITEMS: &[Item] = &[
    Item {
        from: "s a",
        points: Some(("a.g", "a.h")),
        region: None,
        trip: Some("a.k"),
        customer: Some("a.c"),
        constant: None,
        key: "a.k",
    },
    Item {
        from: "s b",
        points: Some(("b.g", "b.h")),
        region: None,
        trip: Some("b.k"),
        customer: Some("b.c"),
        constant: None,
        key: "b.c",
    },
    Item {
        from: "zone z",
        points: None,
        region: Some("ST_GeomFromWKB(z.z_boundary)"),
        trip: None,
        customer: None,
        constant: None,
        key: "z.z_zonekey",
    },
    Item {
        from: "building bu",
        points: None,
        region: Some("ST_GeomFromWKB(bu.b_boundary)"),
        trip: None,
        customer: None,
        constant: None,
        key: "bu.b_buildingkey",
    },
    Item {
        from: "customer cu",
        points: None,
        region: None,
        trip: None,
        customer: Some("cu.c_custkey"),
        constant: None,
        key: "cu.c_custkey",
    },
    Item {
        from: "(SELECT cx.c_custkey AS ck FROM customer cx JOIN customer cy \
               ON cx.c_custkey = cy.c_custkey) j",
        points: None,
        region: None,
        trip: None,
        customer: Some("j.ck"),
        constant: None,
        key: "j.ck",
    },
    Item {
        from: "(SELECT sp.c AS pc, zp.z_zonekey AS zk FROM s sp JOIN zone zp \
               ON ST_Within(sp.g, ST_GeomFromWKB(zp.z_boundary))) p",
        points: None,
        region: None,
        trip: None,
        customer: Some("p.pc"),
        constant: None,
        key: "p.zk",
    },
    Item {
        from: "(SELECT sx.c AS gc, COUNT(*) AS m FROM s sx GROUP BY sx.c) x",
        points: None,
        region: None,
        trip: None,
        customer: Some("x.gc"),
        constant: None,
        key: "x.gc",
    },
    Item {
        from: "(SELECT COUNT(*) AS n0 FROM customer) q",
        points: None,
        region: None,
        trip: None,
        customer: None,
        constant: Some("q.n0 > 0"),
        key: "q.n0",
    },
    Item {
        from: "(SELECT MAX(sr.f) AS mf FROM s sr) r",
        points: None,
        region: None,
        trip: None,
        customer: None,
        constant: Some("r.mf IS NOT NULL"),
        key: "r.mf",
    },
];

/// Every kNN operand pair joining `item` to `earlier`, with its k: the
/// columns, then the same rows computed per row (a constructed Point against
/// a region's centroid; two Points projected to UTM zone 18N).
fn knn_operands(earlier: &Item, item: &Item) -> Vec<(String, String, u32)> {
    let mut found = Vec::new();
    if let (Some((g, _)), Some(region)) = (earlier.points, item.region) {
        found.push((g.to_owned(), region.to_owned(), 3));
        found.push((
            format!("ST_Point(ST_X({g}), ST_Y({g}))"),
            format!("ST_Centroid({region})"),
            3,
        ));
    }
    if let (Some((g, _)), Some((_, h))) = (earlier.points, item.points) {
        let utm = |p: &str| format!("ST_Transform(ST_SetSRID({p}, 4326), 32618)");
        found.push((g.to_owned(), h.to_owned(), 2));
        found.push((utm(g), utm(h), 2));
    }
    found
}

/// Every predicate joining `item` to `earlier`.
fn predicates(earlier: &Item, item: &Item) -> Vec<String> {
    let mut found = Vec::new();
    if let (Some((g, _)), Some(region)) = (earlier.points, item.region) {
        found.push(format!("ST_Within({g}, {region})"));
    }
    if let (Some(region), Some((g, _))) = (earlier.region, item.points) {
        found.push(format!("ST_Intersects({region}, {g})"));
    }
    if let (Some((g, _)), Some((_, h))) = (earlier.points, item.points) {
        found.push(format!("ST_DWithin({g}, {h}, 0.01)"));
    }
    for (query, target, k) in knn_operands(earlier, item) {
        found.push(format!("ST_KNN({query}, {target}, {k}, FALSE)"));
    }
    if let (Some(left), Some(right)) = (earlier.trip, item.trip) {
        found.push(format!("{left} = {right}"));
        found.push(format!("{left} < {right}"));
    }
    if let (Some(left), Some(right)) = (earlier.customer, item.customer) {
        found.push(format!("{left} = {right}"));
    }
    found
}

/// Every PostgreSQL LATERAL kNN join of `item` to `earlier`, which ranks
/// NULL and EMPTY operands last.
fn laterals(earlier: &Item, item: &Item) -> Vec<String> {
    let alias = item.from.rsplit(' ').next().unwrap();
    knn_operands(earlier, item)
        .into_iter()
        .map(|(query, target, k)| {
            format!(
                "CROSS JOIN LATERAL (SELECT * FROM {} ORDER BY {query} <-> {target} LIMIT {k}) {alias}",
                item.from
            )
        })
        .collect()
}

/// FROM clauses and WHERE conjuncts of every chain of `length` items whose
/// first item is no constant; with `lateral`, only the chains with at least
/// one LATERAL kNN join.
fn chains(length: usize, lateral: bool) -> Vec<(Vec<usize>, String, Vec<String>)> {
    let mut chains: Vec<(Vec<usize>, String, Vec<String>)> = ITEMS
        .iter()
        .enumerate()
        .filter(|(_, item)| item.constant.is_none())
        .map(|(index, item)| (vec![index], item.from.to_owned(), Vec::new()))
        .collect();
    for _ in 1..length {
        let mut next = Vec::new();
        for (used, from, conditions) in &chains {
            for (index, item) in ITEMS.iter().enumerate() {
                if used.contains(&index) {
                    continue;
                }
                let mut used = used.clone();
                used.push(index);
                if let Some(constant) = item.constant {
                    let mut conditions = conditions.clone();
                    conditions.push(constant.to_owned());
                    next.push((used, format!("{from} CROSS JOIN {}", item.from), conditions));
                    continue;
                }
                for earlier in &used[..used.len() - 1] {
                    for predicate in predicates(&ITEMS[*earlier], item) {
                        next.push((
                            used.clone(),
                            format!("{from} JOIN {} ON {predicate}", item.from),
                            conditions.clone(),
                        ));
                    }
                    if lateral {
                        for join in laterals(&ITEMS[*earlier], item) {
                            next.push((used.clone(), format!("{from} {join}"), conditions.clone()));
                        }
                    }
                }
            }
        }
        chains = next;
    }
    chains.retain(|(_, from, _)| from.contains("LATERAL") == lateral);
    chains
}

const NEAR: &str = "ST_DWithin({g}, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)";

/// The generated queries, in a fixed order: the LATERAL chains follow the
/// others, then counts over a LIMIT, computed region joins, computed region
/// predicates per row and geometry over null-extended pairs.
pub fn queries() -> Vec<String> {
    let mut queries = Vec::new();
    let mut limited = Vec::new();
    for (lateral, length) in [(false, 2), (false, 3), (true, 2), (true, 3)] {
        for (used, from, conditions) in chains(length, lateral) {
            let first = &ITEMS[used[0]];
            let key = first.key;
            let filters: Vec<Option<String>> = match first.points {
                Some((g, _)) if length == 2 => vec![None, Some(NEAR.replace("{g}", g))],
                _ => vec![None],
            };
            for filter in filters {
                let mut conditions = conditions.clone();
                conditions.extend(filter);
                let condition = if conditions.is_empty() {
                    String::new()
                } else {
                    format!(" WHERE {}", conditions.join(" AND "))
                };
                queries.push(format!(
                    "{POINTS} SELECT COUNT(*) AS n FROM {from}{condition}"
                ));
                queries.push(format!(
                    "{POINTS} SELECT {key} AS key, COUNT(*) AS n FROM {from}{condition} \
                     GROUP BY {key} ORDER BY n DESC, {key} LIMIT 10"
                ));
                limited.push(format!(
                    "{POINTS} SELECT COUNT(*) AS n FROM \
                     (SELECT 1 FROM {from}{condition} LIMIT 7) AS limited"
                ));
                if length == 2 {
                    queries.push(format!(
                        "{POINTS} SELECT {key} AS key FROM {from}{condition} ORDER BY {key} LIMIT 5"
                    ));
                }
            }
        }
    }
    queries.extend(limited);
    for predicate in ["ST_Intersects", "ST_Contains", "ST_Touches"] {
        let a = "ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.25)";
        let b = "ST_Buffer(ST_GeomFromWKB(bu.b_boundary), 0.5)";
        queries.push(format!("SELECT z.z_zonekey, bu.b_buildingkey FROM zone z JOIN building bu ON {predicate}({a}, {b})"));
        queries.push(format!("SELECT z.z_zonekey, bu.b_buildingkey FROM zone z, building bu WHERE {predicate}({b}, {a})"));
        queries.push(format!("WITH z AS (SELECT z.z_zonekey AS k, {a} AS g FROM zone z ORDER BY z.z_zonekey LIMIT 3), bu AS (SELECT bu.b_buildingkey AS k, {b} AS g FROM building bu) SELECT z.k, bu.k FROM z JOIN bu ON {predicate}(z.g, bu.g)"));
        for not in ["", "NOT "] {
            queries.push(format!("SELECT z.z_zonekey, z.z_subtype, {a} AS g FROM zone z WHERE {not}EXISTS (SELECT 1 FROM building bu WHERE {predicate}({a}, {b}))"));
            queries.push(format!("WITH z AS (SELECT z.z_zonekey AS k, {a} AS g FROM zone z), bu AS (SELECT {b} AS g FROM building bu) SELECT z.* FROM z WHERE {not}EXISTS (SELECT 1 FROM bu WHERE {predicate}(bu.g, z.g))"));
        }
    }
    for predicate in ["ST_Intersects", "ST_Contains"] {
        let source = "ST_GeomFromWKB(z.z_boundary)";
        let buffered = "ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.1)";
        let pairs = format!("SELECT z.z_zonekey AS k, bu.b_buildingkey AS b, ST_GeomFromWKB(bu.b_boundary) AS g, {buffered} AS r FROM zone z JOIN building bu ON z.z_zonekey = bu.b_buildingkey");
        queries.push(format!(
            "SELECT z.z_zonekey, {predicate}({source}, {buffered}) FROM zone z"
        ));
        queries.push(format!(
            "SELECT z.z_zonekey FROM zone z WHERE {predicate}({buffered}, {source})"
        ));
        queries.push(format!(
            "WITH p AS ({pairs}) SELECT k, b, {predicate}(r, g) FROM p"
        ));
        queries.push(format!("WITH p AS ({pairs} ORDER BY z.z_zonekey DESC LIMIT 5) SELECT k, b FROM p WHERE {predicate}(g, r)"));
        queries.push(format!("SELECT z.z_zonekey, bu.b_buildingkey, {predicate}(ST_GeomFromWKB(bu.b_boundary), {buffered}) FROM zone z LEFT JOIN building bu ON z.z_zonekey = bu.b_buildingkey"));
    }
    queries.extend([
        "SELECT t_tripkey, ST_Boundary(ST_GeomFromWKB(t_pickuploc)) FROM trip".into(),
        "SELECT z_zonekey, ST_Boundary(ST_GeomFromWKB(z_boundary)) FROM zone".into(),
        "SELECT CASE WHEN z_zonekey > 0 THEN ST_Boundary(ST_GeomFromWKB(z_boundary)) ELSE NULL::geometry END FROM zone".into(),
        "SELECT ST_AsEWKB(ST_Boundary(ST_GeomFromWKB(z_boundary))) FROM zone ORDER BY z_zonekey DESC LIMIT 3".into(),
    ]);
    for guard in ["< 0", "> 0"] {
        queries.push(format!("SELECT (SELECT t_fare/t_fare FROM trip WHERE t_fare=0 ORDER BY t_tripkey LIMIT 1) AS r FROM (SELECT * FROM trip WHERE t_tripkey {guard}) q"));
        queries.push(format!("SELECT t_tripkey FROM trip WHERE t_tripkey {guard} AND t_fare IN (SELECT t_fare/t_fare FROM trip WHERE t_fare=0 ORDER BY t_tripkey LIMIT 1)"));
        queries.push(format!("WITH j AS (SELECT a.t_tripkey AS k,a.t_fare AS f FROM trip a JOIN trip b ON a.t_tripkey=b.t_tripkey) SELECT (SELECT f/f FROM j WHERE f=0 LIMIT 1) AS r FROM (SELECT * FROM j WHERE k {guard}) q"));
    }
    queries.extend([
        "SELECT c,(SELECT t_tripkey FROM trip ORDER BY t_tripkey LIMIT 1) AS r \
         FROM (SELECT count(*) AS c FROM trip) q"
            .into(),
        "SELECT c FROM (SELECT count(*) AS c FROM trip) q \
         WHERE c IN (SELECT t_tripkey FROM trip ORDER BY t_tripkey LIMIT 1)"
            .into(),
        "WITH j AS (SELECT a.t_tripkey AS k,a.t_fare AS f FROM trip a \
         JOIN trip b ON a.t_tripkey=b.t_tripkey) SELECT q.f,(SELECT max(k) FROM j) AS r \
         FROM (SELECT * FROM j ORDER BY f DESC,k LIMIT 2) q"
            .into(),
        "WITH j AS (SELECT a.t_tripkey AS k,a.t_fare AS f FROM trip a \
         JOIN trip b ON a.t_tripkey=b.t_tripkey) SELECT f \
         FROM (SELECT * FROM j ORDER BY f DESC,k LIMIT 2) q \
         WHERE f IN (SELECT f+k FROM j)"
            .into(),
    ]);
    for guard in ["= 0", "> 0"] {
        queries.push(format!(
            "SELECT c,(SELECT t_tripkey FROM trip ORDER BY t_tripkey LIMIT 1) AS r \
             FROM (SELECT count(*) AS c FROM trip WHERE t_fare>0 HAVING count(*) {guard}) q"
        ));
        queries.push(format!(
            "SELECT k,c,(SELECT max(t_fare) FROM trip) AS r FROM \
             (SELECT t_tripkey AS k,count(*) AS c FROM trip GROUP BY t_tripkey \
              HAVING count(*) {guard}) q"
        ));
    }
    for (table, key, geometry, payload) in [
        ("building", "b_buildingkey", "b_boundary", "b_name"),
        ("trip", "t_tripkey", "t_pickuploc", "t_tip"),
    ] {
        for value in [
            "ST_Buffer(ST_GeomFromWKB(g.geom), 0.001)",
            "ST_Buffer(ST_GeomFromWKB(g.geom), 0.001, 'quad_segs=4')",
            "ST_Buffer(ST_GeomFromWKB(g.geom), 0.001, 'unknown=8')",
            "ST_Centroid(ST_GeomFromWKB(g.geom))",
            "ST_ConvexHull(ST_GeomFromWKB(g.geom))",
            "ST_MakePoint(ST_X(ST_Centroid(ST_GeomFromWKB(g.geom))), 2::float8)",
            "ST_MakeEnvelope(p.key::float8, ST_Y(ST_Centroid(ST_GeomFromWKB(g.geom))), p.key::float8 + 1, 4::float8)",
            "CASE WHEN p.key = 1 THEN ST_Point(p.key::float8, 2::float8) ELSE ST_GeomFromWKB(g.geom) END",
            "ST_Transform(ST_GeomFromWKB(g.geom), 3857)",
            "ST_SetSRID(ST_GeomFromWKB(g.geom), 4326)",
            "ST_SetSRID(ST_Centroid(ST_GeomFromWKB(g.geom)), 1000000)",
            "ST_MakeValid(ST_GeomFromWKB(g.geom))",
            "ST_MakeValid(ST_GeomFromWKB(g.geom), 'method=unknown')",
        ] {
            queries.push(format!(
                "WITH picked AS (SELECT {key} AS key, {payload} AS payload FROM {table} WHERE {key} <= 3), \
                 selector AS (SELECT CASE WHEN {key} = 4 THEN 1 ELSE {key} END AS key FROM {table} WHERE {key} <= 4), \
                 geometry_source AS (SELECT {key} AS key, {geometry} AS geom FROM {table} WHERE {key} <= 3 AND {key} <> 2) \
                 SELECT p.key, p.payload, {value} AS geom FROM picked p JOIN selector s ON p.key = s.key \
                 LEFT JOIN geometry_source g ON p.key = g.key"
            ));
        }
    }
    queries.push("SELECT t.t_tripkey, b.b_buildingkey FROM trip t JOIN building b ON ST_Intersects(ST_Transform(ST_Centroid(ST_GeomFromWKB(t.t_pickuploc)),3857), ST_Transform(ST_Buffer(ST_GeomFromWKB(b.b_boundary),0.1),3857))".into());
    queries.push("SELECT t_tripkey FROM trip WHERE ST_DWithin(ST_Transform(ST_GeomFromWKB(t_pickuploc),3857),ST_GeomFromText('POINT(0 0)'),0.1)".into());
    queries.push("SELECT t.t_tripkey, b.b_buildingkey FROM trip t JOIN building b ON ST_Intersects(ST_SetSRID(ST_Centroid(ST_GeomFromWKB(t.t_pickuploc)),4326), ST_SetSRID(ST_Buffer(ST_GeomFromWKB(b.b_boundary),0.1),4326))".into());
    queries.push("SELECT t_tripkey FROM trip WHERE ST_DWithin(ST_SetSRID(ST_GeomFromWKB(t_pickuploc),4326),ST_SetSRID(ST_GeomFromText('POINT(0 0)'),4326),0.1)".into());

    for expression in [
        "ST_X(a.g) * ST_Y(a.h)",
        "ST_X(a.g) + (ST_Y(a.h) - ST_X(a.g)) * 0.125",
        "CASE WHEN a.k > 0 THEN ST_X(a.g) * ST_Y(a.h) ELSE 0::float8 END",
        "CASE WHEN a.k > 0 AND ST_X(a.g) * ST_Y(a.h) > 0 THEN 1::float8 ELSE 0::float8 END",
    ] {
        queries.push(format!("{POINTS} SELECT a.k, {expression} AS v FROM s a"));
    }
    queries.extend(
        SCALAR_HULLS_BESIDE_POINT_HULLS
            .iter()
            .map(|sql| (*sql).to_owned()),
    );
    for value in [
        "z.z_name || '/' || bu.b_name",
        "replace(z.z_name, ' ', bu.b_name)",
        "replace(z.z_name || bu.b_name, 'a', '')",
    ] {
        let pairs = "zone z JOIN building bu ON ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(bu.b_boundary))";
        queries.push(format!(
            "SELECT z.z_zonekey, bu.b_buildingkey, {value} AS v FROM {pairs}"
        ));
        queries.push(format!(
            "SELECT {value} AS v, COUNT(*) AS n FROM {pairs} GROUP BY {value}"
        ));
        queries.push(format!("SELECT z.z_zonekey, {value} AS v FROM zone z LEFT JOIN building bu ON z.z_zonekey = bu.b_buildingkey"));
    }
    for value in [
        "cu.c_name || ':' || a.k::text",
        "replace(cu.c_name, '#', a.k::text)",
    ] {
        queries.push(format!("{POINTS} SELECT a.k, {value} AS v FROM s a JOIN customer cu ON a.c = cu.c_custkey WHERE {value} <> ''"));
    }
    queries.push("SELECT ST_CollectionExtract(ST_GeomFromWKB(z_boundary), 3) FROM zone".into());
    queries.push("SELECT ST_UnaryUnion(ST_GeomFromWKB(z_boundary)), ST_Area(ST_UnaryUnion(ST_CollectionExtract(ST_GeomFromWKB(z_boundary), 3))) FROM zone".into());
    queries.push("SELECT ST_CollectionExtract(ST_GeomFromWKB(z_boundary), 3) FROM zone WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_GeomFromWKB(z_boundary), 3))".into());
    queries.push(
        "SELECT k FROM (SELECT t_tripkey AS k, \
        ST_GeomFromWKB(t_pickuploc) AS g, ST_GeomFromWKB(t_dropoffloc) AS h, \
        NULLIF(t_distance::float8, 0.0) AS radius FROM trip) s \
        WHERE ST_DWithin(g, h, radius)"
            .into(),
    );
    // Two ROW_NUMBER ranks joined by equality: ranks with and without ORDER
    // BY or PARTITION BY, read or only joined on, the join INNER or LEFT,
    // a FILTER between the join and a SORT by either side's rank in either
    // direction.
    for (window, join, filter, order) in [
        ("", "JOIN", "", "z.rn"),
        ("ORDER BY z_zonekey", "JOIN", "", "z.rn"),
        ("ORDER BY z_zonekey", "JOIN", " WHERE z.k <> b.k", "b.rn"),
        ("ORDER BY z_zonekey", "JOIN", "", "z.rn DESC"),
        (
            "PARTITION BY z_subtype ORDER BY z_zonekey",
            "JOIN",
            "",
            "z.rn",
        ),
        ("ORDER BY z_zonekey", "LEFT JOIN", "", "z.rn"),
    ] {
        for read in ["z.k, b.k", "z.rn, z.k, b.k"] {
            queries.push(format!(
                "WITH z AS (SELECT z_zonekey AS k, ROW_NUMBER() OVER ({window}) AS rn FROM zone), \
                 b AS (SELECT b_buildingkey AS k, ROW_NUMBER() OVER (ORDER BY b_buildingkey) AS rn \
                 FROM building) SELECT {read} FROM z {join} b ON z.rn = b.rn{filter} ORDER BY {order}"
            ));
        }
    }
    queries
}

/// Per-row ST_ConvexHull and ST_Area beside the grouped Point hull area of
/// the same Aggregate: in a Project item, as a grouping key and in HAVING.
pub(super) const SCALAR_HULLS_BESIDE_POINT_HULLS: &[&str] = &[
    "SELECT ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(t_pickuploc)))) AS a, \
     ST_NPoints(ST_ConvexHull(ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))'))) AS n FROM trip",
    "SELECT ST_NPoints(ST_ConvexHull(ST_GeomFromWKB(t_dropoffloc))) AS k, \
     ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(t_pickuploc)))) AS a FROM trip GROUP BY 1",
    "SELECT t_custkey, ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(t_pickuploc)))) AS a, \
     ST_Area(ST_ConvexHull(ST_GeomFromText('POLYGON((0 0,2 0,0 2,0 0))'))) AS s FROM trip \
     GROUP BY t_custkey \
     HAVING ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(t_pickuploc)))) >= 0 \
     AND ST_Area(ST_ConvexHull(ST_GeomFromText('POLYGON((0 0,2 0,0 2,0 0))'))) > 1",
];

pub(super) fn wkb_output_joins() -> Vec<String> {
    [
        "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        "ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
        "ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 0.1)",
    ]
    .into_iter()
    .map(|predicate| {
        format!("SELECT t.t_pickuploc, z.z_boundary FROM trip t JOIN zone z ON {predicate}")
    })
    .collect()
}
