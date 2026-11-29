// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 Select cases for the delivery of region Reads: a `parcels` table
//! with a declared Polygon|MultiPolygon column, a `lots` table holding a
//! declared Point column, a declared region column and a column declared to
//! hold Points beside Polygons, and a Point-only `rides` table.
//!
//! Owns: that a Read whose decoded region columns are per-row operands
//! (measures, constructors, predicates and distances against constants,
//! projections, filters, ordering, grouping and windows over them, beside
//! per-row Point columns of the same Read) streams, as a Point side does;
//! and that a Read whose input some consumer needs whole stays resident:
//! a region Read the result keeps as is, the region side of a Point×region
//! join, a Read that also decodes a
//! family-discovering column, a constant side, a Read beside an unnarrowed
//! Read of its own input (a region self-join)
//! and a CTE joined to itself.
//! Every plan is one native admission accepts.
//! Does not own: region×region join sides (`stage_select_region_joins.rs`),
//! the observed-join sides (`stage_select_observed_families.rs`) or the GPU
//! results of streamed region Reads
//! (`crates/execution/tests/live/region_overlay_live.rs`). CPU only.

use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement::{self, Any, Region},
        Fusion, GeometryHints, SelectOptions,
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

/// Sources with known physical row counts, by input name.
struct Sized(&'static [(&'static str, u64)]);

impl GroupedSourceCatalog for Sized {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }

    fn row_count(&self, relation: &InputId) -> Option<u64> {
        self.0
            .iter()
            .find(|(name, _)| *name == relation.as_str())
            .map(|(_, rows)| *rows)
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
                    SqlColumnSchema::new("owner", ValueType::text(true)),
                    SqlColumnSchema::new("boundary", ValueType::binary(true)),
                ],
            ),
            source(
                "lots",
                vec![
                    SqlColumnSchema::new("lot_id", ValueType::int64(false)),
                    SqlColumnSchema::new("entrance", ValueType::binary(true)),
                    SqlColumnSchema::new("outline", ValueType::binary(true)),
                    SqlColumnSchema::new("mixed", ValueType::binary(true)),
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

/// GeoParquet-declared families of every geometry column.
fn declared() -> GeometryHints {
    [
        (
            "parcels",
            "boundary",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
        ("lots", "entrance", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("lots", "outline", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        (
            "lots",
            "mixed",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ),
        ("rides", "origin", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ]
    .into_iter()
    .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
    .collect()
}

type Reads = Vec<(String, Option<FamilyRequirement>, bool)>;

/// (input, uniform family, streamed) of every Read that decodes geometry, in
/// plan order, with fusion on and off (both must agree), after checking that
/// native admission accepts every input choice and that the source binding
/// streams exactly the Reads Select marked.
fn reads(sql: &str) -> Reads {
    let [fused, generic] = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog());
        config.geometry_hints = declared();
        config.select = SelectOptions::stage_route(fusion);
        let planned = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        let roles = planned.input_roles();
        planned
            .selection()
            .stage_plan()
            .unwrap_or_else(|| panic!("{sql}: not a stage plan"))
            .inputs
            .iter()
            .filter(|read| !read.families.is_empty())
            .map(|read| {
                let bound = roles
                    .iter()
                    .find(|table| table.reads.contains(&read.read))
                    .unwrap()
                    .streamed;
                assert_eq!(read.streamed, bound, "Select/binding delivery: {sql}");
                (read.input.clone(), read.uniform(), read.streamed)
            })
            .collect::<Reads>()
    });
    assert_eq!(fused, generic, "{sql}");
    fused
}

fn read(
    input: &str,
    family: FamilyRequirement,
    streamed: bool,
) -> (String, Option<FamilyRequirement>, bool) {
    (input.to_owned(), Some(family), streamed)
}

const P: &str = "ST_GeomFromWKB(p.boundary)";
const SQUARE: &str = "ST_GeomFromText('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))')";

/// Per-row work over one region column of the plan's only Read streams that
/// Read: measures and constructors, topology predicates and distances
/// against constants (filtered, projected or CASE-guarded), and filters,
/// ordering, LIMIT, grouping, DISTINCT and windows over that work.
#[test]
fn per_row_region_work_streams_its_read() {
    for sql in [
        "SELECT ST_Area(ST_GeomFromWKB(boundary)) AS a FROM parcels".to_owned(),
        format!("SELECT p.parcel_id, ST_Area({P}) AS a, ST_NPoints({P}) AS n FROM parcels p"),
        format!("SELECT p.parcel_id, ST_Centroid({P}) AS c, ST_Envelope({P}) AS e FROM parcels p"),
        format!("SELECT p.parcel_id, ST_Buffer({P}, 0.5) AS b FROM parcels p"),
        format!("SELECT p.parcel_id, ST_Area({P}) AS a FROM parcels p WHERE p.parcel_id > 3"),
        format!("SELECT p.parcel_id FROM parcels p WHERE ST_Intersects({P}, {SQUARE})"),
        format!("SELECT p.parcel_id FROM parcels p WHERE ST_Contains({SQUARE}, {P})"),
        format!(
            "SELECT p.parcel_id FROM parcels p \
             WHERE ST_Contains({P}, ST_GeomFromText('POINT(1 1)'))"
        ),
        format!("SELECT p.parcel_id, ST_Distance({P}, {SQUARE}) AS d FROM parcels p"),
        format!("SELECT p.parcel_id FROM parcels p WHERE ST_DWithin({P}, {SQUARE}, 2.0)"),
        format!("SELECT p.parcel_id, ST_Area(ST_Intersection({P}, {SQUARE})) AS i FROM parcels p"),
        format!(
            "SELECT p.parcel_id, CASE WHEN ST_Area({P}) > 1 THEN ST_NPoints({P}) END AS n \
             FROM parcels p"
        ),
        format!(
            "SELECT p.parcel_id, ST_Area({P}) AS a FROM parcels p \
             ORDER BY a DESC NULLS LAST, p.parcel_id LIMIT 5"
        ),
        format!(
            "SELECT p.owner, COUNT(*) AS n, SUM(ST_Area({P})) AS s FROM parcels p \
             WHERE ST_Intersects({P}, {SQUARE}) GROUP BY p.owner"
        ),
        format!("SELECT SUM(ST_Area({P})) AS s FROM parcels p"),
        format!("SELECT DISTINCT ST_NPoints({P}) AS n FROM parcels p"),
        format!(
            "SELECT p.parcel_id, RANK() OVER (PARTITION BY p.owner ORDER BY ST_Area({P})) AS r \
             FROM parcels p"
        ),
        "WITH big AS (SELECT parcel_id, ST_GeomFromWKB(boundary) AS g FROM parcels \
             WHERE ST_Area(ST_GeomFromWKB(boundary)) > 2) \
             SELECT parcel_id, ST_NPoints(g) AS n FROM big"
            .to_owned(),
    ] {
        assert_eq!(reads(&sql), [read("parcels", Region, true)], "{sql}");
    }
}

/// A region Read whose rows the result keeps unreduced, with their decoded
/// geometry as is, stays resident: streaming cannot lower the peak of a
/// result that holds every decoded row, and joining its pages adds to it.
/// The result keeps the column when a result geometry field carries it
/// (published, ordered, as a geometry CASE arm, beside per-row work on it);
/// it keeps every row when only Projects lie between the Read and the
/// result, or when a step that holds rows comes first: a Sort (also under a
/// LIMIT) or a join that emits pairs, which may repeat a row. A computed
/// geometry (ST_Buffer, ST_Intersection) is a new value, so its Read
/// streams; a published Point column streams as before.
#[test]
fn a_region_read_the_result_keeps_whole_stays_resident() {
    for sql in [
        format!("SELECT {P} AS g FROM parcels p"),
        format!("SELECT p.parcel_id, {P} AS g FROM parcels p ORDER BY p.parcel_id"),
        format!("SELECT p.parcel_id, {P} AS g FROM parcels p ORDER BY p.parcel_id LIMIT 5"),
        format!("SELECT p.parcel_id, {P} AS g, ST_Area({P}) AS a FROM parcels p"),
        format!("SELECT p.parcel_id, CASE WHEN ST_Area({P}) > 1 THEN {P} END AS g FROM parcels p"),
        format!(
            "WITH kept AS (SELECT parcel_id, {P} AS g FROM parcels p) \
             SELECT parcel_id, g FROM kept"
        ),
    ] {
        assert_eq!(reads(&sql), [read("parcels", Region, false)], "{sql}");
    }
    let sql = format!(
        "SELECT p.parcel_id, {P} AS g, r.ride_id, ST_X(ST_GeomFromWKB(r.origin)) AS x \
         FROM parcels p JOIN rides r ON r.ride_id = p.parcel_id"
    );
    assert_eq!(
        reads(&sql),
        [
            read("parcels", Region, false),
            read("rides", FamilyRequirement::Point, true)
        ],
        "{sql}"
    );
    for sql in [
        format!("SELECT p.parcel_id, ST_Buffer({P}, 0.5) AS g FROM parcels p"),
        format!("SELECT p.parcel_id, ST_Intersection({P}, {SQUARE}) AS g FROM parcels p"),
    ] {
        assert_eq!(reads(&sql), [read("parcels", Region, true)], "{sql}");
    }
    let sql = "SELECT ride_id, ST_GeomFromWKB(origin) AS g FROM rides";
    assert_eq!(
        reads(sql),
        [read("rides", FamilyRequirement::Point, true)],
        "{sql}"
    );
}

/// A result that keeps the decoded geometry of fewer rows than its region
/// Read holds streams that Read: a filter, a LIMIT or an aggregate drops
/// rows of each chunk before anything holds them, so only the survivors'
/// geometry stays, also when the result orders the survivors afterwards or
/// reads them through a CTE.
#[test]
fn a_region_read_the_result_keeps_reduced_streams() {
    for sql in [
        format!("SELECT p.parcel_id, {P} AS g FROM parcels p WHERE p.parcel_id % 7 = 0"),
        format!(
            "SELECT p.parcel_id, {P} AS g FROM parcels p WHERE ST_Area({P}) > 2 \
             ORDER BY p.parcel_id"
        ),
        format!("SELECT p.parcel_id, {P} AS g FROM parcels p LIMIT 5"),
        format!(
            "WITH kept AS (SELECT parcel_id, {P} AS g FROM parcels p) \
             SELECT parcel_id, g FROM kept WHERE parcel_id > 3"
        ),
    ] {
        assert_eq!(reads(&sql), [read("parcels", Region, true)], "{sql}");
    }
}

/// The keyless Point×Point join choice holds for a table that also decodes a
/// per-row region column: with both join columns decided Points and both
/// tables able to stream, the right side is the grid, partitionable under
/// ST_DWithin, and the left side streams, whatever their sizes. `lots` (10
/// rows, its `entrance` Points and `outline` regions) joined to `rides` (1M
/// rows) streams `lots` and grids `rides` whether or not the result also
/// measures `outline`.
#[test]
fn a_point_point_join_grids_its_right_side_beside_region_columns() {
    let sizes = Sized(&[("lots", 10), ("rides", 1_000_000)]);
    for area in ["", ", ST_Area(ST_GeomFromWKB(l.outline)) AS a"] {
        let sql = format!(
            "SELECT l.lot_id, r.ride_id{area} FROM lots l JOIN rides r \
             ON ST_DWithin(ST_GeomFromWKB(l.entrance), ST_GeomFromWKB(r.origin), 1.0)"
        );
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut config = FileQueryConfig::new(catalog());
            config.geometry_hints = declared();
            config.select = SelectOptions::stage_route(fusion);
            let planned = plan_file_query(
                &sql,
                &config,
                &sizes,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
            cugeo_geometry_cases::assert_native_admits(&sql, &planned);
            let plan = planned
                .selection()
                .stage_plan()
                .unwrap_or_else(|| panic!("{sql}: not a stage plan"));
            let delivery: Vec<_> = plan
                .inputs
                .iter()
                .map(|read| (read.input.as_str(), read.streamed, read.grid.is_some()))
                .collect();
            assert_eq!(
                delivery,
                [("lots", true, false), ("rides", false, true)],
                "{sql} {fusion:?}"
            );
        }
    }
}

/// A Read decoding a per-row Point column and a per-row region column
/// streams; a Read that also decodes a column declared to hold Points beside
/// Polygons (the family-discovering decode) stays resident.
#[test]
fn point_and_region_columns_of_one_read_stream_together() {
    let sql = "SELECT lot_id, ST_X(ST_GeomFromWKB(entrance)) AS x, \
               ST_Area(ST_GeomFromWKB(outline)) AS a FROM lots";
    assert_eq!(reads(sql), [("lots".to_owned(), None, true)], "{sql}");
    let sql = "SELECT lot_id, ST_Area(ST_GeomFromWKB(outline)) AS a, \
               ST_Area(ST_GeomFromWKB(mixed)) AS m FROM lots";
    assert_eq!(reads(sql), [("lots".to_owned(), None, false)], "{sql}");
    let sql = "SELECT lot_id, ST_Area(ST_GeomFromWKB(mixed)) AS m FROM lots";
    assert_eq!(reads(sql), [read("lots", Any, false)], "{sql}");
}

/// The region side of a Point×region join stays resident (the stage indexes
/// it and probes it with every Point, which stream), also when per-row
/// region work reads it besides the join, in either operand or input order
/// and in INNER, LEFT, EXISTS and NOT EXISTS joins.
#[test]
fn the_region_side_of_a_point_region_join_stays_resident() {
    let r = "ST_GeomFromWKB(r.origin)";
    for sql in [
        format!(
            "SELECT p.parcel_id, COUNT(*) AS n FROM rides r JOIN parcels p \
             ON ST_Within({r}, {P}) GROUP BY p.parcel_id"
        ),
        format!(
            "SELECT p.parcel_id, ST_Area({P}) AS a, r.ride_id FROM parcels p JOIN rides r \
             ON ST_Contains({P}, {r})"
        ),
        format!(
            "SELECT p.parcel_id, r.ride_id FROM parcels p LEFT JOIN rides r \
             ON ST_Intersects({r}, {P}) WHERE ST_Area({P}) > 1"
        ),
        format!(
            "SELECT p.parcel_id FROM parcels p WHERE EXISTS \
             (SELECT 1 FROM rides r WHERE ST_Contains({P}, {r}))"
        ),
        format!(
            "SELECT p.parcel_id FROM parcels p WHERE NOT EXISTS \
             (SELECT 1 FROM rides r WHERE ST_Contains({P}, {r}))"
        ),
    ] {
        let reads = reads(&sql);
        assert!(
            reads.contains(&read("parcels", Region, false)),
            "{sql}: {reads:?}"
        );
    }
}

/// A region self-join reads its input twice: as a region×region SPATIAL_JOIN
/// neither Read streams beside the other, unnarrowed one. A scan filter that narrows one side lets the other
/// stream as the region×region probe beside it, the narrowed side resident.
#[test]
fn a_region_self_join_streams_only_beside_a_narrowed_side() {
    let a = "ST_GeomFromWKB(a.boundary)";
    let b = "ST_GeomFromWKB(b.boundary)";
    let join = format!(
        "SELECT a.parcel_id, b.parcel_id, ST_Area(ST_Intersection({a}, {b})) AS o \
         FROM parcels a JOIN parcels b \
         ON a.parcel_id < b.parcel_id AND ST_Intersects({a}, {b})"
    );
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = declared();
    config.select = SelectOptions::stage_route(Fusion::Enabled);
    let planned = plan_file_query(
        &join,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .unwrap_or_else(|error| panic!("{join}: {error}"));
    assert!(
        planned.selection().summary().contains("SPATIAL_JOIN"),
        "{join}: {}",
        planned.selection().summary()
    );
    assert_eq!(
        reads(&join),
        [
            read("parcels", Region, false),
            read("parcels", Region, false)
        ],
        "{join}"
    );
    let narrowed = format!("{join} WHERE b.owner = 'city'");
    assert_eq!(
        reads(&narrowed),
        [
            read("parcels", Region, true),
            read("parcels", Region, false)
        ],
        "{narrowed}"
    );
}

/// A region Read whose rows reach a constant, that shares its input with an
/// unnarrowed Read, or that a join meets on both inputs (a CTE joined to
/// itself) needs the whole input: it stays resident.
#[test]
fn a_region_read_some_consumer_needs_whole_stays_resident() {
    let sql = format!(
        "SELECT r.ride_id FROM rides r WHERE ST_Within(ST_GeomFromWKB(r.origin), \
         (SELECT {P} FROM parcels p WHERE p.parcel_id = 7))"
    );
    let reads_of = reads(&sql);
    assert!(
        reads_of
            .iter()
            .any(|(input, _, streamed)| input == "parcels" && !streamed),
        "{sql}: {reads_of:?}"
    );
    for sql in [
        format!(
            "SELECT p.parcel_id FROM parcels p \
             WHERE ST_Area({P}) > (SELECT AVG(ST_Area(ST_GeomFromWKB(boundary))) FROM parcels)"
        ),
        "WITH s AS (SELECT parcel_id, ST_Area(ST_GeomFromWKB(boundary)) AS a FROM parcels) \
             SELECT x.parcel_id FROM s x JOIN s y ON x.parcel_id = y.parcel_id WHERE x.a > 1"
            .to_owned(),
    ] {
        let reads_of = reads(&sql);
        assert!(
            reads_of
                .iter()
                .all(|(input, _, streamed)| input != "parcels" || !streamed),
            "{sql}: {reads_of:?}"
        );
    }
}
