// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Captured geometry overloads resolve on type, not static families; family
//! restrictions belong to operation-body evaluation on present rows.
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn geometry_call(meaning: SqlMeaning) -> Option<&'static str> {
    use SqlMeaning::*;
    Some(match meaning {
        Intersects => "SELECT ST_Intersects({a}, {b}) FROM shapes",
        Contains => "SELECT ST_Contains({a}, {b}) FROM shapes",
        Within => "SELECT ST_Within({a}, {b}) FROM shapes",
        Covers => "SELECT ST_Covers({a}, {b}) FROM shapes",
        CoveredBy => "SELECT ST_CoveredBy({a}, {b}) FROM shapes",
        Touches => "SELECT ST_Touches({a}, {b}) FROM shapes",
        Equals => "SELECT ST_Equals({a}, {b}) FROM shapes",
        DWithin => "SELECT ST_DWithin({a}, {b}, 1.0) FROM shapes",
        Knn => {
            "SELECT l.id, r.id FROM shapes l JOIN shapes r \
             ON ST_KNN({l.a}, {r.b}, 2, FALSE)"
        }
        Distance => "SELECT ST_Distance({a}, {b}), {a} <-> {b} FROM shapes",
        DistanceSphere => {
            "SELECT ST_DistanceSphere({a}, {b}), ST_DistanceSphere({a}, {b}, 6371000.0) FROM shapes"
        }
        X => "SELECT ST_X({a}) FROM shapes",
        Y => "SELECT ST_Y({a}) FROM shapes",
        MakeLine => "SELECT ST_MakeLine({a}, {b}) FROM shapes",
        Length => "SELECT ST_Length({a}) FROM shapes",
        Area => "SELECT ST_Area({a}) FROM shapes",
        ConvexHull => "SELECT ST_ConvexHull({a}) FROM shapes",
        IsEmpty => "SELECT ST_IsEmpty({a}) FROM shapes",
        Centroid => "SELECT ST_Centroid({a}) FROM shapes",
        Envelope => "SELECT ST_Envelope({a}) FROM shapes",
        Boundary => "SELECT ST_Boundary({a}) FROM shapes",
        Buffer => "SELECT ST_Buffer({a}, 1.0) FROM shapes",
        NPoints => "SELECT ST_NPoints({a}) FROM shapes",
        GeometryType => "SELECT GeometryType({a}) FROM shapes",
        StGeometryType => "SELECT ST_GeometryType({a}) FROM shapes",
        XMin => "SELECT ST_XMin({a}) FROM shapes",
        YMin => "SELECT ST_YMin({a}) FROM shapes",
        XMax => "SELECT ST_XMax({a}) FROM shapes",
        YMax => "SELECT ST_YMax({a}) FROM shapes",
        Intersection => "SELECT ST_Intersection({a}, {b}) FROM shapes",
        Difference => "SELECT ST_Difference({a}, {b}) FROM shapes",
        Union => "SELECT ST_Union({a}, {b}) FROM shapes",
        SymDifference => "SELECT ST_SymDifference({a}, {b}) FROM shapes",
        Collect => "SELECT ST_Collect({a}) FROM shapes",
        ArrayAgg => "SELECT ST_Collect(ARRAY_AGG({a})) FROM shapes",
        SetSrid => "SELECT ST_SetSRID({a}, 0) FROM shapes",
        Transform => "SELECT ST_Transform(ST_SetSRID({a}, 4326), 3857) FROM shapes",
        MakeValid => "SELECT ST_MakeValid({a}) FROM shapes",
        UnaryUnion => "SELECT ST_UnaryUnion({a}) FROM shapes",
        CollectionExtract => "SELECT ST_CollectionExtract({a}, 3) FROM shapes",
        Srid => "SELECT ST_SRID({a}) FROM shapes",
        AsBinary => "SELECT ST_AsBinary({a}) FROM shapes",
        AsEwkb => "SELECT ST_AsEWKB({a}) FROM shapes",
        AsText => "SELECT ST_AsText({a}) FROM shapes",
        AsEwkt => "SELECT ST_AsEWKT({a}) FROM shapes",
        // Over geometry through the SQL oracle's implicit geometry-to-bytea cast.
        GeomFromWkb => "SELECT ST_GeomFromWKB({a}) FROM shapes",
        GeomFromText | MakeEnvelope | MakePoint | Floor | Extract | DatePart | Count | Average
        | Sum | Min | Max | BoolAnd | BoolOr | RowNumber | Rank | DenseRank | PercentRank
        | CumeDist | Ntile | Lag | Lead | FirstValue | LastValue | DateTrunc | Equality
        | LessThan | Addition | Subtraction | Division | Modulo | Multiplication | TextConcat
        | Replace | Unsupported => return None,
    })
}

const FAMILIES: [(&str, Family); 7] = [
    ("point", Family::Point),
    ("line", Family::LineString),
    ("polygon", Family::Polygon),
    ("multipoint", Family::MultiPoint),
    ("multiline", Family::MultiLineString),
    ("multipolygon", Family::MultiPolygon),
    ("collection", Family::GeometryCollection),
];

/// `shapes(id, g, <family>...)`: `g` is Geometry, each other column one
/// family; all are XY with SRID 0.
fn catalog() -> SqlCatalog {
    let column = |name: &str, family| {
        let typmod = GeometryTypmod {
            family,
            axes: Axes::XY,
            srid: 0,
        };
        SqlColumnSchema::new(name, typmod.value_type(true)).with_geometry_typmod(typmod)
    };
    let columns: Vec<_> = [SqlColumnSchema::new("id", ValueType::int64(false))]
        .into_iter()
        .chain([column("g", None)])
        .chain(
            FAMILIES
                .iter()
                .map(|(name, family)| column(name, Some(*family))),
        )
        .collect();
    let source_types = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "shapes",
            "shapes",
            "shapes:rows",
            columns,
            source_types,
        )])
        .unwrap();
    catalog
}

/// Each narrowed operand, as SQL over a row alias placeholder `{r}`.
fn narrowed() -> Vec<String> {
    FAMILIES
        .iter()
        .map(|(name, _)| format!("{{r}}{name}"))
        .chain([
            "ST_Centroid({r}g)".to_owned(),
            "ST_Buffer({r}g, 1.0)".to_owned(),
            "COALESCE({r}point, {r}line)".to_owned(),
        ])
        .collect()
}

fn call(template: &str, a: &str, b: &str) -> String {
    let side = |operand: &str, alias: &str| operand.replace("{r}", alias);
    template
        .replace("{l.a}", &side(a, "l."))
        .replace("{r.b}", &side(b, "r."))
        .replace("{a}", &side(a, ""))
        .replace("{b}", &side(b, ""))
}

fn outcome(sql: &str, catalog: &SqlCatalog) -> Result<(), SqlCode> {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(_) => Ok(()),
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => Err(d.code),
    }
}

#[test]
fn narrowed_geometry_binds_wherever_a_geometry_column_does() {
    let catalog = catalog();
    let meanings: Vec<_> = catalog
        .symbols
        .iter()
        .map(|symbol| symbol.meaning)
        .filter(|meaning| geometry_call(*meaning).is_some())
        .collect();
    assert!(meanings.contains(&SqlMeaning::Length), "{meanings:?}");
    for meaning in meanings {
        let template = geometry_call(meaning).unwrap();
        let generic = call(template, "{r}g", "{r}g");
        assert_eq!(outcome(&generic, &catalog), Ok(()), "{generic}");
        for operand in narrowed() {
            for sql in [
                call(template, &operand, "{r}g"),
                call(template, "{r}g", &operand),
            ] {
                assert_eq!(outcome(&sql, &catalog), Ok(()), "{sql}");
            }
        }
    }
}

/// Operation-body family errors remain subject to row demand, including
/// constant operands behind an empty filter.
#[test]
fn geometry_body_errors_do_not_prevent_binding() {
    let catalog = catalog();
    for sql in [
        "SELECT ST_X(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))')) FROM shapes WHERE false",
        "SELECT ST_Y(ST_MakeEnvelope(0, 0, 1, 1)) FROM shapes WHERE false",
        "SELECT ST_MakeLine(ST_MakeEnvelope(0, 0, 1, 1), ST_MakePoint(0, 0))",
        "SELECT ST_X(ST_GeomFromText('POINT(1 2)')) FROM shapes",
        "SELECT ST_X(NULL::geometry) FROM shapes",
        "SELECT ST_MakeLine(ST_MakeEnvelope(0, 0, 1, 1), point) FROM shapes",
        "SELECT ST_X(polygon) FROM shapes",
    ] {
        assert_eq!(outcome(sql, &catalog), Ok(()), "{sql}");
    }
}
