-- xyz_grouped_area
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POINT Z (0 0 1)')),('a',ST_GeomFromText('POINT Z (4 0 2)')),
        ('a',ST_GeomFromText('POINT Z (0 3 3)')),('b',ST_GeomFromText('POINT Z (0 0 4)')),
        ('b',ST_GeomFromText('POINT Z (3 0 5)')),('b',ST_GeomFromText('POINT Z (0 2 6)'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp ORDER BY grp;

-- xyz_grouped_topk
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POINT Z (0 0 1)')),('a',ST_GeomFromText('POINT Z (4 0 2)')),
        ('a',ST_GeomFromText('POINT Z (0 3 3)')),('b',ST_GeomFromText('POINT Z (0 0 4)')),
        ('b',ST_GeomFromText('POINT Z (3 0 5)')),('b',ST_GeomFromText('POINT Z (0 2 6)'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp ORDER BY area DESC,grp LIMIT 1;

-- xyz_guarded_area
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POINT Z (0 0 1)')),('a',ST_GeomFromText('POINT Z (4 0 2)')),
        ('a',ST_GeomFromText('POINT Z (0 3 3)')),('b',ST_GeomFromText('POINT Z (0 0 4)')),
        ('b',ST_GeomFromText('POINT Z (3 0 5)')),('b',ST_GeomFromText('POINT Z (0 2 6)'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp HAVING COUNT(*)>2 AND ST_Area(ST_ConvexHull(ST_Collect(g)))>4 ORDER BY grp;

-- xyz_visible_collect
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POINT Z (0 0 1)')),('a',ST_GeomFromText('POINT Z (4 0 2)')),
        ('a',ST_GeomFromText('POINT Z (0 3 3)')),('b',ST_GeomFromText('POINT Z (0 0 4)')),
        ('b',ST_GeomFromText('POINT Z (3 0 5)')),('b',ST_GeomFromText('POINT Z (0 2 6)'))
) SELECT grp,ST_NDims(ST_Collect(g)),ST_NPoints(ST_Collect(g)) FROM src GROUP BY grp ORDER BY grp;

-- mixed_dimensionality_error
SELECT ST_Area(ST_ConvexHull(ST_Collect(g))) FROM (VALUES (ST_GeomFromText('POINT (0 0)')),(ST_GeomFromText('POINT Z (1 1 2)'))) AS src(g);

-- polygon_grouped_area
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POLYGON((0 0,3 0,0 2,0 0))')),
        ('a',ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))')),
        ('b',ST_GeomFromText('POLYGON((0 0,4 0,0 2,0 0))')),
        ('b',ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp ORDER BY grp;

-- polygon_grouped_hull
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POLYGON((0 0,3 0,0 2,0 0))')),
        ('a',ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))')),
        ('b',ST_GeomFromText('POLYGON((0 0,4 0,0 2,0 0))')),
        ('b',ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area, ST_GeometryType(ST_Collect(g)) FROM src GROUP BY grp ORDER BY grp;

-- multi_family_collect
WITH src(grp,ord,g) AS (
 VALUES ('line',1,ST_GeomFromText('MULTILINESTRING((0 0,1 1),(2 2,3 3))')),
        ('line',2,ST_GeomFromText('LINESTRING(0 0,2 2)')),
        ('point',1,ST_GeomFromText('MULTIPOINT((0 0),(1 1))')),
        ('point',2,ST_GeomFromText('POINT(2 2)')),
        ('mixed',1,ST_GeomFromText('MULTIPOINT((0 0),(1 1))')),
        ('mixed',2,ST_GeomFromText('MULTILINESTRING((0 0,1 1))'))
) SELECT grp, ST_GeometryType(c), ST_NPoints(c), ST_NumGeometries(c), ST_AsText(c) FROM (SELECT grp,ST_Collect(g ORDER BY ord) AS c FROM src GROUP BY grp) t ORDER BY grp;

-- all_empty_envelope_only
WITH src(grp,g) AS (
 VALUES ('empty',ST_GeomFromText('POINT EMPTY')),('empty',ST_GeomFromText('POINT EMPTY')),
        ('null',NULL::geometry),('mixed',ST_GeomFromText('POINT EMPTY')),('mixed',NULL::geometry)
) SELECT grp, ST_AsText(ST_Envelope(ST_Collect(g))) FROM src GROUP BY grp ORDER BY grp;

-- all_empty_members_and_envelope
WITH src(grp,g) AS (
 VALUES ('empty',ST_GeomFromText('POINT EMPTY')),('empty',ST_GeomFromText('POINT EMPTY')),
        ('null',NULL::geometry),('mixed',ST_GeomFromText('POINT EMPTY')),('mixed',NULL::geometry)
) SELECT grp, ST_AsText(ST_Envelope(ST_Collect(g))),ST_AsText(ST_Collect(g)) FROM src GROUP BY grp ORDER BY grp;

