-- xyz
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POINT Z (0 0 1)')),('a',ST_GeomFromText('POINT Z (4 0 2)')),
        ('a',ST_GeomFromText('POINT Z (0 3 3)')),('b',ST_GeomFromText('POINT Z (0 0 4)')),
        ('b',ST_GeomFromText('POINT Z (3 0 5)')),('b',ST_GeomFromText('POINT Z (0 2 6)'))
) SELECT grp, encode(ST_AsEWKB(g, 'NDR'), 'hex') AS geometry FROM src;

-- polygon
WITH src(grp,g) AS (
 VALUES ('a',ST_GeomFromText('POLYGON((0 0,3 0,0 2,0 0))')),
        ('a',ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))')),
        ('b',ST_GeomFromText('POLYGON((0 0,4 0,0 2,0 0))')),
        ('b',ST_GeomFromText('POLYGON((0 0,1 0,0 1,0 0))'))
) SELECT grp, encode(ST_AsEWKB(g, 'NDR'), 'hex') AS geometry FROM src;

-- multi
WITH src(grp,ord,g) AS (
 VALUES ('line',1,ST_GeomFromText('MULTILINESTRING((0 0,1 1),(2 2,3 3))')),
        ('line',2,ST_GeomFromText('LINESTRING(0 0,2 2)')),
        ('point',1,ST_GeomFromText('MULTIPOINT((0 0),(1 1))')),
        ('point',2,ST_GeomFromText('POINT(2 2)')),
        ('mixed',1,ST_GeomFromText('MULTIPOINT((0 0),(1 1))')),
        ('mixed',2,ST_GeomFromText('MULTILINESTRING((0 0,1 1))'))
) SELECT grp, ord, encode(ST_AsEWKB(g, 'NDR'), 'hex') AS geometry FROM src;

-- empty
WITH src(grp,g) AS (
 VALUES ('empty',ST_GeomFromText('POINT EMPTY')),('empty',ST_GeomFromText('POINT EMPTY')),
        ('null',NULL::geometry),('mixed',ST_GeomFromText('POINT EMPTY')),('mixed',NULL::geometry)
) SELECT grp, encode(ST_AsEWKB(g, 'NDR'), 'hex') AS geometry FROM src;

-- mixed_dimensions
SELECT encode(ST_AsEWKB(g, 'NDR'), 'hex') AS geometry FROM (VALUES (ST_GeomFromText('POINT (0 0)')),(ST_GeomFromText('POINT Z (1 1 2)'))) AS src(g);

