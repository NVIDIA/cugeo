-- mixed_family_topk
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(1 1)')),
        ('line',ST_GeomFromText('LINESTRING(10 10,11 10)'))
) SELECT grp,ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp ORDER BY area DESC,grp LIMIT 1;

-- exact_inputs
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(1 1)')),
        ('line',ST_GeomFromText('LINESTRING(10 10,11 10)'))
) SELECT grp,encode(ST_AsEWKB(g,'NDR'),'hex') AS geometry FROM src;

