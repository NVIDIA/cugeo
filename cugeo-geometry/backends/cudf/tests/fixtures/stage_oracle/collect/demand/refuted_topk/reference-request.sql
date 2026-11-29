-- count_gated_topk
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp HAVING COUNT(*) > 2 ORDER BY area DESC,grp LIMIT 1;

-- demanded_topk
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp ORDER BY area DESC,grp LIMIT 1;

-- demand_first_topk
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
)
, counts AS MATERIALIZED (SELECT grp,COUNT(*) AS n FROM src GROUP BY grp)
SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src WHERE grp IN (SELECT grp FROM counts WHERE n > 2) GROUP BY grp ORDER BY area DESC,grp LIMIT 1;

