-- mixed_guarded_and
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp,ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp HAVING COUNT(*)>2 AND ST_Area(ST_ConvexHull(ST_Collect(g)))>1 ORDER BY grp;

-- mixed_guarded_or
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp,COUNT(*) AS n FROM src GROUP BY grp HAVING COUNT(*)<3 OR ST_Area(ST_ConvexHull(ST_Collect(g)))>1 ORDER BY grp;

-- mixed_guarded_case
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp,CASE WHEN COUNT(*)>2 THEN ST_Area(ST_ConvexHull(ST_Collect(g))) ELSE NULL END AS area FROM src GROUP BY grp ORDER BY grp;

-- mixed_demanded
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp,ST_Area(ST_ConvexHull(ST_Collect(g))) AS area FROM src GROUP BY grp ORDER BY grp;

-- exact_inputs
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) SELECT grp,encode(ST_AsEWKB(g, 'NDR'),'hex') AS geometry FROM src;

