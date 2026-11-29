-- demand_first_and
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) , counts AS MATERIALIZED (
    SELECT grp,COUNT(*) AS n FROM src GROUP BY grp
), demanded AS MATERIALIZED (
    SELECT grp,ST_Area(ST_ConvexHull(ST_Collect(g))) AS area
    FROM src WHERE grp IN (SELECT grp FROM counts WHERE n>2) GROUP BY grp
)
SELECT grp,area FROM demanded WHERE area>1 ORDER BY grp;

-- demand_first_or
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) , counts AS MATERIALIZED (
    SELECT grp,COUNT(*) AS n FROM src GROUP BY grp
), demanded AS MATERIALIZED (
    SELECT grp,ST_Area(ST_ConvexHull(ST_Collect(g))) AS area
    FROM src WHERE grp IN (SELECT grp FROM counts WHERE n>2) GROUP BY grp
)
SELECT counts.grp,n FROM counts LEFT JOIN demanded USING(grp) WHERE n<3 OR area>1 ORDER BY counts.grp;

-- demand_first_case
WITH src(grp,g) AS (
 VALUES ('good',ST_GeomFromText('POINT(0 0)')),
        ('good',ST_GeomFromText('POINT(4 0)')),
        ('good',ST_GeomFromText('POINT(0 3)')),
        ('bad',ST_GeomFromText('POINT(0 0)')),
        ('bad',ST_GeomFromText('POINT Z (1 1 2)'))
) , counts AS MATERIALIZED (
    SELECT grp,COUNT(*) AS n FROM src GROUP BY grp
), demanded AS MATERIALIZED (
    SELECT grp,ST_Area(ST_ConvexHull(ST_Collect(g))) AS area
    FROM src WHERE grp IN (SELECT grp FROM counts WHERE n>2) GROUP BY grp
)
SELECT counts.grp,area FROM counts LEFT JOIN demanded USING(grp) ORDER BY counts.grp;

