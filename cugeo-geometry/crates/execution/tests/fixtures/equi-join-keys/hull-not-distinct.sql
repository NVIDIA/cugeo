SELECT r.id, count(*) AS n, ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(l.geom)))) AS a FROM lk l JOIN rk r ON l.i8 IS NOT DISTINCT FROM r.i8 GROUP BY r.id ORDER BY n, r.id LIMIT 6
