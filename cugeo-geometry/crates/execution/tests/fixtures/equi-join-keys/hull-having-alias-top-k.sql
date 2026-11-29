SELECT r.id, count(*) AS n, ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(l.geom)))) AS a FROM lk l JOIN rk r ON l.d2 = r.d3 GROUP BY r.id HAVING a > 1 ORDER BY a DESC, r.id LIMIT 4
