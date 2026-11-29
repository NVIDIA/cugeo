SELECT l.d2, count(r.id) AS n, bool_or(ST_IsEmpty(ST_GeomFromWKB(l.geom))) AS e FROM lk l LEFT JOIN rk r ON l.d2 = r.d3 GROUP BY l.d2
