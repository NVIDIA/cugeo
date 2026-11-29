SELECT r.t, count(*) AS n, sum(l.i4) AS s, bool_or(ST_IsEmpty(ST_GeomFromWKB(l.geom))) AS e FROM lk l CROSS JOIN rk r GROUP BY r.t
