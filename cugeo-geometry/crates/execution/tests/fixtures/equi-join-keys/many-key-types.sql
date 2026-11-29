SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l JOIN rk r ON l.d2 = r.d3 AND l.b IS NOT DISTINCT FROM r.b AND l.t = r.t
