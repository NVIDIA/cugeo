SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l LEFT JOIN rk r ON l.b IS NOT DISTINCT FROM r.b AND l.f = r.f
