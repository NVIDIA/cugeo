SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l LEFT JOIN rk r ON l.i4 = r.i8 AND l.f < r.f
