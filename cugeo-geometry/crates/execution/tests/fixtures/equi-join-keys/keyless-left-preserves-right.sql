SELECT r.id, l.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM rk r LEFT JOIN lk l ON l.f < r.f AND l.i4 > 2
