SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l CROSS JOIN rk r WHERE l.i8 + r.i8 > 3
