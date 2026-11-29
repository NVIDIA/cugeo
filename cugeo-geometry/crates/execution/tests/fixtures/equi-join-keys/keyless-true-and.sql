SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l JOIN rk r ON TRUE AND l.i4 < r.i4
