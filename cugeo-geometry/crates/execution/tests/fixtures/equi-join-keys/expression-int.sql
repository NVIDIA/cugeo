SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l JOIN rk r ON l.i8 + 1 = r.i8
