SELECT l.id, r.id, s.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l CROSS JOIN rk r CROSS JOIN rk s WHERE s.id < 103
