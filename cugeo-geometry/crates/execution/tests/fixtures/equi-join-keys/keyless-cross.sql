SELECT l.id, r.id, l.i4, r.i4, l.t, r.t, l.bin, r.bin, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l CROSS JOIN rk r
