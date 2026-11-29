SELECT l.id, r.id, l.t, r.t, l.bin, r.bin, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l LEFT JOIN rk r ON l.i4 = r.i4
