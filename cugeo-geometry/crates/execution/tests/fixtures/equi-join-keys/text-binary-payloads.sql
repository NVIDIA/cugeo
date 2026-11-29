SELECT l.id, r.id, l.t, r.t, l.bin, r.bin, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l JOIN rk r ON l.t = r.t
