SELECT l.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l WHERE EXISTS (SELECT 1 FROM rk r WHERE r.i4 > l.i4)
