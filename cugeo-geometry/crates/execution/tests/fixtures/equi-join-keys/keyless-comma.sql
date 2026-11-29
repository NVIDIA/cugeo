SELECT l.id, r.id, l.f, r.d3, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l, rk r
