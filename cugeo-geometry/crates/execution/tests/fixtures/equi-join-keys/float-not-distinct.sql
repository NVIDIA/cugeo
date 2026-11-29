SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l JOIN rk r ON l.f IS NOT DISTINCT FROM r.f
