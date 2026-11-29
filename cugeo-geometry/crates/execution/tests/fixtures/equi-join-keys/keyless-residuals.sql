SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l JOIN rk r ON (l.f > r.f OR l.t IS NULL) AND l.b <> r.b
