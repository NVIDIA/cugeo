SELECT p.id, r.id, p.k, r.k FROM join_points p LEFT JOIN centers r ON ST_Contains(ST_Buffer(ST_GeomFromWKB(r.g), 0.5), ST_GeomFromWKB(p.g))
