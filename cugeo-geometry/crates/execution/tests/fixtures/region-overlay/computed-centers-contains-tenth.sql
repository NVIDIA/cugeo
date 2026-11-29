SELECT p.id, r.id, p.k, r.k, ST_IsEmpty(ST_GeomFromWKB(p.g)) AS e FROM join_points p JOIN centers r ON ST_Contains(ST_Buffer(ST_GeomFromWKB(r.g), 0.1), ST_GeomFromWKB(p.g))
