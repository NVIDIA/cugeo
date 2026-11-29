SELECT p.id, r.id, p.k, r.k FROM join_points p JOIN centers r ON p.k = r.k * 10 AND ST_CoveredBy(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 0.5))
