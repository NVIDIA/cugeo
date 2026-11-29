SELECT r.id, p.id, r.k, p.k FROM centers r LEFT JOIN join_points p ON ST_Within(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 0.5))
