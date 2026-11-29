SELECT p.id, p.k FROM join_points p WHERE NOT EXISTS (SELECT 1 FROM centers r WHERE ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 0.5)))
