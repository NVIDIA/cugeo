SELECT p.id, r.id FROM join_points p JOIN centers r ON ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), -0.5))
