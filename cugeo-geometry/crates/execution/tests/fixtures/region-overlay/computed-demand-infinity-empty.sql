SELECT p.id, r.id, p.k, r.k FROM join_points p JOIN centers r ON ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 'Infinity'::float8)) WHERE p.id < 0
