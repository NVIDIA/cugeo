SELECT p.id, r.id, p.k, r.k FROM join_points p JOIN centers r ON p.id = r.id AND ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), '-Infinity'::float8))
