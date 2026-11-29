SELECT p.id, r.id, p.k, r.k FROM join_points p JOIN (SELECT id, k, ST_Buffer(ST_GeomFromWKB(g), 0.5) AS buffered FROM centers) r ON p.id = r.id AND ST_Intersects(ST_GeomFromWKB(p.g), r.buffered)
