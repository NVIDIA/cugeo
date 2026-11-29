SELECT p.id, p.k, ST_Within(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(p.g), 1)) AS inside FROM join_points p
