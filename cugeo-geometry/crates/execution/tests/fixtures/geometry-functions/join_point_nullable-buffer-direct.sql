SELECT id AS key, payload, ST_Buffer(ST_GeomFromWKB(geom), 0.001) AS geom FROM join_point_nullable WHERE id <= 3
