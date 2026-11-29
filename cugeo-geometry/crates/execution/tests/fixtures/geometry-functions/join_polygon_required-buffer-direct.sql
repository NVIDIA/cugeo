SELECT id AS key, payload, ST_Buffer(ST_GeomFromWKB(geom), 0.001) AS geom FROM join_polygon_required WHERE id <= 3
