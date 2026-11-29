SELECT id AS key, payload, ST_Centroid(ST_GeomFromWKB(geom)) AS geom FROM join_point_nullable WHERE id <= 3
