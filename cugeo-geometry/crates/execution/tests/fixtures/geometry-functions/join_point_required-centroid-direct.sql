SELECT id AS key, payload, ST_Centroid(ST_GeomFromWKB(geom)) AS geom FROM join_point_required WHERE id <= 3
