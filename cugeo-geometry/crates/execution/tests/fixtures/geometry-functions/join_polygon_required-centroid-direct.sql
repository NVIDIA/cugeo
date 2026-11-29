SELECT id AS key, payload, ST_Centroid(ST_GeomFromWKB(geom)) AS geom FROM join_polygon_required WHERE id <= 3
