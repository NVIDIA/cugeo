SELECT a.id AS a, b.id AS b FROM join_point_required a JOIN join_polygon_required b ON ST_DWithin(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326), ST_SetSRID(ST_GeomFromWKB(b.geom), 4326), 2.5)
