SELECT a.id AS a, b.id AS b FROM join_point_required a JOIN covers b ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326), ST_GeomFromWKB(b.geom))
