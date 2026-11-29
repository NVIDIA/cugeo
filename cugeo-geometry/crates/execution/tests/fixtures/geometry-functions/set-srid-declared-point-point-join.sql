SELECT a.id AS a, b.id AS b FROM join_point_nullable a JOIN join_point_nullable b ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(a.geom), 4326), ST_SetSRID(ST_GeomFromWKB(b.geom), 4326))
