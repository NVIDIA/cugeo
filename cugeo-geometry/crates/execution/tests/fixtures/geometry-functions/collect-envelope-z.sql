SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(geom))) AS g FROM shapes WHERE id = 16
