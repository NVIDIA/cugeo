SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(geom))) AS g FROM flat WHERE id IN (4, 13)
