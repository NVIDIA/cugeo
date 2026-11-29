SELECT ST_Envelope(ST_Collect(ST_SetSRID(ST_GeomFromWKB(geom), 4326))) AS g FROM flat
