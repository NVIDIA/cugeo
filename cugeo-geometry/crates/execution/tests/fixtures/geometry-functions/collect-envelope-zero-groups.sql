SELECT id, ST_Envelope(ST_Collect(ST_GeomFromWKB(geom))) AS g FROM flat WHERE id > 100 GROUP BY id
