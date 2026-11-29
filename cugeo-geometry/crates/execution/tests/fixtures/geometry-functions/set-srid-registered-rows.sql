SELECT id, ST_GeomFromWKB(g) AS g, ST_SetSRID(ST_GeomFromWKB(g), 3857) AS t FROM labeled ORDER BY id
