SELECT id, ST_Equals(ST_SetSRID(ST_GeomFromWKB(a), 4326), ST_GeomFromWKB(b)) AS e FROM pairs WHERE id IN (22, 23, 31)
