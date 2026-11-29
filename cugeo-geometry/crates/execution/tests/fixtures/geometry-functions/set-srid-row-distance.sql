SELECT id, ST_Distance(ST_SetSRID(ST_GeomFromWKB(a), 4326), ST_SetSRID(ST_GeomFromWKB(b), 4326)) AS d FROM tracks
