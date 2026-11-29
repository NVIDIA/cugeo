SELECT id, ST_SetSRID(ST_GeomFromWKB(geometry), 3857) AS g FROM collections
