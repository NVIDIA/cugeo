SELECT id, ST_IsEmpty(ST_GeomFromWKB(geometry)) AS e FROM mixed
