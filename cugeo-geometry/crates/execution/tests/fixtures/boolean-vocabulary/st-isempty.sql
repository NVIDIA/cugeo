SELECT id, ST_IsEmpty(ST_GeomFromWKB(geom)) AS e, NOT ST_IsEmpty(ST_GeomFromWKB(geom)) AS ne FROM vals
