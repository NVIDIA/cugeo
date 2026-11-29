SELECT key, ST_IsEmpty(ST_GeomFromWKB(geom)) AS e, ST_IsEmpty(ST_GeomFromWKB(geom)) IS NULL AS n FROM zns
