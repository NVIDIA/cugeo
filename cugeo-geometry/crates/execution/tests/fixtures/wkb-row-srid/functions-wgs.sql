SELECT id, ST_GeometryType(ST_GeomFromWKB(geometry)) AS t, ST_IsEmpty(ST_GeomFromWKB(geometry)) AS e, ST_XMin(ST_GeomFromWKB(geometry)) AS x0 FROM wgs
