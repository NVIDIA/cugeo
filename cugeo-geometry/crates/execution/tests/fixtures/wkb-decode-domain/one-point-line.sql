SELECT id, ST_GeometryType(ST_GeomFromWKB(geom)) FROM rejects WHERE id = 4
