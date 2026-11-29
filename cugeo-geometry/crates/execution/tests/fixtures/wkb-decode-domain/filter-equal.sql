SELECT id, ST_GeometryType(ST_GeomFromWKB(geom)) FROM bad WHERE id = 1
