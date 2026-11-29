SELECT id, ST_Area(ST_GeomFromWKB(geom)) FROM rejects WHERE id = 3
