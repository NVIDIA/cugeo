SELECT id, ST_SRID(ST_GeomFromWKB(geom)) AS s FROM points WHERE id % 3 <> 0
