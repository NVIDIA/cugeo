SELECT l.id, ST_SRID(ST_GeomFromWKB(r.geom)) AS s FROM shapes l JOIN shapes r ON l.id = r.id + 1
