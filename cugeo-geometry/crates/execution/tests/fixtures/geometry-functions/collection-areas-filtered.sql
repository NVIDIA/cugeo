SELECT id, ST_Area(ST_GeomFromWKB(geom)) AS a FROM collections WHERE id NOT IN (2, 5, 6) ORDER BY id
