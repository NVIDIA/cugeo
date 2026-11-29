SELECT id FROM collections WHERE id NOT IN (2, 5, 6) AND ST_Area(ST_GeomFromWKB(geom)) > 0.5 ORDER BY id
