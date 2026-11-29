SELECT id, ST_Area(ST_GeomFromWKB(geom)) AS a FROM collections
