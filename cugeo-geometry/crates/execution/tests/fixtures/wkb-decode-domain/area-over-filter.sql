SELECT rid, ST_Area(ST_GeomFromWKB(geom)) FROM regions WHERE rid <> 11
