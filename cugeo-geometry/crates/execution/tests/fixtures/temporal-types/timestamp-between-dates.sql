SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE ts BETWEEN dt AND tsm
