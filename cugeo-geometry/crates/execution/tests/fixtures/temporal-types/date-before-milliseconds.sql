SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE dt < tsm
