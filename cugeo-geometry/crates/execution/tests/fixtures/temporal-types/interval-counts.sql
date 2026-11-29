SELECT id, ts - tsm, ts - dt, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
