SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE tsm >= dt AND ts < dt + 1
