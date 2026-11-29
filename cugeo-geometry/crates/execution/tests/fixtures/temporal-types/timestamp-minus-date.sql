SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE ts - dt > INTERVAL '12 hours' OR dt - tsm < INTERVAL '-1 day'
