SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE ts - tsm > INTERVAL '1 day' OR ts - tsm IN (INTERVAL '-12 hours', INTERVAL '0.5 seconds')
