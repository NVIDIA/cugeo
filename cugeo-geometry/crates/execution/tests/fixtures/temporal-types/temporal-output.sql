SELECT id, dt, ts, tsm, dt::timestamp, CAST(dt AS timestamp), ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
