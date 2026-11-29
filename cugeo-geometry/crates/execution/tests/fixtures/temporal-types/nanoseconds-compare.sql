SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE tsn = TIMESTAMP '2024-01-01 00:00:00' OR tsn < ts
