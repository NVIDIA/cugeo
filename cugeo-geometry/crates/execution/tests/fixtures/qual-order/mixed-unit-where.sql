SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) AS e FROM qa WHERE tsm > tsu OR tsm IS NULL
