SELECT id, EXTRACT(julian FROM tsm) AS j, date_part('julian', tsm) AS dj, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
