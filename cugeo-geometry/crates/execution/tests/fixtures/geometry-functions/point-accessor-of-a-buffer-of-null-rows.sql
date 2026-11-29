SELECT id, ST_X(ST_Buffer(ST_GeomFromWKB(geom), 1.0)) AS x FROM plain WHERE id = 15
