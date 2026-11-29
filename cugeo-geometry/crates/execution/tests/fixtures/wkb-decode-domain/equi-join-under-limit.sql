SELECT k, ST_Y(ST_GeomFromWKB(geom)) FROM keys JOIN bad ON k = id LIMIT 2
