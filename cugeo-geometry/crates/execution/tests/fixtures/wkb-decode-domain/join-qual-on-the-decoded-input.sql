SELECT k FROM keys JOIN bad ON k = id AND ST_X(ST_GeomFromWKB(geom)) > 0
