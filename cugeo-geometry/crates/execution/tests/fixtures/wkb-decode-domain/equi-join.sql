SELECT k, ST_X(ST_GeomFromWKB(geom)) FROM keys JOIN bad ON k = id
