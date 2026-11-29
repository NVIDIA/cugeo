SELECT k, ST_Y(ST_GeomFromWKB(geom)) FROM keys JOIN bad ON k = id ORDER BY k DESC LIMIT 1
