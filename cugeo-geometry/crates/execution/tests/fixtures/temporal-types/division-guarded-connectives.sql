SELECT id, i4 <> 0 AND ST_X(ST_GeomFromWKB(geom)) / i4 > 1, i4 = 0 OR ST_X(ST_GeomFromWKB(geom)) / i4 < 1, i4 IS NULL OR i4 = 0 OR -9 / i4 > 0, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
