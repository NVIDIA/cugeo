SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE i4 <> 0 AND ST_X(ST_GeomFromWKB(geom)) / i4 > 1 AND 7 / i4 >= 3
