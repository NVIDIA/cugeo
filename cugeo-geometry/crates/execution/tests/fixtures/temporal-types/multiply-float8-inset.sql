SELECT id, ST_X(ST_GeomFromWKB(geom)) + (ST_X(ST_GeomFromWKB(geom)) - 10::float8) * 0.125, ST_X(ST_GeomFromWKB(geom)) * i4, ST_X(ST_GeomFromWKB(geom)) * ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
