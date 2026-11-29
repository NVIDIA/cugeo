SELECT id, ST_X(ST_GeomFromWKB(geom)) FROM nonnullable WHERE NULL::boolean AND ST_X(ST_GeomFromWKB(geom)) > 0
