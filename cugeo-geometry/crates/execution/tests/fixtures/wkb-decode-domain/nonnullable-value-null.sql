SELECT id, NULL::boolean AND ST_X(ST_GeomFromWKB(geom)) > 0 FROM nonnullable WHERE id = 2
