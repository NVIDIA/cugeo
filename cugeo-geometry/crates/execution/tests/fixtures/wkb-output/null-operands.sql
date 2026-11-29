SELECT id, ST_AsBinary(ST_GeomFromWKB(geom), NULL) AS b, ST_AsEWKB(NULL::geometry) AS e, ST_SRID(NULL::geometry) AS s FROM shapes
