SELECT id, CASE WHEN id = 6 THEN ST_Buffer(ST_GeomFromWKB(geom), 'NaN'::float8) ELSE ST_GeomFromWKB(geom) END AS g FROM flat
