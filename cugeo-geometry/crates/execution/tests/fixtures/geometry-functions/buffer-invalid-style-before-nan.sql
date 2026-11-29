SELECT id, ST_Buffer(ST_GeomFromWKB(geom), 'NaN'::float8, 'unknown=8') AS g FROM shapes
