SELECT id, ST_NPoints(ST_Buffer(ST_GeomFromWKB(geom), 'NaN'::float8)) AS n FROM flat WHERE id = 1
