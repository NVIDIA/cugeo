SELECT ST_NPoints(ST_Buffer(ST_GeomFromWKB(geom), 'Infinity'::float8)) AS n FROM flat WHERE id >= 4 LIMIT 1
