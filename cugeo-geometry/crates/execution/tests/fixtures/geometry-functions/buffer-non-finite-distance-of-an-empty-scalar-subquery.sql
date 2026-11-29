SELECT id, ST_NPoints(ST_Buffer((SELECT ST_GeomFromWKB(geom) FROM flat WHERE id = 4), 'NaN'::float8)) AS n FROM knots ORDER BY id
