SELECT id, ST_NPoints(ST_Buffer(ST_GeomFromText('POINT (1 2)'), 'NaN'::float8)) AS n FROM knots
