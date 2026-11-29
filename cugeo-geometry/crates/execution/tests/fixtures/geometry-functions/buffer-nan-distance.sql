SELECT id, ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 'NaN'::float8)) AS a FROM flat
