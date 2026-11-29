SELECT id, ST_Area(ST_Buffer(ST_GeomFromWKB(geom), '-Infinity'::float8)) AS a FROM flat
