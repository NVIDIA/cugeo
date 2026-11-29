SELECT id, ST_DWithin(ST_GeomFromWKB(geom), ST_GeomFromText('POINT (2 1)'), '-0'::float8) AS w FROM plain ORDER BY id
