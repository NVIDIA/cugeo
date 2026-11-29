SELECT id, CASE WHEN ST_IsEmpty(ST_GeomFromWKB(geom)) THEN ST_NPoints(ST_Buffer(ST_GeomFromWKB(geom), 'NaN'::float8)) END AS n FROM flat ORDER BY id
