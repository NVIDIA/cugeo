SELECT id, CASE WHEN ST_IsEmpty(ST_GeomFromWKB(geom)) THEN ST_Buffer(ST_GeomFromWKB(geom), 'NaN'::float8) ELSE ST_Centroid(ST_GeomFromWKB(geom)) END AS g FROM flat ORDER BY id
