SELECT id, id = 0 OR ST_IsEmpty(ST_Buffer(ST_GeomFromWKB(geom), 0.5, 'unknown=8')) AS e FROM flat WHERE id = 1 OR ST_NPoints(ST_GeomFromWKB(geom)) = 0 OR id = 15 ORDER BY id
