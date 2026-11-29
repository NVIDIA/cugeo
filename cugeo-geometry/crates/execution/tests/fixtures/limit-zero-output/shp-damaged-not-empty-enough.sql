SELECT d.d_id FROM damaged_shp d WHERE NOT ST_IsEmpty(ST_GeomFromWKB(d.geometry)) LIMIT 1
