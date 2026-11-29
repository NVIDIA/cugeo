SELECT d.d_id FROM damaged_shp d WHERE d.geometry IS NOT NULL AND ST_X(ST_GeomFromWKB(d.geometry)) > 0 LIMIT 2
