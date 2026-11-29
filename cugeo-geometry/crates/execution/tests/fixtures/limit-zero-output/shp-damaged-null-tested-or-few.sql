SELECT COUNT(*) AS n
FROM (
  SELECT d.d_id FROM damaged_shp d WHERE d.geometry IS NULL OR ST_IsEmpty(ST_GeomFromWKB(d.geometry)) LIMIT 2
) s
