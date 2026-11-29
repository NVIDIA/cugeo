SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged d WHERE d.d_geom IS NULL OR ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) LIMIT 0
) s
