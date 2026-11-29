SELECT COUNT(*) AS n
FROM (
  SELECT d.d_id FROM damaged d WHERE d.d_geom IS NULL OR ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) LIMIT 3
) s
