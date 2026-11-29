SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged d WHERE ST_GeomFromWKB(d.d_geom) IS NULL LIMIT 2
) s
