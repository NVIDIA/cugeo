SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged d WHERE ST_DWithin(ST_GeomFromWKB(d.d_geom), ST_MakePoint(0, 0), 1.0) LIMIT 0
) s
