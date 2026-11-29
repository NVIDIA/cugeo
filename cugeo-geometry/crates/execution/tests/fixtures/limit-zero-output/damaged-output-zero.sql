SELECT COUNT(*) AS n
FROM (
  SELECT d.d_id FROM damaged d WHERE ST_Intersects(ST_GeomFromWKB(d.d_geom), ST_MakeEnvelope(0, 0, 1, 1)) LIMIT 0
) s
