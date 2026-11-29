SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p WHERE NOT ST_IsEmpty(ST_GeomFromWKB(p.p_geom)) LIMIT 104
) s
