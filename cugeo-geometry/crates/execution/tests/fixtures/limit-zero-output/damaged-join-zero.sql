SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p JOIN damaged d ON ST_Within(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.d_geom)) LIMIT 0
) s
