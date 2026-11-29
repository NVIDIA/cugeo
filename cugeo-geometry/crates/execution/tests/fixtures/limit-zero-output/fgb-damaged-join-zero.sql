SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p JOIN damaged_fgb d ON ST_Within(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry)) LIMIT 0
) s
