SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p JOIN damaged_fgb d ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry), 1.0) WHERE p.p_id < 0 LIMIT 3
) s
