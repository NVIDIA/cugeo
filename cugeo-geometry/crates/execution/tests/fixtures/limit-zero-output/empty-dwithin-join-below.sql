SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p JOIN anchors a ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(a.a_geom), 1.0) WHERE p.p_id < 0 LIMIT 3
) s
