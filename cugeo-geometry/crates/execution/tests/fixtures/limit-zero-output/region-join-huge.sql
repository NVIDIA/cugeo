SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p JOIN zones z ON ST_Within(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom)) LIMIT 1000000000000
) s
