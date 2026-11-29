SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_csv d LEFT JOIN points p ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry), 1.0) AND (d.d_id <> 2 OR p.p_id < 0) LIMIT 6
) s
