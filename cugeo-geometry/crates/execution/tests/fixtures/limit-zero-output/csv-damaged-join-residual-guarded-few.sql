SELECT COUNT(*) AS n
FROM (
  SELECT p.p_id, d.d_id FROM points p JOIN damaged_csv d ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry), 1.0) AND ST_X(ST_GeomFromWKB(d.geometry)) < p.p_id AND (d.d_id <> 1 OR p.p_id < 0) LIMIT 100
) s
