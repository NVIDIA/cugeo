SELECT COUNT(*) AS n
FROM (
  SELECT p.p_id FROM points p CROSS JOIN (SELECT m.geometry FROM damaged_csv m WHERE m.d_id = 2 LIMIT 1) d WHERE p.p_id <> 6 OR ST_GeomFromWKB(d.geometry) IS NOT NULL LIMIT 5
) s
