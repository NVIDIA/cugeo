SELECT s.p_id, COALESCE(ST_X(ST_GeomFromWKB(s.g)), -1) AS x FROM (
  SELECT p.p_id, r.g FROM points p LEFT JOIN (SELECT q.p_id AS k, d.geometry AS g FROM points q CROSS JOIN (SELECT m.geometry FROM damaged_fgb m WHERE m.d_id = 2 LIMIT 1) d) r ON r.k = p.p_id AND r.k = 1 ORDER BY p.p_id DESC LIMIT 5
) s
