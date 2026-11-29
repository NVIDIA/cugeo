SELECT s.p_id, COALESCE(ST_X(ST_GeomFromWKB(s.g)), -1) AS x FROM (
  SELECT p.p_id, r.g FROM points p LEFT JOIN (SELECT a.a_id AS k, a.a_geom AS ag, d.geometry AS g FROM anchors a CROSS JOIN (SELECT m.geometry FROM damaged_csv m WHERE m.d_id = 2 LIMIT 1) d) r ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(r.ag), 1.0) AND r.k = 6 ORDER BY p.p_id ASC LIMIT 6
) s LIMIT 6
