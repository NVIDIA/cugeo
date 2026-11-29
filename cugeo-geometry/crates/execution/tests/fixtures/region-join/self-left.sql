SELECT p.p_id, COUNT(q.p_id) AS n
FROM parcels p LEFT JOIN parcels q
  ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(q.p_geom)) AND p.p_id < q.p_id
GROUP BY p.p_id
