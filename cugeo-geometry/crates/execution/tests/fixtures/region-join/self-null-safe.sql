SELECT p.p_id, q.p_id FROM parcels p JOIN parcels q
  ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(q.p_geom)) AND p.p_id IS NOT DISTINCT FROM q.p_id
