SELECT p.p_id, q.p_id FROM parcels p JOIN parcels q
  ON p.p_id = q.p_id AND ST_Intersects(ST_GeomFromWKB(q.p_geom), ST_GeomFromWKB(q.p_geom))
