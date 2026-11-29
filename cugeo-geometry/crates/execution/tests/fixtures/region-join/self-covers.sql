SELECT p.p_id, q.p_id FROM parcels p JOIN parcels q
  ON ST_Covers(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(q.p_geom))
