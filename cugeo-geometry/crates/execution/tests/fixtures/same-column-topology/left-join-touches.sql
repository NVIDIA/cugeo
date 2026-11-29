SELECT p.p_id, q.p_id FROM parcels p LEFT JOIN parcels q
  ON p.p_id = q.p_id AND ST_Touches(ST_GeomFromWKB(q.p_geom), ST_GeomFromWKB(q.p_geom))
