SELECT p.p_id FROM parcels p WHERE NOT ST_Touches(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom))
