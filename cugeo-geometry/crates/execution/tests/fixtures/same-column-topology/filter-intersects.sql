SELECT p.p_id FROM parcels p WHERE ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom))
