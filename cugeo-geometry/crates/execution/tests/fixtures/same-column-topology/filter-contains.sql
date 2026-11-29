SELECT p.p_id FROM parcels p WHERE ST_Contains(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom))
