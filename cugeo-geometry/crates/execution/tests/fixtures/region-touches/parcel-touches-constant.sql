SELECT p.p_id FROM parcels p WHERE ST_Touches(ST_GeomFromText('POLYGON((10 0, 20 0, 20 10, 10 10, 10 0))'), ST_GeomFromWKB(p.p_geom))
