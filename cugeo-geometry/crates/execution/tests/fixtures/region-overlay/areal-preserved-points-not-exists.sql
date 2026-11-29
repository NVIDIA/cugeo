SELECT r.id, r.k FROM centers r WHERE NOT EXISTS (SELECT 1 FROM parcels p WHERE ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 0.5)))
