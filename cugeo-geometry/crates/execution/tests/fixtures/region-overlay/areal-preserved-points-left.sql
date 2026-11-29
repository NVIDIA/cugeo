SELECT r.id, p.id, r.k, p.k FROM centers r LEFT JOIN parcels p ON ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 0.5))
