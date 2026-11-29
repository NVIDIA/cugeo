SELECT r.id, p.id AS probe, ST_GeomFromWKB(r.geometry) AS g FROM regions r JOIN probes p ON ST_Intersects(ST_GeomFromWKB(r.geometry), ST_GeomFromWKB(p.geometry))
