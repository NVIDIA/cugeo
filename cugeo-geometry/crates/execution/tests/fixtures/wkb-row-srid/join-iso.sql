SELECT p.id, r.id AS region FROM iso p JOIN regions0 r ON ST_Intersects(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(r.geometry))
