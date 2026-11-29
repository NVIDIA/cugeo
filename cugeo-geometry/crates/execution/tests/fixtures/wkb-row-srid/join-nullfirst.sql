SELECT p.id, r.id AS region FROM nullfirst p JOIN regions r ON ST_Intersects(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(r.geometry))
