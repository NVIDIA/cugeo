SELECT p.id, a.id, p.k, a.k FROM join_points p JOIN ra a ON ST_Intersects(ST_GeomFromWKB(p.g), ST_Envelope(ST_Centroid(ST_GeomFromWKB(a.g))))
