SELECT r.rid, b.id FROM regions r JOIN bad b ON ST_Intersects(ST_GeomFromWKB(r.geom), ST_GeomFromWKB(b.geom)) WHERE r.rid <> 11 AND b.id <> 2
