SELECT r.rid, b.id FROM regions r JOIN bad b ON ST_Intersects(ST_GeomFromWKB(r.geom), ST_GeomFromWKB(b.geom)) AND (r.rid = 0 OR b.id <> 2) WHERE r.rid <> 11
