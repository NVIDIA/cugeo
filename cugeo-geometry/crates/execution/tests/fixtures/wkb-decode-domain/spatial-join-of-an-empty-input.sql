SELECT count(*) FROM regions r JOIN bad b ON ST_Intersects(ST_GeomFromWKB(r.geom), ST_GeomFromWKB(b.geom)) WHERE r.rid > 100
