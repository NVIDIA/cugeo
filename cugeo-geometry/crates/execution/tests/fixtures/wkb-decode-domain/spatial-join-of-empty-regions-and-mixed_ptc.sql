SELECT count(*) FROM regions r JOIN mixed_ptc m ON ST_Intersects(ST_GeomFromWKB(r.geom), ST_GeomFromWKB(m.geom)) WHERE r.rid > 100
