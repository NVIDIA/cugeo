SELECT count(*) FROM regions r JOIN mixed_pct m ON ST_Intersects(ST_GeomFromWKB(r.geom), ST_GeomFromWKB(m.geom)) WHERE m.id > 100
