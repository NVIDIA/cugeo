SELECT a.id, b.id FROM bad a JOIN bad b ON a.id = b.id AND ST_X(ST_GeomFromWKB(b.geom)) >= a.id AND (a.id <> 2 OR b.id <> 2)
