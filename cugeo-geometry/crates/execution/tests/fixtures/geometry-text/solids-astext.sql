SELECT s.id, ST_AsText(ST_GeomFromWKB(s.geom)) FROM solids s
