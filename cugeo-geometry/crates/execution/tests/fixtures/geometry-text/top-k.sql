SELECT s.id, ST_AsText(ST_GeomFromWKB(s.geom), 2) FROM shapes s ORDER BY s.id DESC LIMIT 7
