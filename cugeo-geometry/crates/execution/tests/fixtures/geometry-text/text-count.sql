SELECT count(*) AS n, sum(s.id) AS ids FROM shapes s WHERE ST_AsText(ST_GeomFromWKB(s.geom), 3) <> 'POINT EMPTY'
