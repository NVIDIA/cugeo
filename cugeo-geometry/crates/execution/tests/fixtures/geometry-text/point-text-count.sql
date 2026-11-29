SELECT count(*) AS n, sum(p.id) AS ids FROM points p WHERE ST_AsText(ST_GeomFromWKB(p.geom), 0) <> 'POINT EMPTY'
