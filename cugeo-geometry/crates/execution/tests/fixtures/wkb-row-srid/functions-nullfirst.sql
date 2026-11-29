SELECT id, ST_X(ST_GeomFromWKB(geometry)) AS x FROM nullfirst
