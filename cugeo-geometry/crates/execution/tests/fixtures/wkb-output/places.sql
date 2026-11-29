SELECT id, ST_SRID(ST_GeomFromWKB(geometry)) AS s, ST_AsBinary(ST_GeomFromWKB(geometry)) AS b, ST_AsEWKB(ST_GeomFromWKB(geometry)) AS e, ST_AsEWKB(ST_GeomFromWKB(geometry), 'XDR') AS x FROM places
