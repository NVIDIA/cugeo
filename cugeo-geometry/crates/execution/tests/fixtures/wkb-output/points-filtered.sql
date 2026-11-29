SELECT id, ST_AsEWKB(ST_GeomFromWKB(geom), 'xdr') AS e FROM points WHERE ST_AsBinary(ST_GeomFromWKB(geom)) IS NOT NULL AND id % 3 <> 0
