SELECT c.id, ST_AsText(ST_GeomFromWKB(c.geom)), ST_AsEWKT(ST_GeomFromWKB(c.geom), 2) FROM collections c ORDER BY c.id
