SELECT id, ST_SRID(g) AS s, ST_AsEWKB(g) AS e FROM registered WHERE id % 2 = 0
