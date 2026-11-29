SELECT a.id AS a, b.id AS b FROM labeled a JOIN labeled b ON ST_DWithin(ST_SetSRID(a.g, 3857), ST_SetSRID(b.r, 3857), 1)
