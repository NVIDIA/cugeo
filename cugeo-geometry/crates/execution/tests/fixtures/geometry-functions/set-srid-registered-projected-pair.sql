SELECT id, ST_DWithin(ST_SetSRID(h, 3857), ST_SetSRID(r, 3857), 1) AS w, ST_Distance(ST_SetSRID(h, 0), ST_SetSRID(r, 0)) AS d FROM (SELECT id, g AS h, r FROM labeled) p ORDER BY id
