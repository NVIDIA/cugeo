SELECT id FROM labeled WHERE ST_DWithin(ST_SetSRID(g, 3857), ST_SetSRID(g, 3857), 1)
