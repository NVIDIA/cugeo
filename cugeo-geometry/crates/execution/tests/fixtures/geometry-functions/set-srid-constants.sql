SELECT id, ST_SetSRID(ST_GeomFromText('POINT(1 2)'), 4326) AS p, ST_SetSRID(ST_GeomFromText('POLYGON((0 0, 5 0, 5 5, 0 5, 0 0))'), 1000000) AS q FROM flat ORDER BY id
