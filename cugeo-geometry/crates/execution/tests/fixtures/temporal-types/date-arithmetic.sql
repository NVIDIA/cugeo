SELECT id, dt + 3, 2 + dt, dt - 1, i4 + dt, dt - i4, dt - DATE '2024-01-01', DATE '2024-03-01' - 1, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
