SELECT id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt WHERE dt = '2024-01-01'::date OR dt IN (DATE '2023-12-30', '2024-01-02') OR dt < DATE '0044-03-15 BC'
