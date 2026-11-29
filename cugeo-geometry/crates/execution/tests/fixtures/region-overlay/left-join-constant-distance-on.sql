SELECT p.id, o.k FROM ra p LEFT JOIN (SELECT k, CAST(1.0 AS double precision) AS d FROM rb WHERE k IN (1, 3)) o ON p.k = o.k AND ST_Area(ST_Buffer(ST_GeomFromWKB(p.g), o.d)) > 0
