SELECT a.id, RANK() OVER (ORDER BY ST_GeomFromWKB(a.geometry)) AS r, DENSE_RANK() OVER (ORDER BY ST_GeomFromWKB(a.geometry)) AS d FROM mpoint a
