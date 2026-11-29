SELECT z.z_district AS district, COUNT(*) AS n
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_district
ORDER BY district
