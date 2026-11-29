WITH picked AS (
SELECT z.z_district AS district, MAX(t.t_tripkey) AS n
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_district
), dropped AS (
SELECT z.z_district AS district, MAX(t.t_tripkey) AS n
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_district
)
SELECT p.district, p.n AS picked, d.n AS dropped
FROM picked p JOIN dropped d ON p.district = d.district
ORDER BY p.district
