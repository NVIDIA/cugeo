SELECT name, count(*) AS n, count(geom) AS geoms FROM parts GROUP BY name
