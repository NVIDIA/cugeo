SELECT ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(b)) AS e, count(*) AS n FROM pairs GROUP BY 1
