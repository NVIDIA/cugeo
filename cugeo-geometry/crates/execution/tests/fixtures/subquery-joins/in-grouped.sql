SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE o.k IN (SELECT i.k FROM si i GROUP BY i.k HAVING count(*) > 1)
