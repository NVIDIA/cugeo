SELECT o.id, EXISTS (SELECT 1 FROM sr r WHERE r.k = 3) AS a, EXISTS (SELECT 1 FROM sr r WHERE r.k = 4) AS b FROM so o WHERE o.v > 5
