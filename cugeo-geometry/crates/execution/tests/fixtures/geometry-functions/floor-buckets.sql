SELECT FLOOR(w / 0.25) AS b, count(*) AS c, min(id) AS lo FROM shapes GROUP BY 1
