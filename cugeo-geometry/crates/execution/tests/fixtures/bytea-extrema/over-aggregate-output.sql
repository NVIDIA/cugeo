SELECT min(lo) AS a, max(lo) AS b, min(hi) AS c, max(hi) AS d FROM (SELECT g, min(b) AS lo, max(b) AS hi FROM blobs GROUP BY g) s
