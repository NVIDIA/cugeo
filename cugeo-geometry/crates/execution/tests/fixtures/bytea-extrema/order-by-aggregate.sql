SELECT g, min(b) AS lo, count(b) AS n FROM blobs GROUP BY g ORDER BY n DESC, g LIMIT 3
