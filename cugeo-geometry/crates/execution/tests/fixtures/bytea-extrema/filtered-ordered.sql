SELECT g, max(b) AS hi FROM blobs WHERE id % 3 <> 0 GROUP BY g ORDER BY g NULLS FIRST
