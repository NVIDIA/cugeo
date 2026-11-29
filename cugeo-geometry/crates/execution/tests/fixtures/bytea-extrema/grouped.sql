SELECT g, min(b) AS lo, max(b) AS hi, count(*) AS n FROM blobs GROUP BY g
