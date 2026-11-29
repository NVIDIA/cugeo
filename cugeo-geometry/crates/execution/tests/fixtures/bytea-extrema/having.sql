SELECT g, min(b) AS lo FROM blobs GROUP BY g HAVING count(b) > 2
