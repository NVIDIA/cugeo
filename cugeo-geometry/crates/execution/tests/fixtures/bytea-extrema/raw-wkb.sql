SELECT g, min(geom) AS lo, max(geom) AS hi FROM blobs GROUP BY g
