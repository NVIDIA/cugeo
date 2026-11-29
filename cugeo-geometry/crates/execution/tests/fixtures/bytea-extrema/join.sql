SELECT l.g, min(r.b) AS lo, max(r.b) AS hi FROM blobs l JOIN blobs r ON l.id = r.id + 1 GROUP BY l.g
