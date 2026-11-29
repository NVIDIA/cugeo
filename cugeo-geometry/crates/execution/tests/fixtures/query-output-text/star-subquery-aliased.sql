SELECT * FROM (SELECT a AS x, b AS y FROM t) q JOIN v ON q.x = v.x ORDER BY q.x
