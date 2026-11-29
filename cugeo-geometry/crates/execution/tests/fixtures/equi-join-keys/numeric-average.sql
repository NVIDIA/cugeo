SELECT x.id, r.id FROM (SELECT id, avg(d2) AS a FROM lk GROUP BY id) x JOIN rk r ON x.a = r.d3
