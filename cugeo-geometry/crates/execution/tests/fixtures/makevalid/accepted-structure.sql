SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'method=structure keepcollapsed=false') FROM shapes s
