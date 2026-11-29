SELECT s.id, ST_MakeValid(s.id, 'method=linework') FROM shapes s
