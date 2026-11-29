SELECT d.d_id, k.k_id FROM damaged_csv d JOIN keys k ON d.d_id = k.k_id AND ST_X(ST_GeomFromWKB(d.geometry)) < k.k_id AND (d.d_id = k.k_key OR d.d_id > 1) LIMIT 100
