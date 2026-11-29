-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
SELECT jsonb_build_object('id',id,'left_ewkb',encode(a::bytea,'hex'),
                   'right_ewkb',encode(b::bytea,'hex'),
                   'sphere_m',ST_Distance(a,b,false),'spheroid_m',ST_Distance(a,b,true),
                   'forward',ST_DWithin(a,b,15950,true),'reverse',ST_DWithin(b,a,15950,true))
FROM (VALUES ('literal',ST_GeogFromWKB(decode('0101000020e61000004a0c022b87f65140022b8716d90e2540','hex')),ST_GeogFromWKB(decode('0105000020e6100000020000000102000000020000004a0c022b87f651407f6abc749358254077be9f1a2fed51407f6abc74935825400102000000020000001d5a643bdfff51406abc749318c424401d5a643bdfff5140022b8716d90e2540','hex')))) AS v(id,a,b);

CREATE TEMP TABLE authored_witnesses(id text, a geography, b geography);
INSERT INTO authored_witnesses VALUES
('line',ST_GeogFromWKB(decode('0101000020e61000004a0c022b87f65140022b8716d90e2540','hex')),ST_GeogFromWKB(decode('0102000020e6100000070000004a0c022b87f651407f6abc749358254077be9f1a2fed51407f6abc749358254077be9f1a2fed51403bdf4f8d97ee2540d122dbf97e1252403bdf4f8d97ee2540d122dbf97e1252406abc749318c424401d5a643bdfff51406abc749318c424401d5a643bdfff5140022b8716d90e2540','hex'))),
('multi',ST_GeogFromWKB(decode('0101000020e61000004a0c022b87f65140022b8716d90e2540','hex')),ST_GeogFromWKB(decode('0105000020e6100000020000000102000000020000004a0c022b87f651407f6abc749358254077be9f1a2fed51407f6abc74935825400102000000020000001d5a643bdfff51406abc749318c424401d5a643bdfff5140022b8716d90e2540','hex'))),
('north',ST_GeogFromWKB(decode('0101000020e61000004a0c022b87f65140022b8716d90e2540','hex')),ST_GeogFromWKB(decode('0102000020e6100000020000004a0c022b87f651407f6abc749358254077be9f1a2fed51407f6abc7493582540','hex'))),
('east',ST_GeogFromWKB(decode('0101000020e61000004a0c022b87f65140022b8716d90e2540','hex')),ST_GeogFromWKB(decode('0102000020e6100000020000001d5a643bdfff51406abc749318c424401d5a643bdfff5140022b8716d90e2540','hex')));

SELECT jsonb_build_object('id',id,'left_ewkb',encode(a::bytea,'hex'),
                   'right_ewkb',encode(b::bytea,'hex'),
                   'sphere_m',ST_Distance(a,b,false),'spheroid_m',ST_Distance(a,b,true),
                   'forward',ST_DWithin(a,b,15950,true),'reverse',ST_DWithin(b,a,15950,true))
FROM authored_witnesses ORDER BY id COLLATE "C";

SELECT jsonb_build_object('id',id,'left_ewkb',encode(a::bytea,'hex'),
                   'right_ewkb',encode(b::bytea,'hex'),
                   'sphere_m',ST_Distance(a,b,false),'spheroid_m',ST_Distance(a,b,true),
                   'forward',ST_DWithin(a,b,15950,true),'reverse',ST_DWithin(b,a,15950,true))
FROM (SELECT 'single-row' AS id,a,b FROM authored_witnesses WHERE id='multi') AS v;
