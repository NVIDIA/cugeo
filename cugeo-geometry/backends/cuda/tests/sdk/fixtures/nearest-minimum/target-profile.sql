WITH cases(id, query_wkt, target_wkts) AS (VALUES
  ('target_profile_line', 'POINT(0 0)', ARRAY[
    'POLYGON((1 -1,2 -1,2 1,1 1,1 -1))', 'LINESTRING(-1 0.5,1 0.5)']),
  ('target_profile_xyz', 'POINT(0 0)', ARRAY[
    'POLYGON((1 -1,2 -1,2 1,1 1,1 -1))', 'POINT Z(0 0.5 7)'])
), pairs AS (
 SELECT id, query_wkt, target_wkt, ordinal - 1 AS target,
        ST_GeomFromText(query_wkt,3857) AS q, ST_GeomFromText(target_wkt,3857) AS t
 FROM cases CROSS JOIN LATERAL unnest(target_wkts) WITH ORDINALITY AS a(target_wkt,ordinal)
), measured AS (
 SELECT *, ST_Distance(q,t) AS distance FROM pairs
), ranked AS (
 SELECT *, min(distance) OVER (PARTITION BY id) AS minimum FROM measured
)
SELECT json_build_object(
 'id',id,'target',target,'query_wkt',query_wkt,'target_wkt',target_wkt,
 'query_ewkb',encode(ST_AsEWKB(q),'hex'),'target_ewkb',encode(ST_AsEWKB(t),'hex'),
 'target_type',ST_GeometryType(t),'target_ndims',ST_NDims(t),'target_zmflag',ST_Zmflag(t),
 'cutoff',cutoff,'distance',distance,'distance_binary64',encode(float8send(distance),'hex'),
 'minimum',minimum,'is_minimum',distance=minimum,
 'dwithin',CASE WHEN cutoff IS NULL THEN NULL ELSE ST_DWithin(q,t,cutoff) END,
 'within_cutoff',cutoff IS NULL OR distance<=cutoff)
FROM ranked CROSS JOIN (VALUES (NULL::float8),(0.75::float8)) AS profiles(cutoff)
ORDER BY id,cutoff NULLS FIRST,target;
