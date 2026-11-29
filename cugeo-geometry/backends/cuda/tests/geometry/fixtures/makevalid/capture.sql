CREATE FUNCTION capture(w text, p text) RETURNS jsonb LANGUAGE plpgsql AS $$
        DECLARE a geometry; g geometry; BEGIN
          a := ST_GeomFromText(w,4326);
          g := CASE WHEN p IS NULL THEN ST_MakeValid(a) ELSE ST_MakeValid(a,p) END;
          RETURN jsonb_build_object('sqlstate','00000','input',encode(ST_AsEWKB(a),'hex'),
            'output',encode(ST_AsEWKB(g),'hex'),'ewkt',ST_AsEWKT(g),'empty',ST_IsEmpty(g),
            'valid',ST_IsValid(g),'dump',(SELECT jsonb_agg(jsonb_build_object(
              'path',path,'ewkt',ST_AsEWKT(geom)) ORDER BY path) FROM ST_Dump(g)),
            'controls',(SELECT jsonb_agg(jsonb_build_object('name',name,
              'wkb',encode(ST_AsEWKB(v),'hex'),'topology_equal',ST_Equals(g,v)))
              FROM (VALUES ('reverse',ST_Reverse(g)),('areal',ST_CollectionExtract(g,3)),
                ('xy',ST_Force2D(g)),('collection',ST_ForceCollection(g)),
                ('translated',ST_Translate(g,0.125,0))) AS c(name,v)));
        EXCEPTION WHEN OTHERS THEN RETURN jsonb_build_object(
          'sqlstate',SQLSTATE,'message',SQLERRM); END $$;