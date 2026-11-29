CREATE FUNCTION capture(g geometry) RETURNS jsonb LANGUAGE plpgsql AS $$
        BEGIN
          IF g IS NULL THEN RETURN jsonb_build_object('sqlstate','00000'); END IF;
          RETURN jsonb_build_object('sqlstate','00000','ndr',encode(ST_AsEWKB(g,'NDR'),'hex'),
            'xdr',encode(ST_AsEWKB(g,'XDR'),'hex'),'empty',ST_IsEmpty(g),'family',ST_GeometryType(g),
            'zmflag',ST_Zmflag(g),'srid',ST_SRID(g),
            'point',encode(ST_AsEWKB(ST_CollectionExtract(g,1),'NDR'),'hex'),
            'linestring',encode(ST_AsEWKB(ST_CollectionExtract(g,2),'NDR'),'hex'),
            'polygon',encode(ST_AsEWKB(ST_CollectionExtract(g,3),'NDR'),'hex'),
            'point_vertices',ST_NPoints(ST_CollectionExtract(g,1)),
            'linestring_vertices',ST_NPoints(ST_CollectionExtract(g,2)),
            'polygon_vertices',ST_NPoints(ST_CollectionExtract(g,3)),'area',ST_Area(g));
        EXCEPTION WHEN OTHERS THEN RETURN jsonb_build_object(
          'sqlstate',SQLSTATE,'message',SQLERRM); END $$;