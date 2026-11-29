// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent metadata, JSON rejection and resource-bound oracles.
// Does not own: file acquisition, geometry decoding or production parsing.
#include <cugeo/geometry/metadata/geoparquet.h>
#include <iostream>
#include <utility>
using namespace cugeo::geometry::metadata;
namespace {
void check(bool value,const char* message) {
  if (!value) throw std::logic_error(message);
}
std::string geo(std::string body) { return "{\"columns\":{\"shape\":"+body+"}}"; }
template <class Function> void refused_by(Function function,const std::string& text) {
  try { (void)function(text); }
  catch (const Error&) { return; }
  throw std::logic_error("invalid metadata accepted");
}
void refused(const std::string& text) {
  refused_by(parseGeoParquet,text);
  refused_by(datasetDeclaration,text);
}
void facts() {
  check(parseGeoParquet("").empty(),"absent metadata");
  auto const primary = parseGeoParquet(R"({"primary_column":"b","columns":{"a":{},"b":{}}})");
  check(!primary.at(0).primary && primary.at(1).primary, "primary geometry names the declared column");
  check(!parseGeoParquet(geo("{}")).at(0).primary, "missing primary remains unspecified");
  for (auto const* value : {"null", "42", "\"\"", "\"missing\""})
    refused(std::string{"{\"primary_column\":"} + value + ",\"columns\":{\"shape\":{}}}");
  auto column=parseGeoParquet(geo(R"({"encoding":"WKB","geometry_types":["Point ZM","Polygon"],"crs":null})")).at(0);
  check(column.name=="shape" && column.encoding=="WKB","binding facts");
  check(column.family_mask==(Point|Polygon) && column.axes==Axes::XYZM,"family and axes");
  check(column.crs==Crs::Null && column.edges==Edges::Planar,"NULL CRS and default planar edges");
  column=parseGeoParquet(geo(R"({"geometry_types":["Point","unknown"]})")).at(0);
  check(column.family_mask==0 && column.crs==Crs::Omitted,"unknown does not narrow family; omitted differs from NULL");
  column=parseGeoParquet(geo(R"({"geometry_types":["MultiPoint M","LineString","MultiLineString","MultiPolygon","GeometryCollection"],"crs":{"type":"GeographicCRS"},"edges":"spherical"})")).at(0);
  check(column.family_mask==(MultiPoint|LineString|MultiLineString|MultiPolygon|GeometryCollection),"all remaining families");
  check(column.axes==Axes::XYM && column.crs==Crs::Object && !column.crs_json.empty(),"M axes and CRS object");
  check(column.edges==Edges::Spherical && column.bbox_leaves.empty(),"spherical edges disable bounds");
  const std::string covering=R"({"bbox":{"xmin":["bounds","lo_x"],"ymin":["bounds","lo_y"],"xmax":["bounds","hi_x"],"ymax":["bounds","hi_y"]}})";
  column=parseGeoParquet(geo("{\"covering\":"+covering+"}")).at(0);
  check(column.bbox_leaves==std::vector<std::vector<std::string>>{{"bounds","lo_x"},{"bounds","lo_y"},{"bounds","hi_x"},{"bounds","hi_y"}},"covering paths");
  for (const auto& hint:{"null","42","[]","{}","{\"bbox\":{\"xmin\":[]}}"}) {
    column=parseGeoParquet(geo(std::string("{\"covering\":")+hint+"}")).at(0);
    check(column.bbox_leaves.empty(),"unsupported covering is an optimization decline");
  }
  column=parseGeoParquet(geo(R"({"covering":{"bbox":{"xmin":["a"],"xmin":["b"]}},"unknown":{"a":1,"a":2}})")).at(0);
  check(column.bbox_leaves.empty(),"ambiguous optional covering disables pruning");
  column=parseGeoParquet(geo(R"({"encoding":"point","edges":"planar"})")).at(0);
  check(column.bbox_leaves==std::vector<std::vector<std::string>>{{"shape","x"},{"shape","y"},{"shape","x"},{"shape","y"}},"native point bounds");
  for (const auto& value:{"null","42","\"unknown\""}) {
    column=parseGeoParquet(geo(std::string("{\"edges\":")+value+"}")).at(0);
    check(column.edges==Edges::Other && column.bbox_leaves.empty(),"unknown edges are not planar");
  }
  check(parseGeoParquet(R"({"columns":{"\uD83D\uDE80":{}}})").at(0).name=="\xf0\x9f\x9a\x80","Unicode surrogate pair");
  check(parseGeoParquet(R"({"columns":{"naïve":{}}})").at(0).name=="naïve","UTF-8 name");
  column=parseGeoParquet("{ \"columns\" : { \"shape\" : { \"encoding\" : \"point\" ,\n \"edges\" : \"spherical\"\n } } }").at(0);
  check(column.encoding=="point" && column.edges==Edges::Spherical,"whitespace around string members");
}
void errors() {
  for (const auto& text:{"{}","[]","null","{\"columns\":{}}","{\"columns\":[]}",
       "{\"columns\":{\"shape\":{},\"shape\":{}}}","{\"columns\":{\"shape\":{}}} trailing"}) refused(text);
  for (const auto& value:{"undefined","NaN","Infinity","01","-","1.","1e","+1","truefalse",
       "[1,]","{\"a\":1,}","\"\\uD800\"","\"\\uDC00\""})
    refused(geo(std::string("{\"unknown\":")+value+"}"));
  for (const auto& body:{"{\"encoding\":42}","{\"encoding\":\"WKB\",\"encoding\":\"point\"}","{\"geometry_types\":42}","{\"geometry_types\":[42]}",
       "{\"geometry_types\":[\"Point\",]}"}) refused(geo(body));
  refused(geo("{\"unknown\":\""+std::string("\xc0\xaf",2)+"\"}"));
  refused(geo("{\"unknown\":\""+std::string("\xed\xa0\x80",3)+"\"}"));
  refused(std::string((4u<<20)+1,' '));
  refused(geo("{\"unknown\":"+std::string(64,'[')+"null"+std::string(64,']')+"}"));
  std::string wide="{\"columns\":{";
  for (unsigned i=0;i<4097;++i) wide+=(i ? "," : "")+std::string("\"c")+std::to_string(i)+"\":{}";
  refused(wide+"}}");
  (void)parseGeoParquet(geo(R"({"unknown":[true,false,null,-0,1.25e-2,{"x":42}]})"));
  refused(geo(R"({"bbox":[0,0,1,]})"));
  refused(geo("{\"bbox\":"+std::string(64,'[')+"0"+std::string(64,']')+"}"));
}
std::string file(std::string column) {
  return R"({"version":"1.1.0","primary_column":"shape","columns":{"shape":)"+column+"}}";
}
void declarations() {
  check(datasetDeclaration("").empty(),"absent metadata declares nothing");
  check(datasetDeclaration(" { \"version\" : \"1.1.0\", \"columns\" : { \"shape\" : { \"bbox\" : [0, 1, 2, 3],"
      " \"encoding\" : \"\\u0057KB\", \"crs\" : {\"b\" : 1.50, \"a\" : \"\\\"\\n\"} } } } ")==
      R"({"columns":{"shape":{"crs":{"a":"\"\u000a","b":1.50},"encoding":"WKB"}},"version":"1.1.0"})",
      "canonical text: sorted members, re-escaped strings, numbers as written, no column bbox");
  check(datasetDeclaration(geo(" { \"geometry_types\" : [ \"Point\" , \"Polygon\" ] , \"x\" : { } , \"y\" : [ ] ,"
      " \"z\" : \"a b\\u001f\" } "))==
      R"({"columns":{"shape":{"geometry_types":["Point","Polygon"],"x":{},"y":[],"z":"a b\u001f"}}})",
      "canonical text: arrays in order, empty containers, a space and a control character");
  check(datasetDeclaration(geo(R"({"unknown":{"a":2,"a":1}})"))==R"({"columns":{"shape":{"unknown":{"a":2,"a":1}}}})",
      "canonical text: repeated members keep their order");
  const std::string base=R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar","bbox":[0,0,1,1]})";
  const auto key=datasetDeclaration(file(base));
  const std::string two=R"({"columns":{"shape":{},"other":{}},"primary_column":")";
  check(datasetDeclaration(two+"shape\"}")!=datasetDeclaration(two+"other\"}"),
        "primary selection changes the dataset declaration");
  for (const auto& column:{
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar","bbox":[-5.5,10,99,1e3]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar","bbox":[0,0,0,1,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar"})",
       R"({"bbox":[2,2,3,3],"edges":"planar","crs":null,"geometry_types":["Point","Polygon"],"encoding":"WKB"})"})
    check(datasetDeclaration(file(column))==key,"a column's bbox is per file: value, dimension, presence and position");
  const std::string covering=R"("covering":{"bbox":{"xmin":["b","xmin"],"ymin":["b","ymin"],"xmax":["b","xmax"],"ymax":["b","ymax"]}})";
  for (const auto& column:{
       R"({"encoding":"point","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point"],"crs":null,"edges":"planar","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point Z","Polygon Z"],"crs":null,"edges":"planar","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"edges":"planar","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":{"id":{"authority":"EPSG","code":4326}},"edges":"planar","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"spherical","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar","orientation":"counterclockwise","bbox":[0,0,1,1]})",
       R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar","epoch":2020,"bbox":[0,0,1,1]})"})
    check(datasetDeclaration(file(column))!=key,"each other column member is declared for the dataset");
  const std::string covered=R"({"encoding":"WKB","geometry_types":["Point","Polygon"],"crs":null,"edges":"planar",)"+covering+R"(,"bbox":[0,0,1,1]})";
  std::string moved=covered;
  moved.replace(moved.find(R"(["b","xmax"])"),12,R"(["c","xmax"])");
  check(datasetDeclaration(file(covered))!=key && datasetDeclaration(file(moved))!=datasetDeclaration(file(covered)),
        "a covering's bbox paths are declared, not per-file bounds");
  check(datasetDeclaration(R"({"version":"1.0.0","primary_column":"shape","columns":{"shape":)"+base+"}}")!=key &&
        datasetDeclaration(R"({"version":"1.1.0","primary_column":"shape","bbox":[0,0,1,1],"columns":{"shape":)"+base+"}}")!=key &&
        datasetDeclaration(R"({"version":"1.1.0","primary_column":"shape","columns":{"shape":)"+base+R"(,"other":{"encoding":"WKB"}}})")!=key,
        "root members and the column set are declared; only column bboxes are excluded");
  check(datasetDeclaration(geo(R"({"unknown":1})"))!=datasetDeclaration(geo(R"({"unknown":1.0})")) &&
        datasetDeclaration(geo(R"({"unknown":{"a":1,"a":2}})"))!=datasetDeclaration(geo(R"({"unknown":{"a":2,"a":1}})")),
        "number spelling and the order of repeated members are kept");
  check(datasetDeclaration(R"({"columns":{"shape":{}},"extension":{"shape":{"bbox":[0]}}})")!=
        datasetDeclaration(R"({"columns":{"shape":{}},"extension":{"shape":{"bbox":[1]}}})") &&
        datasetDeclaration(geo(R"({"columns":{"inner":{"bbox":[0]}}})"))!=datasetDeclaration(geo(R"({"columns":{"inner":{"bbox":[1]}}})")),
        "a bbox outside a column object of the root columns member is declared");
}
std::string pandas(const std::string& index,const std::string& name="id",const std::string& metadata="null") {
  return R"({"index_columns": [)"+index+R"(], "column_indexes": [{"name": null, "field_name": null, )"
         R"("pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}], )"
         R"("columns": [{"name": ")"+name+R"(", "field_name": ")"+name+R"(", "pandas_type": "int64", )"
         R"("numpy_type": "int64", "metadata": )"+metadata+R"(}], "creator": {"library": "pyarrow", )"
         R"("version": "23.0.1"}, "attributes": {}, "pandas_version": "3.0.6"})";
}
std::string range(const std::string& bounds,const std::string& name="null") {
  return R"({"kind": "range", "name": )"+name+", "+bounds+"}";
}
void pandas_declarations() {
  check(pandasDatasetDeclaration(R"({"index_columns":[{"kind":"range","name":null,"start":0,"stop":3,"step":1}],"x":1})")==
        R"({"index_columns":[{"kind":"range","name":null}],"x":1})",
        "a range descriptor's bounds are removed and every other member kept");
  const auto key=pandasDatasetDeclaration(pandas(range(R"("start": 0, "stop": 3, "step": 1)")));
  for (const auto* bounds:{R"("start": 0, "stop": 4, "step": 1)",R"("start": 7, "stop": -2, "step": -3)",
                           R"("step": 2, "stop": 123456789012345678901234567890, "start": -0)"})
    check(pandasDatasetDeclaration(pandas(range(bounds)))==key,"a RangeIndex's start, stop and step are per file");
  check(pandasDatasetDeclaration(pandas(R"({"name":null,"step":1,"stop":3,"start":0,"kind":"r\u0061nge"})"))==key,
        "a range descriptor is recognized by its decoded kind, in any member order");
  check(pandasDatasetDeclaration(" "+pandas(range(R"("start": 0, "stop": 3, "step": 1)"))+"\n")==key,
        "surrounding whitespace is not declared");
  for (const auto& other:{pandas(range(R"("start": 0, "stop": 3, "step": 1)"),"other"),
                          pandas(range(R"("start": 0, "stop": 3, "step": 1)"),"id",R"({"unit": "m"})"),
                          pandas(range(R"("start": 0, "stop": 3, "step": 1)",R"("row")")),
                          pandas(range(R"("start": 0, "stop": 3, "step": 1, "extra": 1)")),
                          pandas(R"("__index_level_0__")"),
                          pandas(""),
                          pandas(range(R"("start": 0, "stop": 3, "step": 1)")+R"(, "__index_level_0__")")})
    check(pandasDatasetDeclaration(other)!=key,
          "column entries, the index name, other descriptor members and other indexes are declared");
  check(pandasDatasetDeclaration(pandas(R"("a")"))!=pandasDatasetDeclaration(pandas(R"("b")")),
        "a non-range index is declared");
  check(pandasDatasetDeclaration(pandas(R"({"kind": "other", "start": 0})"))!=
        pandasDatasetDeclaration(pandas(R"({"kind": "other", "start": 1})")) &&
        pandasDatasetDeclaration(pandas(R"({"start": 0, "stop": 3, "step": 1})"))!=
        pandasDatasetDeclaration(pandas(R"({"start": 0, "stop": 4, "step": 1})")),
        "bounds of a descriptor whose kind is not range are declared");
  check(pandasDatasetDeclaration(R"({"columns":[{"kind":"range","start":0,"stop":3,"step":1}]})")!=
        pandasDatasetDeclaration(R"({"columns":[{"kind":"range","start":0,"stop":4,"step":1}]})") &&
        pandasDatasetDeclaration(R"({"x":{"index_columns":[{"kind":"range","start":0,"stop":3,"step":1}]}})")!=
        pandasDatasetDeclaration(R"({"x":{"index_columns":[{"kind":"range","start":0,"stop":4,"step":1}]}})") &&
        pandasDatasetDeclaration(R"({"index_columns":[[{"kind":"range","start":0,"stop":3,"step":1}]]})")!=
        pandasDatasetDeclaration(R"({"index_columns":[[{"kind":"range","start":0,"stop":4,"step":1}]]})"),
        "only the root index_columns descriptors lose their bounds");
  check(pandasDatasetDeclaration("[1]")=="[1]" && pandasDatasetDeclaration("null")=="null",
        "a JSON value other than an object is declared as written");
  for (const auto& malformed:{std::string{},std::string{"{"},std::string{"not json"},std::string{"{} {}"},
                              std::string{R"({"a":1,})"},
                              pandas(range(R"("start": 0, "step": 1)")),
                              pandas(range(R"("start": 0, "stop": 3)")),
                              pandas(range(R"("stop": 3, "step": 1)")),
                              pandas(range(R"("start": 1.5, "stop": 3, "step": 1)")),
                              pandas(range(R"("start": 1e3, "stop": 3, "step": 1)")),
                              pandas(range(R"("start": "0", "stop": 3, "step": 1)")),
                              pandas(range(R"("start": null, "stop": 3, "step": 1)")),
                              pandas(range(R"("start": 0, "stop": 3, "step": 0)")),
                              pandas(range(R"("start": 0, "stop": 3, "step": -0)")),
                              pandas(range(R"("start": 0, "start": 0, "stop": 3, "step": 1)")),
                              pandas(R"({"kind": "range", "kind": "range", "start": 0, "stop": 3, "step": 1})"),
                              pandas(R"({"kind": "other", "kind": "range"})"),
                              std::string(64,'[')+std::string(64,']'),
                              "\""+std::string((4u<<20)-1,'a')+"\""})
    refused_by(pandasDatasetDeclaration,malformed);
  check(pandasDatasetDeclaration(std::string(63,'[')+std::string(63,']')).size()==126,
        "63 nested containers are within the bound");
}
} // namespace
int main() {
  try { facts(); errors(); declarations(); pandas_declarations(); std::cout<<"reader-independent GeoParquet facts/rejections/bounds/declarations: PASS\n"; }
  catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
