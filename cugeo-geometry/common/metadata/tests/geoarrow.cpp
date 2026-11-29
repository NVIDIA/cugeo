// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Independent GeoArrow metadata, EPSG-code and catalog-SRID oracles.
#include <cugeo/geometry/metadata/geoarrow.h>
#include <clocale>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <tuple>
using namespace cugeo::geometry::metadata;
namespace {
void check(bool value,const char* message) {
  if (!value) throw std::logic_error(message);
}
void refused(const std::string& text) {
  try { (void)parseGeoArrowMetadata(text); }
  catch (const Error&) { return; }
  throw std::logic_error("invalid GeoArrow metadata accepted");
}
void facts() {
  for (const auto* text:{"","  ","{}",R"({"crs":null})",R"({"edges":"planar"})"}) {
    auto field=parseGeoArrowMetadata(text);
    check(field.crs==Crs::Null && field.crs_json.empty() && field.edges==Edges::Planar,
          "omitted or null crs is unknown, never a CRS84 default; omitted edges are planar");
  }
  for (const auto* text:{"", "{}", R"({"crs":null})", R"({"label":"edges"})"})
    check(!parseGeoArrowMetadata(text).edges_declared,"absent edge member retains its default provenance");
  for (const auto* text:{R"({"edges":"planar"})", R"({"edges":"spherical"})", R"({"edges":null})",
                       R"({"e\u0064ges":"planar"})"})
    check(parseGeoArrowMetadata(text).edges_declared,"explicit edge member is distinct from its default");
  auto field=parseGeoArrowMetadata(R"({"crs":{"id":{"authority":"EPSG","code":3857}},"crs_type":"projjson"})");
  check(field.crs==Crs::Object && field.crs_json==R"({"id":{"authority":"EPSG","code":3857}})" &&
        field.crs_type=="projjson","PROJJSON crs keeps its JSON text");
  field=parseGeoArrowMetadata(R"({"crs":"EPSG:4326","crs_type":"authority_code","edges":"spherical"})");
  check(field.crs==Crs::Other && field.crs_json=="\"EPSG:4326\"" && field.crs_type=="authority_code" &&
        field.edges==Edges::Spherical,"string crs keeps its JSON text; spherical edges");
  for (const auto* edges:{"\"vincenty\"","\"karney\"","null","1"})
    check(parseGeoArrowMetadata(std::string(R"({"edges":)")+edges+"}").edges==Edges::Other,
          "every edge other than planar or spherical is Other");
  check(parseGeoArrowMetadata(R"({"crs":4326})").crs==Crs::Other,"a non-string scalar crs is Other");
}
void errors() {
  for (const auto* text:{"[]","null","\"x\"","{","{\"crs\":}",R"({"crs":null,"crs":null})",
       R"({"crs_type":1})",R"({"a":1} trailing)"}) refused(text);
  refused(std::string((4u<<20)+1,' '));
  refused("{\"a\":"+std::string(64,'[')+std::string(64,']')+"}");
}
void codes() {
  auto code=[](const char* metadata){
    auto field=parseGeoArrowMetadata(metadata);
    return epsgCode(field.crs,field.crs_json);
  };
  check(code(R"({"crs":{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}})")==4326,"PROJJSON integer code");
  check(code(R"({"crs":{"id":{"authority":"epsg","code":"3857"}}})")==3857,"PROJJSON string code, any case");
  check(code(R"({"crs":"EPSG:2154"})")==2154 && code(R"({"crs":"epsg:2154"})")==2154,"authority string");
  for (const auto* metadata:{"{}",R"({"crs":null})",R"({"crs":"OGC:CRS84"})",R"({"crs":"EPSG:0"})",
       R"({"crs":"EPSG:-1"})",R"({"crs":"EPSG:2147483648"})",R"({"crs":"EPSG:"})",R"({"crs":"EPSG:12x"})",
       R"({"crs":{"id":{"authority":"OGC","code":"CRS84"}}})",R"({"crs":{"id":{"authority":"EPSG","code":4326.5}}})",
       R"({"crs":{"id":{"authority":"ESRI","code":102100}}})",
       R"({"crs":{"id":{"authority":"ESRI","code":"4326"}}})",
       R"({"crs":{"components":[{"id":{"authority":"EPSG","code":4326}}]}})",R"({"crs":{"id":[1]}})",
       R"({"crs":4326})"})
    check(!code(metadata).has_value(),"no EPSG code is named");
  check(!epsgCode(Crs::Omitted,"").has_value() && !epsgCode(Crs::Other,"").has_value(),
        "a GeoParquet crs without JSON names no code");
  check(epsgCode(parseGeoParquet(R"({"columns":{"g":{"crs":{"id":{"authority":"EPSG","code":32631}}}}})").at(0).crs,
                 parseGeoParquet(R"({"columns":{"g":{"crs":{"id":{"authority":"EPSG","code":32631}}}}})").at(0).crs_json)==32631,
        "a GeoParquet crs object names its code by the same rule");
}
void srids() {
  auto srid=[](const char* metadata){ return postgisSrid(parseGeoArrowMetadata(metadata)); };
  check(srid(R"({"crs":"4326","crs_type":"srid"})")==4326,"an srid crs names its SRID");
  check(srid(R"({"crs":"2147483647","crs_type":"srid"})")==2147483647,"the largest SRID");
  for (const auto* metadata:{"{}",R"({"crs":"4326"})",R"({"crs":"4326","crs_type":"authority_code"})",
       R"({"crs":"EPSG:4326","crs_type":"srid"})",R"({"crs":4326,"crs_type":"srid"})",
       R"({"crs":"0","crs_type":"srid"})",R"({"crs":"-4326","crs_type":"srid"})",
       R"({"crs":"+4326","crs_type":"srid"})",R"({"crs":"2147483648","crs_type":"srid"})",
       R"({"crs":"","crs_type":"srid"})",R"({"crs":"43 26","crs_type":"srid"})",
       R"({"crs":null,"crs_type":"srid"})"})
    check(!srid(metadata).has_value(),"no PostGIS SRID is named");
}
void catalog_authorities() {
  for (auto const& [srid, authority, code] : {
       std::tuple{4326, "EPSG", 4326}, std::tuple{3857, "EPSG", 3857},
       std::tuple{102100, "ESRI", 102100}}) {
    auto const value = postgisAuthority(srid);
    check(value && value->authority == authority && value->code == code,
          "captured stored SRID resolves its declared authority, not a guessed EPSG label");
  }
  for (auto const srid : {0, -1, 123456, 2147483647})
    check(!postgisAuthority(srid), "unmapped stored SRID has no guessed authority");
}

void catalog_srids() {
  // Stored labels from the pinned spatial_ref_sys authority capture.
  for (auto const& [object, expected] : {
       std::pair{R"({"id":{"authority":"EPSG","code":4326}})", 4326},
       std::pair{R"({"id":{"authority":"epsg","code":"0003857"}})", 3857},
       std::pair{R"({"id":{"authority":"ESRI","code":102100}})", 102100},
       std::pair{R"({"id":{"authority":"esri","code":102100}})", 102100},
       std::pair{R"({"id":{"authority":"eSrI","code":"2181"}})", 2181}}) {
    for (auto const* crs_type : {"", ",\"crs_type\":\"projjson\"", ",\"crs_type\":\"srid\"",
                                ",\"crs_type\":\"authority_code\""}) {
      auto const field = parseGeoArrowMetadata(std::string{"{\"crs\":"}+object+crs_type+"}");
      check(postgisSrid(field)==expected && field.crs_json==object,
            "catalog object supplies its stored SRID independently of crs_type and keeps raw JSON");
    }
    auto const column = parseGeoParquet(std::string{"{\"columns\":{\"g\":{\"crs\":"}+object+"}}}").at(0);
    check(postgisSrid(column)==expected && column.crs_json==object,
          "GeoParquet and GeoArrow share the catalog object rule and preserve raw JSON");
  }
  for (auto const* object : {
       R"({"id":{"authority":"ESRI","code":3857}})",
       R"({"id":{"authority":"EPSG","code":900913}})",
       R"({"id":{"authority":"EPSG","code":123456}})",
       R"({"id":{"authority":"OGC","code":"CRS84"}})",
       R"({"id":{"authority":"spatialreferencing.org","code":900913}})",
       R"({"id":{"authority":"esrİ","code":102100}})",
       R"({"id":{"authority":"esrı","code":102100}})",
       R"({"id":{"authority":"esri\u0000","code":102100}})",
       R"({"id":{"authority":"EPSG","code":4326.0}})",
       R"({"id":{"authority":"EPSG","code":4.326e3}})",
       R"({"id":{"authority":"EPSG","code":"+4326"}})",
       R"({"id":{"authority":"EPSG","code":0}})",
       R"({"id":{"authority":"EPSG","code":2147483648}})",
       R"({"id":{"authority":"EPSG"}})", R"({"id":null})",
       R"({"id":{"authority":"EPSG","authority":"ESRI","code":4326}})",
       R"({"ids":[{"authority":"EPSG","code":4326}]})",
       R"({"components":[{"id":{"authority":"EPSG","code":4326}}]})", "{}"}) {
    auto const field = parseGeoArrowMetadata(std::string{"{\"crs\":"}+object+"}");
    check(!postgisSrid(field) && field.crs_json==object,"unresolved objects stay opaque");
    auto const column = parseGeoParquet(std::string{"{\"columns\":{\"g\":{\"crs\":"}+object+"}}}").at(0);
    check(!postgisSrid(column) && column.crs_json==object,"unresolved GeoParquet objects stay opaque");
  }
  for (auto const* text : {"{}", R"({"crs":null})", R"({"crs":"EPSG:4326"})",
                          R"({"crs":"ESRI:102100"})"})
    check(!postgisSrid(parseGeoArrowMetadata(text)),"non-object CRS mapping is unchanged");
  for (auto const* column : {"{}", R"({"crs":null})", R"({"crs":"EPSG:4326"})"})
    check(!postgisSrid(parseGeoParquet(std::string{"{\"columns\":{\"g\":"}+column+"}}").at(0)),
          "GeoParquet omitted CRS84, unknown and string declarations name no stored label");
}
} // namespace
int main() {
  try {
    check(std::setlocale(LC_CTYPE, "") != nullptr,"the requested test locale is available");
    facts(); errors(); codes(); srids(); catalog_srids(); catalog_authorities();
    std::cout<<"GeoArrow extension facts/rejections/EPSG codes/SRIDs: PASS\n";
  }
  catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
