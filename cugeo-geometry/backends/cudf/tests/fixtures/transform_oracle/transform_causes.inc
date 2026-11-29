// Pinned PostGIS's answers for ST_Transform's failure causes, stored data.
// Do not edit; README.md states the cases, manifest.json the provenance.
#pragma once

#include "transform_oracle.inc"

namespace transform_oracle {

inline constexpr std::int64_t kMercatorInteriorInputIds[] = {92, 93, 94, 95};
inline char const* const kMercatorInteriorInputWkb[] = {"010100000000000000000018400000000000003e40", "01010000000000000000001c400000000000003e40", "01010000000000000000001c400000000000003f40", "010100000000000000000018400000000000003f40"};
inline constexpr std::int64_t kMercatorInteriorAnswerIds[] = {92, 93, 94, 95};
inline char const* const kMercatorInteriorAnswerWkb[] = {"01010000002589b7e3196224418df3f7ebdeba4a41", "0101000000abca00dfc8c727418df3f7ebdeba4a41", "0101000000abca00dfc8c72741be6b5a9236b74b41", "01010000002589b7e319622441be6b5a9236b74b41"};
inline constexpr std::int64_t kMercatorBoundInputIds[] = {87, 88};
inline char const* const kMercatorBoundInputWkb[] = {"0101000000000000000000f03f0000000000605640", "010100000000000000000010400000000000605640"};
inline constexpr std::int64_t kMercatorBoundAnswerIds[] = {87, 88};
inline char const* const kMercatorBoundAnswerWkb[] = {"0101000000310c4ada772dfb40458f900836878041", "0101000000310c4ada772d1b41458f900836878041"};
inline constexpr std::int64_t kMercatorPoleInputIds[] = {89, 90};
inline char const* const kMercatorPoleInputWkb[] = {"010100000000000000000010406666666666865640", "0101000000000000000000f03f6666666666865640"};
inline constexpr std::int64_t kMercatorPoleMultipolygonInputIds[] = {86};
inline char const* const kMercatorPoleMultipolygonInputWkb[] = {"01060000000200000001030000000100000005000000000000000000f03f00000000006056400000000000001040000000000060564000000000000010406666666666865640000000000000f03f6666666666865640000000000000f03f00000000006056400103000000010000000500000000000000000018400000000000003e400000000000001c400000000000003e400000000000001c400000000000003f4000000000000018400000000000003f4000000000000018400000000000003e40"};
inline constexpr std::int64_t kUtmPolePolygonInputIds[] = {80};
inline char const* const kUtmPolePolygonInputWkb[] = {"01030000000100000005000000000000000000f03f00000000006056400000000000001040000000000060564000000000000010406666666666865640000000000000f03f6666666666865640000000000000f03f0000000000605640"};
inline constexpr std::int64_t kUtmInverseInputIds[] = {58, 69};
inline char const* const kUtmInverseInputWkb[] = {"010300000002000000050000000000000080071e4100000000a0d24e4100000000c09d1f4100000000a0d24e4100000000c09d1f4100000000c0204f410000000080071e4100000000c0204f410000000080071e4100000000a0d24e410500000000000000e0741e410000000028e64e4100000000e0741e4100000000380d4f4100000000c0201f4100000000380d4f4100000000c0201f410000000028e64e4100000000e0741e410000000028e64e41", "010600000002000000010300000001000000050000000000000080071e4100000000a0d24e410000000080841e4100000000a0d24e410000000080841e4100000000b0f94e410000000080071e4100000000b0f94e410000000080071e4100000000a0d24e41010300000001000000050000000000000080011f4100000000b0f94e4100000000c09d1f4100000000b0f94e4100000000c09d1f4100000000c0204f410000000080011f4100000000c0204f410000000080011f4100000000b0f94e41"};
inline constexpr std::int64_t kUtmInverseAnswerIds[] = {58, 69};
inline char const* const kUtmInverseAnswerWkb[] = {"01030000000200000005000000e5e7c8ff0949074091fe13c3ad404240e4cb3b44a99b0940c1a12f4fa940424069a5a465969d094021ea8441d16e4240bc8bfed32e480740381264c4d56e4240e5e7c8ff0949074091fe13c3ad40424005000000e93177711ae90740ce4bbae9384c4240f6ccc1be0ce90740a0a335ec4c6342403be2817f80e50840d129e6354b634240163d8a84f7e40840d6e74436374c4240e93177711ae90740ce4bbae9384c4240", "01060000000200000001030000000100000005000000e5e7c8ff0949074091fe13c3ad404240edffffffffff0740920babdbae404240edffffffffff074074921ef5c25742408b349fe69c480740b3a0b0dac1574240e5e7c8ff0949074091fe13c3ad404240010300000001000000050000004fcb601963b70840b3a0b0dac157424057674bbc9e9c0940d445535fbd57424069a5a465969d094021ea8441d16e42401e74012cd1b70840381264c4d56e42404fcb601963b70840b3a0b0dac1574240"};
inline constexpr std::int64_t kNad83InverseInputIds[] = {97, 108};
inline char const* const kNad83InverseInputWkb[] = {"010300000002000000050000000000000080071e41000000003c0d514100000000c09d1f41000000003c0d514100000000c09d1f4100000000882a51410000000080071e4100000000882a51410000000080071e41000000003c0d51410500000000000000e0741e41000000000017514100000000e0741e4100000000c420514100000000c0201f4100000000c420514100000000c0201f41000000000017514100000000e0741e410000000000175141", "010600000002000000010300000001000000050000000000000080071e41000000003c0d51410000000080841e41000000003c0d51410000000080841e4100000000001751410000000080071e4100000000001751410000000080071e41000000003c0d5141010300000001000000050000000000000080011f4100000000c420514100000000c09d1f4100000000c420514100000000c09d1f4100000000882a51410000000080011f4100000000882a51410000000080011f4100000000c4205141"};
inline constexpr std::int64_t kNad83InverseAnswerIds[] = {97, 108};
inline char const* const kNad83InverseAnswerWkb[] = {"01030000000200000005000000c9e7a02108c652c0073393cdb5304440fa1da7b66db252c056f9d6b0b0304440ffa124bc5fb252c09232bfd54853444081d917580ec652c0c383f5fe4d534440c9e7a02108c652c0073393cdb530444005000000ea873446c1c052c01c26fb273f3c4440d2657988c1c052c049b87339c747444054c8c0ab70b852c069f5f543c547444067ce704273b852c0d1ca12343d3c4440ea873446c1c052c01c26fb273f3c4440", "01060000000200000001030000000100000005000000c9e7a02108c652c0073393cdb53044400000000000c052c0980bba0fb73044400000000000c052c05bd7072d3f3c4440050b64310ac652c0359bdbe93d3c4440c9e7a02108c652c0073393cdb530444001030000000100000005000000ba5975bcf3b952c03c3152fac547444076435f6a64b252c0f66347d5c0474440ffa124bc5fb252c09232bfd5485344407f26e8a7f1b952c0c383f5fe4d534440ba5975bcf3b952c03c3152fac5474440"};
inline constexpr std::int64_t kRegionInsideInputIds[] = {0, 1, 4, 12, 34};
inline char const* const kRegionInsideInputWkb[] = {"01010000006666666666164a40b81e85eb51b83b40", "0101000000ad77ba1e850b4a40b81e85eb51b83b40", "0101000000f6285c8fc2154a400c77f1285ccf3b40", "010300000002000000050000008fc2f5285c0f4a40295c8fc2f5a83b403d0ad7a3701d4a40295c8fc2f5a83b403d0ad7a3701d4a4048e17a14aec73b408fc2f5285c0f4a4048e17a14aec73b408fc2f5285c0f4a40295c8fc2f5a83b400500000052b81e85eb114a40ae47e17a14ae3b4052b81e85eb114a400000000000c03b409a99999999194a400000000000c03b409a99999999194a40ae47e17a14ae3b4052b81e85eb114a40ae47e17a14ae3b40", "010600000002000000010300000001000000050000008fc2f5285c0f4a40295c8fc2f5a83b4014ae47e17a144a40295c8fc2f5a83b4014ae47e17a144a407b14ae47e1ba3b408fc2f5285c0f4a407b14ae47e1ba3b408fc2f5285c0f4a40295c8fc2f5a83b4001030000000100000005000000d7a3703d0a174a40f6285c8fc2b53b403d0ad7a3701d4a40f6285c8fc2b53b403d0ad7a3701d4a4048e17a14aec73b40d7a3703d0a174a4048e17a14aec73b40d7a3703d0a174a40f6285c8fc2b53b40"};
inline constexpr std::int64_t kRegionInsideAnswerIds[] = {0, 1, 4, 12, 34};
inline char const* const kRegionInsideAnswerWkb[] = {"01010000003191396e66164a40c3650a8851b83b40", "0101000000ce759126850b4a4032dc0c8851b83b40", "010100000077333197c2154a40351f84c55bcf3b40", "01030000000200000005000000904eca305c0f4a4089700d5ff5a83b40d4a2a6ab701d4a4017430a5ff5a83b4087d3a8ab701d4a40116107b1adc73b40a580cc305c0f4a40c2910ab1adc73b40904eca305c0f4a4089700d5ff5a83b40050000006dbbf28ceb114a4044b5611714ae3b401303f48ceb114a4044b28a9cffbf3b4086306ca199194a4030f5889cffbf3b4051e96aa199194a4039f95f1714ae3b406dbbf28ceb114a4044b5611714ae3b40", "01060000000200000001030000000100000005000000904eca305c0f4a4089700d5ff5a83b406d6d1ae97a144a4081480c5ff5a83b4097b41be97a144a405f4235e4e0ba3b400596cb305c0f4a40166b36e4e0ba3b40904eca305c0f4a4089700d5ff5a83b4001030000000100000005000000396643450a174a4087d3df2bc2b53b40098ca7ab701d4a406a61de2bc2b53b4087d3a8ab701d4a40116107b1adc73b4017ae44450a174a400bd408b1adc73b40396643450a174a4087d3df2bc2b53b40"};
inline constexpr std::int64_t kRegionOutsideInputIds[] = {3, 5, 23, 45};
inline char const* const kRegionOutsideInputWkb[] = {"01010000002a2cb61e850b4a40b81e85eb51b83b40", "0101000000f6285c8fc2154a40120efa285ccf3b40", "0103000000020000000500000008ac1c5a640b4a40295c8fc2f5a83b403d0ad7a3701d4a40295c8fc2f5a83b403d0ad7a3701d4a4048e17a14aec73b4008ac1c5a640b4a4048e17a14aec73b4008ac1c5a640b4a40295c8fc2f5a83b400500000052b81e85eb114a40ae47e17a14ae3b4052b81e85eb114a400000000000c03b409a99999999194a400000000000c03b409a99999999194a40ae47e17a14ae3b4052b81e85eb114a40ae47e17a14ae3b40", "0106000000020000000103000000010000000500000008ac1c5a640b4a40295c8fc2f5a83b4014ae47e17a144a40295c8fc2f5a83b4014ae47e17a144a407b14ae47e1ba3b4008ac1c5a640b4a407b14ae47e1ba3b4008ac1c5a640b4a40295c8fc2f5a83b4001030000000100000005000000d7a3703d0a174a40f6285c8fc2b53b403d0ad7a3701d4a40f6285c8fc2b53b403d0ad7a3701d4a4048e17a14aec73b40d7a3703d0a174a4048e17a14aec73b40d7a3703d0a174a40f6285c8fc2b53b40"};
inline constexpr std::int64_t kRegionOutsideAnswerIds[] = {3, 5, 23, 45};
inline char const* const kRegionOutsideAnswerWkb[] = {"01010000002a2cb61e850b4a40b81e85eb51b83b40", "0101000000f6285c8fc2154a40120efa285ccf3b40", "0103000000020000000500000008ac1c5a640b4a40295c8fc2f5a83b40d4a2a6ab701d4a4017430a5ff5a83b4087d3a8ab701d4a40116107b1adc73b4008ac1c5a640b4a4048e17a14aec73b4008ac1c5a640b4a40295c8fc2f5a83b40050000006dbbf28ceb114a4044b5611714ae3b401303f48ceb114a4044b28a9cffbf3b4086306ca199194a4030f5889cffbf3b4051e96aa199194a4039f95f1714ae3b406dbbf28ceb114a4044b5611714ae3b40", "0106000000020000000103000000010000000500000008ac1c5a640b4a40295c8fc2f5a83b406d6d1ae97a144a4081480c5ff5a83b4097b41be97a144a405f4235e4e0ba3b4008ac1c5a640b4a407b14ae47e1ba3b4008ac1c5a640b4a40295c8fc2f5a83b4001030000000100000005000000396643450a174a4087d3df2bc2b53b40098ca7ab701d4a406a61de2bc2b53b4087d3a8ab701d4a40116107b1adc73b4017ae44450a174a400bd408b1adc73b40396643450a174a4087d3df2bc2b53b40"};
inline constexpr std::int64_t kRegionReverseInsideInputIds[] = {6, 7, 10};
inline char const* const kRegionReverseInsideInputWkb[] = {"01010000006666666666164a40b81e85eb51b83b40", "0101000000ad77ba1e850b4a40b81e85eb51b83b40", "0101000000f6285c8fc2154a400c77f1285ccf3b40"};
inline constexpr std::int64_t kRegionReverseInsideAnswerIds[] = {6, 7, 10};
inline char const* const kRegionReverseInsideAnswerWkb[] = {"0101000000943b935e66164a4039d7ff4e52b83b40", "01010000008779e316850b4a40cd60fd4e52b83b40", "01010000006f1e8787c2154a406ece5e8c5ccf3b40"};
inline constexpr std::int64_t kRegionReverseOutsideInputIds[] = {9, 11};
inline char const* const kRegionReverseOutsideInputWkb[] = {"01010000002a2cb61e850b4a40b81e85eb51b83b40", "0101000000f6285c8fc2154a40120efa285ccf3b40"};
inline constexpr std::int64_t kRegionReverseOutsideAnswerIds[] = {9, 11};
inline char const* const kRegionReverseOutsideAnswerWkb[] = {"01010000002a2cb61e850b4a40b81e85eb51b83b40", "0101000000f6285c8fc2154a40120efa285ccf3b40"};
inline constexpr std::int64_t kCatalog2972To32636InputIds[] = {6231};
inline char const* const kCatalog2972To32636InputWkb[] = {"01010000001bdce854bf9d19413f64dfca74a32241"};
inline constexpr std::int64_t kCatalog3313To32737InputIds[] = {16304};
inline char const* const kCatalog3313To32737InputWkb[] = {"0101000000b516bf9d946428411301a39803571a41"};
inline constexpr std::int64_t kChoice4211To32602InputIds[] = {169771};
inline char const* const kChoice4211To32602InputWkb[] = {"01010000003e0ad7a370855a4086eb51b81e85f7bf"};
inline constexpr std::int64_t kRegion4613To32604InputIds[] = {172373};
inline char const* const kRegion4613To32604InputWkb[] = {"0101000000ec51b81e85335d40809999999999993f"};
inline constexpr std::int64_t kUnprepared5365To32631InputIds[] = {177807};
inline char const* const kUnprepared5365To32631InputWkb[] = {"01010000005c8fc2f5287c55c0d7a3703d0ad71b40"};
inline constexpr std::int64_t kGrs80Utm4489InsideInputIds[] = {0};
inline char const* const kGrs80Utm4489InsideInputWkb[] = {"0101000000a0306d0128460e4174fe10e67b194541"};
inline constexpr std::int64_t kGrs80Utm4489InsideAnswerIds[] = {0};
inline char const* const kGrs80Utm4489InsideAnswerWkb[] = {"01010000006609862da37f1c41810184be48624241"};
inline constexpr std::int64_t kGrs80Utm4489BeyondInputIds[] = {1};
inline char const* const kGrs80Utm4489BeyondInputWkb[] = {"0101000000fca214b44c273241022e43f88a1c4841"};
inline constexpr std::int64_t kGrs80Utm4489BeyondAnswerIds[] = {1};
inline char const* const kGrs80Utm4489BeyondAnswerWkb[] = {"0101000000e9936e61e3133741d9282bf0b6614541"};
inline constexpr std::int64_t kGrs80Utm4489RejectedInputIds[] = {2};
inline char const* const kGrs80Utm4489RejectedInputWkb[] = {"010100000032d7fe70f37160410000000000000000"};
inline constexpr std::int64_t kGrs80Utm4489NorthingInputIds[] = {6};
inline char const* const kGrs80Utm4489NorthingInputWkb[] = {"0101000000713d0a532e6660416f1283c06a5eef40"};
inline constexpr std::int64_t kGrs80Utm4489NorthingAnswerIds[] = {6};
inline char const* const kGrs80Utm4489NorthingAnswerWkb[] = {"01010000006ed8a77463934f4175da3b8bcc43aa41"};
inline constexpr std::int64_t kGrs80Utm6369InsideInputIds[] = {3};
inline char const* const kGrs80Utm6369InsideInputWkb[] = {"0101000000f95276c8c77929c10704fa559e674441"};
inline constexpr std::int64_t kGrs80Utm6369InsideAnswerIds[] = {3};
inline char const* const kGrs80Utm6369InsideAnswerWkb[] = {"01010000000000000080841e4154914f5455c34141"};
inline constexpr std::int64_t kGrs80Utm6369BeyondInputIds[] = {4};
inline char const* const kGrs80Utm6369BeyondInputWkb[] = {"0101000000cc3ea3ddc057f640022e43f88a1c4841"};
inline constexpr std::int64_t kGrs80Utm6369BeyondAnswerIds[] = {4};
inline char const* const kGrs80Utm6369BeyondAnswerWkb[] = {"0101000000e9936e61e3133741d9282bf0b6614541"};
inline constexpr std::int64_t kGrs80Utm6369RejectedInputIds[] = {5};
inline char const* const kGrs80Utm6369RejectedInputWkb[] = {"010100000032d7fe70f37160410000000000000000"};
inline constexpr std::int64_t kGrs80Utm6369NorthingInputIds[] = {8};
inline char const* const kGrs80Utm6369NorthingInputWkb[] = {"0101000000986e1283ba695c416f1283c06a5eef40"};
inline constexpr std::int64_t kGrs80Utm6369NorthingAnswerIds[] = {8};
inline char const* const kGrs80Utm6369NorthingAnswerWkb[] = {"0101000000106dbbd162934f41dd17dc93cc43aa41"};

inline constexpr Table kCauseTables[] = {
    {"mercator_interior_input", 4326, 4, kMercatorInteriorInputIds, kMercatorInteriorInputWkb},
    {"mercator_bound_input", 4326, 2, kMercatorBoundInputIds, kMercatorBoundInputWkb},
    {"mercator_pole_input", 4326, 2, kMercatorPoleInputIds, kMercatorPoleInputWkb},
    {"mercator_pole_multipolygon_input", 4326, 1, kMercatorPoleMultipolygonInputIds, kMercatorPoleMultipolygonInputWkb},
    {"utm_pole_polygon_input", 4326, 1, kUtmPolePolygonInputIds, kUtmPolePolygonInputWkb},
    {"utm_inverse_input", 32631, 2, kUtmInverseInputIds, kUtmInverseInputWkb},
    {"nad83_inverse_input", 26918, 2, kNad83InverseInputIds, kNad83InverseInputWkb},
    {"region_inside_input", 4326, 5, kRegionInsideInputIds, kRegionInsideInputWkb},
    {"region_outside_input", 4326, 4, kRegionOutsideInputIds, kRegionOutsideInputWkb},
    {"region_reverse_inside_input", 4693, 3, kRegionReverseInsideInputIds, kRegionReverseInsideInputWkb},
    {"region_reverse_outside_input", 4693, 2, kRegionReverseOutsideInputIds, kRegionReverseOutsideInputWkb},
    {"catalog_2972_to_32636_input", 2972, 1, kCatalog2972To32636InputIds, kCatalog2972To32636InputWkb},
    {"catalog_3313_to_32737_input", 3313, 1, kCatalog3313To32737InputIds, kCatalog3313To32737InputWkb},
    {"choice_4211_to_32602_input", 4211, 1, kChoice4211To32602InputIds, kChoice4211To32602InputWkb},
    {"region_4613_to_32604_input", 4613, 1, kRegion4613To32604InputIds, kRegion4613To32604InputWkb},
    {"unprepared_5365_to_32631_input", 5365, 1, kUnprepared5365To32631InputIds, kUnprepared5365To32631InputWkb},
    {"grs80_utm_4489_inside_input", 54036, 1, kGrs80Utm4489InsideInputIds, kGrs80Utm4489InsideInputWkb},
    {"grs80_utm_4489_beyond_input", 54036, 1, kGrs80Utm4489BeyondInputIds, kGrs80Utm4489BeyondInputWkb},
    {"grs80_utm_4489_rejected_input", 54036, 1, kGrs80Utm4489RejectedInputIds, kGrs80Utm4489RejectedInputWkb},
    {"grs80_utm_4489_northing_input", 54036, 1, kGrs80Utm4489NorthingInputIds, kGrs80Utm4489NorthingInputWkb},
    {"grs80_utm_6369_inside_input", 54036, 1, kGrs80Utm6369InsideInputIds, kGrs80Utm6369InsideInputWkb},
    {"grs80_utm_6369_beyond_input", 54036, 1, kGrs80Utm6369BeyondInputIds, kGrs80Utm6369BeyondInputWkb},
    {"grs80_utm_6369_rejected_input", 54036, 1, kGrs80Utm6369RejectedInputIds, kGrs80Utm6369RejectedInputWkb},
    {"grs80_utm_6369_northing_input", 54036, 1, kGrs80Utm6369NorthingInputIds, kGrs80Utm6369NorthingInputWkb},
};

inline constexpr Case kCauseCases[] = {
    {"mercator_interior", "mercator_interior_input", false, 3857, Shape::kProject, 0, 4, kMercatorInteriorAnswerIds, kMercatorInteriorAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"mercator_bound", "mercator_bound_input", false, 3857, Shape::kProject, 0, 2, kMercatorBoundAnswerIds, kMercatorBoundAnswerWkb, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, nullptr, nullptr, nullptr},
    {"mercator_pole", "mercator_pole_input", false, 3857, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", nullptr, nullptr},
    {"mercator_pole_multipolygon", "mercator_pole_multipolygon_input", false, 3857, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", nullptr, nullptr},
    {"utm_pole_polygon", "utm_pole_polygon_input", false, 32631, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", nullptr, nullptr},
    {"utm_inverse", "utm_inverse_input", false, 4326, Shape::kProject, 0, 2, kUtmInverseAnswerIds, kUtmInverseAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"nad83_inverse", "nad83_inverse_input", false, 4326, Shape::kProject, 0, 2, kNad83InverseAnswerIds, kNad83InverseAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"region_inside", "region_inside_input", false, 4693, Shape::kProject, 0, 5, kRegionInsideAnswerIds, kRegionInsideAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"region_outside", "region_outside_input", false, 4693, Shape::kProject, 0, 4, kRegionOutsideAnswerIds, kRegionOutsideAnswerWkb, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, nullptr, nullptr, nullptr},
    {"region_reverse_inside", "region_reverse_inside_input", false, 4326, Shape::kProject, 0, 3, kRegionReverseInsideAnswerIds, kRegionReverseInsideAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"region_reverse_outside", "region_reverse_outside_input", false, 4326, Shape::kProject, 0, 2, kRegionReverseOutsideAnswerIds, kRegionReverseOutsideAnswerWkb, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, nullptr, nullptr, nullptr},
    {"catalog_2972_to_32636", "catalog_2972_to_32636_input", false, 32636, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", "transform: Point outside of projection domain (2050)", nullptr},
    {"catalog_3313_to_32737", "catalog_3313_to_32737_input", false, 32737, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", "transform: Point outside of projection domain (2050)", nullptr},
    {"choice_4211_to_32602", "choice_4211_to_32602_input", false, 32602, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", "transform: Point outside of projection domain (2050)", nullptr},
    {"region_4613_to_32604", "region_4613_to_32604_input", false, 32604, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "XX000", "transform: Point outside of projection domain (2050)", nullptr},
    {"unprepared_5365_to_32631", "unprepared_5365_to_32631_input", false, 32631, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "XX000", "transform: Point outside of projection domain (2050)", nullptr},
    {"grs80_utm_4489_inside", "grs80_utm_4489_inside_input", false, 4489, Shape::kProject, 0, 1, kGrs80Utm4489InsideAnswerIds, kGrs80Utm4489InsideAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"grs80_utm_4489_beyond", "grs80_utm_4489_beyond_input", false, 4489, Shape::kProject, 0, 1, kGrs80Utm4489BeyondAnswerIds, kGrs80Utm4489BeyondAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"grs80_utm_4489_rejected", "grs80_utm_4489_rejected_input", false, 4489, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", nullptr, nullptr},
    {"grs80_utm_4489_northing", "grs80_utm_4489_northing_input", false, 4489, Shape::kProject, 0, 1, kGrs80Utm4489NorthingAnswerIds, kGrs80Utm4489NorthingAnswerWkb, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, nullptr, nullptr, nullptr},
    {"grs80_utm_6369_inside", "grs80_utm_6369_inside_input", false, 6369, Shape::kProject, 0, 1, kGrs80Utm6369InsideAnswerIds, kGrs80Utm6369InsideAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"grs80_utm_6369_beyond", "grs80_utm_6369_beyond_input", false, 6369, Shape::kProject, 0, 1, kGrs80Utm6369BeyondAnswerIds, kGrs80Utm6369BeyondAnswerWkb, CUGEO_GEOMETRY_CUDF_SUCCESS, nullptr, nullptr, nullptr},
    {"grs80_utm_6369_rejected", "grs80_utm_6369_rejected_input", false, 6369, Shape::kProject, 0, 0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "XX000", nullptr, nullptr},
    {"grs80_utm_6369_northing", "grs80_utm_6369_northing_input", false, 6369, Shape::kProject, 0, 1, kGrs80Utm6369NorthingAnswerIds, kGrs80Utm6369NorthingAnswerWkb, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, nullptr, nullptr, nullptr},
};

}  // namespace transform_oracle
