// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "generated_encoding.hpp"
struct Measurement {
    metadata_encoding::Parameters parameters{};
    metadata_encoding::Stats stats{};
    std::array<double,6> field_ms{};
};
using Spans=std::array<metadata_encoding::Span,6>;
using Recognizer=Measurement(*)(const Spans&,uint64_t);
extern "C" Measurement recognize_sse2(const Spans&,uint64_t);
extern "C" Measurement recognize_avx2(const Spans&,uint64_t);
