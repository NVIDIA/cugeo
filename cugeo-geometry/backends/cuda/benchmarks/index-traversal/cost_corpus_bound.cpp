// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The bounds of the cost-row corpus, on the host: at a bound of 1,000,000
// bytes, first_oversize refuses the smoke grid's F4 shape (2,942,208 bytes)
// and names it; at kMaxCoordinateBytes it refuses no smoke shape. Every
// crossing-grid shape lies within kMaxCoordinateBytes. Exit 0 when all
// hold, 1 otherwise.

#include "cost_corpus.hpp"

#include <iostream>

int main() {
    const auto shapes = cost_corpus::grid("smoke");
    const auto over = cost_corpus::first_oversize(shapes, 1000000);
    if (!over || over->shape != "F4/n512/q512/self" || over->bytes <= 1000000) {
        std::cerr << "FAIL: the 1,000,000-byte bound refuses "
                  << (over ? over->shape + " at " + std::to_string(over->bytes) : "no shape")
                  << ", not F4/n512/q512/self\n";
        return 1;
    }
    if (const auto all = cost_corpus::first_oversize(shapes, cost_corpus::kMaxCoordinateBytes)) {
        std::cerr << "FAIL: the corpus bound refuses " << all->shape << '\n';
        return 1;
    }
    const auto crossing = cost_corpus::grid("crossing");
    if (crossing.empty()) {
        std::cerr << "FAIL: the crossing grid holds no shape\n";
        return 1;
    }
    if (const auto beyond = cost_corpus::first_oversize(crossing, cost_corpus::kMaxCoordinateBytes)) {
        std::cerr << "FAIL: the corpus bound refuses " << beyond->shape << '\n';
        return 1;
    }
    std::cout << "refused " << over->shape << " at " << over->bytes << " coordinate bytes; "
              << crossing.size() << " crossing shapes within the bound\n";
    return 0;
}
