// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Selecting a test binary's named cases from the command line.
//
// Owns: which entries of a binary's `cases[]` table run, failing on a name
// the table does not have, and the `--registered` check that the ctest
// registration names every case of the table, so no case compiles without
// running. Does not own: the cases themselves.
#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cuda::test {

using Case = std::pair<const char*, std::function<void()>>;

// No arguments: runs every case. `name ...`: runs those (each must exist).
// `--registered name ...`: runs nothing, and fails unless the names are
// exactly the cases of the table.
template <std::size_t N>
void run_selected_cases(int argc, char** argv, const Case (&cases)[N]) {
    std::vector<std::string> args(argv + 1, argv + argc);
    const bool registered = !args.empty() && args.front() == "--registered";
    if (registered) args.erase(args.begin());
    std::vector<std::string> known;
    for (const auto& c : cases) known.emplace_back(c.first);
    for (const auto& name : args)
        if (std::find(known.begin(), known.end(), name) == known.end())
            throw std::runtime_error("unknown case " + name);
    if (registered) {
        auto listed = args;
        auto all = known;
        std::sort(listed.begin(), listed.end());
        std::sort(all.begin(), all.end());
        if (listed != all) {
            std::string message = "registered cases differ from the cases of the table:";
            for (const auto& name : all) message += " " + name;
            throw std::runtime_error(message);
        }
        return;
    }
    for (const auto& [name, run_case] : cases) {
        const bool selected =
            args.empty() || std::find(args.begin(), args.end(), name) != args.end();
        if (selected) run_case();
    }
}

}  // namespace cugeo::geometry::cuda::test
