// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fixture_identity.hpp"
#include "../proximity/postgis_fixture.hpp"
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {
cugeo_geometry_cuda_fixture::Kind kind(const std::string& name) {
    if (name == "classification") return cugeo_geometry_cuda_fixture::Kind::classification;
    if (name == "proximity") return cugeo_geometry_cuda_fixture::Kind::proximity;
    if (name == "rows") return cugeo_geometry_cuda_fixture::Kind::rows;
    throw std::runtime_error("unknown fixture kind");
}
void check(const std::string& bytes, cugeo_geometry_cuda_fixture::Kind type, std::streamoff payload) {
    std::istringstream input(bytes);
    cugeo_geometry_cuda_fixture::read_header(input, type);
    if (input.tellg() != payload) throw std::runtime_error("fixture payload position differs");
}
void rejected(const std::string& bytes, cugeo_geometry_cuda_fixture::Kind type) {
    std::istringstream input(bytes);
    try { cugeo_geometry_cuda_fixture::read_header(input, type); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("hostile fixture identity accepted");
}
}
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--schema") {
            const auto& definition = cugeo_geometry_cuda_fixture::schemas[static_cast<std::size_t>(kind(argv[2]))];
            for (auto byte : definition.identity) std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(byte);
            std::cout << '\n';
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--read") {
            if (kind(argv[2]) == cugeo_geometry_cuda_fixture::Kind::proximity) {
                std::cout << proximity_fixture::fixture(argv[3]).size() << '\n';
                return 0;
            }
            std::ifstream input(argv[3], std::ios::binary);
            cugeo_geometry_cuda_fixture::read_header(input, kind(argv[2]));
            std::uint64_t rows{};
            input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
            if (!input || rows == 0 || rows > 100000) throw std::runtime_error("fixture rows outside bounds");
            std::cout << rows << '\n';
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--write-empty") {
            const auto& definition = cugeo_geometry_cuda_fixture::schemas[static_cast<std::size_t>(kind(argv[2]))];
            std::ofstream output(argv[3], std::ios::binary);
            output.write(definition.magic.data(), definition.magic.size());
            output.write(reinterpret_cast<const char*>(definition.identity.data()), definition.identity.size());
            const std::uint64_t rows = 0;
            output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            output.close();
            if (!output) throw std::runtime_error("cannot write empty fixture control");
            return 0;
        }
        if (argc != 1) throw std::runtime_error("unexpected fixture identity arguments");
        for (std::size_t i = 0; i < 3; ++i) {
            const auto type = static_cast<cugeo_geometry_cuda_fixture::Kind>(i);
            const auto& definition = cugeo_geometry_cuda_fixture::schemas[i];
            std::string bytes(definition.magic.data(), definition.magic.size());
            bytes.append(reinterpret_cast<const char*>(definition.identity.data()), definition.identity.size());
            check(bytes, type, 40);
            rejected(bytes.substr(0, 8), type);
            auto changed = bytes;
            changed[8] ^= 1;
            rejected(changed, type);
            changed[0] ^= 1;
            rejected(changed, type);
            rejected(bytes, static_cast<cugeo_geometry_cuda_fixture::Kind>((i + 1) % 3));
        }
        if (cugeo_geometry_cuda_fixture::frozen_count == 0) throw std::runtime_error("no frozen fixtures compared");
        for (std::size_t i = 0; i < cugeo_geometry_cuda_fixture::frozen_count; ++i) {
            const auto& record = cugeo_geometry_cuda_fixture::frozen[i];
            std::string bytes(record.bytes, record.size);
            check(bytes, record.kind, 8);
            for (std::size_t kind = 0; kind < 3; ++kind) {
                const auto other = static_cast<cugeo_geometry_cuda_fixture::Kind>(kind);
                if (other != record.kind) rejected(bytes, other);
            }
            rejected(bytes.substr(0, bytes.size() - 1), record.kind);
            rejected(bytes + '\0', record.kind);
            bytes.back() ^= 1;
            rejected(bytes, record.kind);
        }
        std::cout << "current schema controls and " << cugeo_geometry_cuda_fixture::frozen_count << " exact frozen fixtures passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
