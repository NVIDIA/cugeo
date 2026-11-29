// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/hilbert_code.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace hilbert = cugeo_geometry_cuda::geometry::hilbert_code;

namespace {

uint64_t checks = 0;

void expect(bool value, const char* message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Cell {
    int64_t x, y;
};

// Geometric model of the curve, sharing nothing with the encoder: the curve
// over a square with corner `origin` and edge vectors `a` (the direction it
// travels from its first to its last cell) and `b` is the curve over the
// lower-left quarter with a and b exchanged, then the two upper quarters
// with the same frame, then the lower-right quarter with both vectors
// negated and exchanged. Halving is exact on the doubled-cell lattice.
void model(int64_t ox, int64_t oy, int64_t ax, int64_t ay, int64_t bx,
           int64_t by, uint32_t order, std::vector<Cell>& out) {
    if (!order) {
        out.push_back({(2 * ox + ax + bx) / 4, (2 * oy + ay + by) / 4});
        return;
    }
    const int64_t hax = ax / 2, hay = ay / 2, hbx = bx / 2, hby = by / 2;
    model(ox, oy, hbx, hby, hax, hay, order - 1, out);
    model(ox + hbx, oy + hby, hax, hay, hbx, hby, order - 1, out);
    model(ox + hax + hbx, oy + hay + hby, hax, hay, hbx, hby, order - 1, out);
    model(ox + ax + hbx, oy + ay + hby, -hbx, -hby, -hax, -hay, order - 1, out);
}

// Cells of the 2^order grid in curve order. The model works in doubled
// coordinates so that every centre is an integer.
std::vector<Cell> curve(uint32_t order) {
    const int64_t side = int64_t{2} << order;
    std::vector<Cell> cells;
    cells.reserve(size_t{1} << (2 * order));
    model(0, 0, side, 0, 0, side, order, cells);
    return cells;
}

__global__ void encode_grid(uint32_t order, uint64_t* index) {
    const uint64_t side = uint64_t{1} << order;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < side * side; i += uint64_t(gridDim.x) * blockDim.x)
        index[i] = hilbert::encode(uint32_t(i % side), uint32_t(i / side), order);
}

__global__ void encode_points(const uint32_t* x, const uint32_t* y, uint64_t n,
                              uint64_t* index) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x)
        index[i] = hilbert::encode(x[i], y[i], 32);
}

void grids() {
    uint64_t* device = nullptr;
    check(cudaMalloc(&device, (uint64_t{1} << 20) * sizeof(uint64_t)));
    for (uint32_t order = 1; order <= 10; ++order) {
        const uint64_t side = uint64_t{1} << order, cells = side * side;
        const auto expected = curve(order);
        expect(expected.size() == cells, "model does not cover the grid");
        expect(expected.front().x == 0 && expected.front().y == 0 &&
                   expected.back().x == int64_t(side - 1) && expected.back().y == 0,
               "model starts or ends at the wrong cell");
        encode_grid<<<256, 256>>>(order, device);
        check(cudaGetLastError());
        std::vector<uint64_t> index(cells);
        check(cudaMemcpy(index.data(), device, cells * sizeof(uint64_t),
                         cudaMemcpyDeviceToHost));
        std::vector<int64_t> cell_of(cells, -1);
        for (uint64_t i = 0; i < cells; ++i) {
            expect(index[i] < cells, "index outside [0, 4^order)");
            expect(cell_of[index[i]] < 0, "two cells share an index");
            cell_of[index[i]] = int64_t(i);
            expect(index[i] == hilbert::encode(uint32_t(i % side), uint32_t(i / side), order),
                   "host and device encoders differ");
        }
        for (uint64_t d = 0; d < cells; ++d) {
            const auto& cell = expected[d];
            expect(cell.x >= 0 && cell.y >= 0 && uint64_t(cell.x) < side && uint64_t(cell.y) < side,
                   "model cell outside the grid");
            expect(index[uint64_t(cell.y) * side + uint64_t(cell.x)] == d,
                   "encoder differs from the curve model");
            if (d) {
                const auto at = uint64_t(cell_of[d]), before = uint64_t(cell_of[d - 1]);
                const int64_t dx = int64_t(at % side) - int64_t(before % side);
                const int64_t dy = int64_t(at / side) - int64_t(before / side);
                expect(dx * dx + dy * dy == 1, "consecutive indices are not edge-adjacent cells");
            }
        }
    }
    check(cudaFree(device));
}

// At order 32, the leading 2k bits are the order-k index of the leading k
// bits of each coordinate, so every aligned square is one run of indices.
void prefixes() {
    std::mt19937_64 random(1685);
    const uint64_t n = 1 << 16;
    std::vector<uint32_t> x(n), y(n);
    for (uint64_t i = 0; i < n; ++i) {
        x[i] = uint32_t(random());
        y[i] = uint32_t(random());
    }
    x[0] = UINT32_MAX; y[0] = 0;
    x[1] = UINT32_MAX - 1; y[1] = 0;
    x[2] = 0; y[2] = 0;
    uint32_t *dx = nullptr, *dy = nullptr;
    uint64_t* dindex = nullptr;
    check(cudaMalloc(&dx, n * 4));
    check(cudaMalloc(&dy, n * 4));
    check(cudaMalloc(&dindex, n * 8));
    check(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dy, y.data(), n * 4, cudaMemcpyHostToDevice));
    encode_points<<<64, 256>>>(dx, dy, n, dindex);
    check(cudaGetLastError());
    std::vector<uint64_t> index(n);
    check(cudaMemcpy(index.data(), dindex, n * 8, cudaMemcpyDeviceToHost));
    check(cudaFree(dx));
    check(cudaFree(dy));
    check(cudaFree(dindex));
    expect(index[0] == UINT64_MAX, "the last cell of order 32 is not 4^32 - 1");
    expect(index[1] != UINT64_MAX && index[2] == 0, "order-32 end cells changed");
    for (uint64_t i = 0; i < n; ++i) {
        expect(index[i] == hilbert::encode(x[i], y[i], 32), "host and device order-32 encoders differ");
        for (uint32_t k = 1; k < 32; ++k) {
            expect(index[i] >> (64 - 2 * k) == hilbert::encode(x[i] >> (32 - k), y[i] >> (32 - k), k),
                   "order-32 prefix is not the coarser index");
            expect(hilbert::encode(x[i], y[i], k) ==
                       hilbert::encode(x[i] & ((1u << k) - 1), y[i] & ((1u << k) - 1), k),
                   "bits above the order changed the index");
        }
    }
}

}  // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        grids();
        prefixes();
        std::cout << "{\"passed\":true,\"grids\":\"2x2..1024x1024\",\"assertions\":" << checks << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
