// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "osm_pbf_inflate.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/wait.h>

namespace {
// Python zlib independently validates generated streams and supplies full bytes.
constexpr char generator[] = R"PY(command -v uv >/dev/null 2>&1 || exit 77
uv run --no-project python - <<'PY'
import random, zlib
rng = random.Random(2791)
cases = []
def add(name, wire, expected, size=None, facts=0):
    cases.append((name, wire, expected, len(expected) if size is None and expected is not None else size, facts))
def encode(data, level=6, strategy=zlib.Z_DEFAULT_STRATEGY):
    c = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strategy)
    return c.compress(data) + c.flush()
def oracle(wire):
    try:
        d = zlib.decompressobj()
        out = d.decompress(wire, 131073)
        return out if d.eof and not d.unconsumed_tail else None
    except zlib.error:
        return None
class Bits:
    def __init__(self): self.bits = []
    def put(self, value, n): self.bits.extend((value >> i) & 1 for i in range(n))
    def code(self, value, n): self.bits.extend((value >> i) & 1 for i in reversed(range(n)))
    def wire(self, data=b''):
        b = self.bits + [0] * (-len(self.bits) % 8)
        return b'\x78\x01' + bytes(sum(b[i+j] << j for j in range(8)) for i in range(0, len(b), 8)) + zlib.adler32(data).to_bytes(4, 'big')
def fixed(b, symbol):
    if symbol < 144: b.code(symbol + 48, 8)
    elif symbol < 256: b.code(symbol - 144 + 400, 9)
    elif symbol < 280: b.code(symbol - 256, 7)
    else: b.code(symbol - 280 + 192, 8)
def invalid(name, wire, size):
    assert oracle(wire) is None, name
    add(name, wire, None, size)
for name, data, level, strategy in [
    ('stored', bytes(range(256)) * 3, 0, 0),
    ('fixed-overlap', b'ab' * 1200, 6, zlib.Z_FIXED),
    ('dynamic', b'bounded blob payload ' * 2000, 6, 0),
    ('empty', b'', 6, 0), ('stored-empty', b'', 0, 0)]:
    wire = encode(data, level, strategy)
    assert oracle(wire) == data
    if name == 'dynamic': assert (wire[2] >> 1) & 3 == 2
    add(name, wire, data)
data = b'first block' * 50 + b'second block' * 70
c = zlib.compressobj()
wire = c.compress(b'first block' * 50) + c.flush(zlib.Z_SYNC_FLUSH)
wire += c.compress(b'second block' * 70) + c.flush()
assert oracle(wire) == data
add('multiblock', wire, data)
# Canonical code-length tree: 0 -> 0, 1 -> 10, 2 -> 11.
def dynamic(lengths, nd=1, cl=None):
    b = Bits(); b.put(5, 3); b.put(len(lengths)-nd-257, 5); b.put(nd-1, 5); b.put(14, 4)
    order = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1]
    cl = cl or {0:1, 1:2, 2:2}
    for i in order[:18]: b.put(cl.get(i, 0), 3)
    for length in lengths: b.code({0:0, 1:2, 2:3}[length], 1 if length == 0 else 2)
    return b
lengths = [0]*258; lengths[256] = 1
b = dynamic(lengths); b.code(0, 1)
assert oracle(b.wire()) == b''
add('single-eob-empty-distance', b.wire(), b'')
lengths = [0]*259; lengths[65] = 1; lengths[256] = lengths[257] = 2; lengths[258] = 1
b = dynamic(lengths); b.code(0,1); b.code(3,2); b.code(0,1); b.code(2,2)
assert oracle(b.wire(b'AAAA')) == b'AAAA'
add('single-distance-overlap', b.wire(b'AAAA'), b'AAAA')
lengths[258] = 0
b = dynamic(lengths); b.code(0,1); b.code(3,2); b.code(0,1)
invalid('empty-distance-used', b.wire(), 4)
# A repeat crosses from the literal tree into the distance tree.
b = Bits(); b.put(5,3); b.put(0,5); b.put(3,5); b.put(14,4)
cl = {18:1, 1:2, 16:2}
for i in [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1]: b.put(cl.get(i,0),3)
b.code(0,1); b.put(127,7); b.code(0,1); b.put(107,7)
b.code(2,2); b.code(3,2); b.put(1,2); b.code(0,1)
# Four one-bit distance codes oversubscribe the distance alphabet.
invalid('repeat-crossing-oversubscribed', b.wire(), 0)
# A stored block provides the full 32 KiB history to a final fixed block.
data = rng.randbytes(32768)
b = Bits(); b.put(0,3); b.put(0,5); b.put(len(data),16); b.put(65535-len(data),16)
for x in data: b.put(x,8)
b.put(3,3); fixed(b,285); b.code(29,5); b.put(8191,13); fixed(b,256)
full = data + data[:258]
assert oracle(b.wire(full)) == full
add('maximum-distance-cross-block',b.wire(full),full)
# Nonzero padding is ignored at a stored-block boundary and after final EOB.
b = Bits(); b.put(1,3); b.put(31,5); b.put(0,16); b.put(65535,16)
assert oracle(b.wire()) == b''
add('stored-padding',b.wire(),b'')
b = Bits(); b.put(3,3); fixed(b,256); b.put(63,6)
assert oracle(b.wire()) == b''
add('fixed-padding',b.wire(),b'')
# Code 16 repeats a zero across the literal/distance tree boundary.
b = Bits(); b.put(5,3); b.put(2,5); b.put(1,5); b.put(14,4)
cl = {0:2, 1:2, 16:2, 18:2}
for i in [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1]: b.put(cl.get(i,0),3)
b.code(3,2); b.put(127,7); b.code(3,2); b.put(107,7)
b.code(1,2); b.code(0,2); b.code(2,2); b.put(0,2); b.code(0,1)
assert oracle(b.wire()) == b''
add('repeat-crossing-tree-boundary',b.wire(),b'')
# Invalid codes carry complete bodies and exact sizes, not unrelated size errors.
for symbol in (286,287):
    b = Bits(); b.put(3,3); fixed(b,65); fixed(b,symbol); b.code(0,5); fixed(b,256)
    invalid('reserved-length-'+str(symbol),b.wire(b'AAAA'),4)
for symbol in (30,31):
    b = Bits(); b.put(3,3); fixed(b,65); fixed(b,257); b.code(symbol,5); fixed(b,256)
    invalid('reserved-distance-'+str(symbol),b.wire(b'AAAA'),4)
    b = Bits(); b.put(3,3); fixed(b,65); fixed(b,257); b.code(symbol,5); b.put(0,14); fixed(b,256)
    invalid('reserved-distance-self-'+str(symbol),b.wire(b'A'+bytes([165])*3),4)
b = Bits(); b.put(3,3); fixed(b,257); b.code(0,5); fixed(b,256)
invalid('distance-before-output-exact',b.wire(bytes([165])*3),3)
for name, cl in [('oversubscribed-codes',[1,1,1,1]), ('incomplete-codes',[2,2,0,0]),
                 ('empty-codes',[0,0,0,0])]:
    b = Bits(); b.put(5,3); b.put(0,5); b.put(0,5); b.put(0,4)
    for x in cl: b.put(x,3)
    invalid(name,b.wire(),0)
for symbol in (0,1,16):
    b = Bits(); b.put(5,3); b.put(0,5); b.put(0,5); b.put(14,4)
    for i in [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1]: b.put(int(i==symbol),3)
    for _ in range(258): b.code(0,1)
    invalid('single-precode-'+str(symbol),b.wire(),0)
# Precode 0=00, 1=01, 16=10, 18=11 permits complete repeat counterexamples.
def repeat_header():
    b = Bits(); b.put(5,3); b.put(0,5); b.put(0,5); b.put(14,4)
    cl = {0:2, 1:2, 16:2, 18:2}
    for i in [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1]: b.put(cl.get(i,0),3)
    return b
b = repeat_header(); b.code(2,2); b.put(0,2)
b.code(3,2); b.put(127,7); b.code(3,2); b.put(104,7)
b.code(1,2); b.code(0,2); b.code(0,1)
invalid('repeat-without-previous',b.wire(),0)
b = repeat_header(); b.code(3,2); b.put(127,7); b.code(3,2); b.put(107,7)
b.code(1,2); b.code(2,2); b.put(0,2); b.code(0,1)
invalid('repeat-past-distance-alphabet',b.wire(),0)
lengths = [0]*259; lengths[65] = lengths[256] = lengths[257] = 1
b = dynamic(lengths); b.code(0,1); b.code(1,1)
invalid('oversubscribed-one-bit-literals',b.wire(b'A'),1)
lengths = [0]*288; lengths[256] = 1
b = dynamic(lengths); b.code(0,1)
invalid('hlit-287',b.wire(),0)
# RFC 1951 sections 3.2.7/3.3 allow unused reserved distance alphabet entries.
for nd in (30,31,32):
    lengths = [0]*(257+nd); lengths[65] = lengths[256] = lengths[257] = 1
    b = dynamic(lengths,nd); b.code(0,1); b.code(1,1)
    if nd == 30: assert oracle(b.wire(b'A')) == b'A'
    else: assert oracle(b.wire(b'A')) is None
    add('distance-alphabet-'+str(nd),b.wire(b'A'),b'A')
lengths = [0]*258; lengths[256] = 1; lengths[257] = 2
b = dynamic(lengths); b.code(0,1)
invalid('incomplete-distances',b.wire(),0)
lengths = [0]*258; lengths[0] = lengths[256] = 2
b = dynamic(lengths); b.code(1,2)
invalid('incomplete-literal-eob',b.wire(),0)
for name, lengths in [('missing-eob', [1]+[0]*257),
                       ('incomplete-literals', [2]+[0]*255+[2,0]),
                       ('oversubscribed-literals',[1,1]+[0]*254+[1,0])]:
    invalid(name,dynamic(lengths).wire(),0)
add('null-empty-output', encode(b''), b'', facts=2)
add('null-nonempty-output', encode(b'x'), None, 1, facts=2)
add('null-input', encode(b''), None, 0, facts=1)
base = list(cases[:6])
for name, wire, data, _, _ in base:
    for cut in sorted(set(range(min(12,len(wire)))) | {len(wire)//2} | set(range(max(0,len(wire)-7),len(wire)))):
        invalid(name+'-truncated-'+str(cut),wire[:cut],len(data))
    for trailing in (b'\0', encode(b'ignored stream'), b'\xff'*17):
        assert oracle(wire+trailing) == data
        add(name+'-trailing-'+str(len(trailing)),wire+trailing,data)
    bad = wire[:-1]+bytes([wire[-1]^1])+wire
    invalid(name+'-first-checksum',bad,len(data))
    invalid(name+'-checksum',wire[:-1]+bytes([wire[-1]^1]),len(data))
    add(name+'-too-large',wire,None,len(data)+1)
    if data: add(name+'-too-small',wire,None,len(data)-1)
wire = encode(b'X',0)
bad = bytearray(wire); bad[5] ^= 1
invalid('stored-bad-complement',bad,1)
lengths = [0]*258; lengths[256] = 1
b = dynamic(lengths); b.bits[:3] = [1,1,1]; b.code(0,1)
invalid('reserved-block',b.wire(),0)
wire = encode(b'x',strategy=zlib.Z_FIXED)
add('literal-past-size',encode(b'xy',strategy=zlib.Z_FIXED),None,1)
add('copy-past-size',encode(b'A'*260,strategy=zlib.Z_FIXED),None,259)
def header(wire, cmf, flg=0):
    return bytes([cmf,flg+(-(cmf*256+flg)%31)])+wire[2:]
invalid('fdict-valid-body',header(wire,0x78,32),1)
invalid('cinfo-8-valid-body',header(wire,0x88),1)
invalid('method-valid-body',header(wire,0x79),1)
invalid('fcheck-valid-body',wire[:1]+bytes([wire[1]^1])+wire[2:],1)
# The reference accepts a distance of 301 despite an announced 256-byte window.
data = rng.randbytes(301)
b = Bits(); b.put(3,3)
for x in data: fixed(b,x)
fixed(b,257); b.code(16,5); b.put(44,7); fixed(b,256)
wire = header(b.wire(data+data[:3]),8)
assert oracle(wire) == data+data[:3]
add('small-announced-window',wire,data+data[:3])
for i in range(24):
    data = rng.randbytes(rng.randrange(0,1500)) if i%2 else bytes(rng.randrange(8) for _ in range(4000))
    wire = encode(data, i%10, zlib.Z_FIXED if i%3==0 else 0)
    assert oracle(wire) == data
    add('random-valid-'+str(i),wire,data)
for i in range(96):
    wire = bytearray(base[i%len(base)][1])
    at = rng.randrange(len(wire)); wire[at] ^= 1 << rng.randrange(8)
    out = oracle(wire)
    add('mutation-'+str(i),wire,out,len(out) if out is not None else 4096)
for name, wire, expected, size, facts in cases:
    print(name, int(expected is not None), size, facts, wire.hex() or '-', (expected.hex() or '-') if expected is not None else '-')
PY
)PY";

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Buffer {
  void* data{};
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes ? bytes : 1)); }
  ~Buffer() { if (data) cudaFree(data); }
  Buffer(Buffer const&) = delete;
  Buffer& operator=(Buffer const&) = delete;
};
struct Case {
  std::uint8_t const* input;
  std::size_t input_size;
  std::uint8_t* output;
  std::size_t output_size;
};
using cugeo::geometry::cudf::osm_pbf::InflateStatus;
__global__ void decode(Case const* cases, InflateStatus* results, std::size_t count) {
  auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    auto c = cases[i];
    results[i] = cugeo::geometry::cudf::osm_pbf::inflate_zlib(c.input, c.input_size, c.output, c.output_size);
  }
}
std::vector<std::uint8_t> unhex(std::string const& hex) {
  std::vector<std::uint8_t> result;
  if (hex == "-") return result;
  if (hex.size() % 2) throw std::runtime_error("odd hex input");
  for (std::size_t i = 0; i < hex.size(); i += 2)
    result.push_back(static_cast<std::uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
  return result;
}
}

int main() {
  try {
    auto* pipe = popen(generator, "r");
    if (!pipe) throw std::runtime_error("cannot start Python zlib generator");
    std::string generated;
    for (int c; (c = fgetc(pipe)) != EOF;) generated.push_back(static_cast<char>(c));
    auto generated_status = pclose(pipe);
    if (WIFEXITED(generated_status) && WEXITSTATUS(generated_status) == 77) {
      std::cerr << "SKIP uv unavailable for Python zlib generator\n"; return 77;
    }
    if (generated_status != 0) throw std::runtime_error("Python zlib generator failed");
    struct HostCase { std::string name; bool valid; std::size_t size; unsigned facts; std::vector<std::uint8_t> wire, bytes; };
    std::vector<HostCase> host;
    std::istringstream lines(generated);
    for (std::string name, wire, bytes; lines >> name;) {
      int valid; std::size_t size; unsigned facts;
      if (!(lines >> valid >> size >> facts >> wire >> bytes)) throw std::runtime_error("invalid generated case");
      host.push_back({name, valid != 0, size, facts, unhex(wire), unhex(bytes)});
    }
    if (host.empty()) throw std::runtime_error("generator produced no cases");
    std::vector<Case> cases;
    std::vector<std::unique_ptr<Buffer>> allocations;
    // Separate input allocations let memcheck detect a read beyond any truncated span.
    for (auto const& c : host) {
      allocations.push_back(std::make_unique<Buffer>(c.wire.size()));
      auto* input = allocations.back().get();
      allocations.push_back(std::make_unique<Buffer>(c.size + 32));
      auto* output = allocations.back().get();
      if (!c.wire.empty()) check(cudaMemcpy(input->data, c.wire.data(), c.wire.size(), cudaMemcpyHostToDevice));
      check(cudaMemset(output->data, 0xa5, c.size + 32));
      cases.push_back({static_cast<std::uint8_t*>(input->data), c.wire.size(),
                       (c.facts & 2) ? nullptr : static_cast<std::uint8_t*>(output->data), c.size});
      if (c.facts & 1) cases.back().input = nullptr;
    }
    Buffer descriptors(cases.size() * sizeof(Case)), statuses(cases.size() * sizeof(InflateStatus));
    check(cudaMemcpy(descriptors.data, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice));
    decode<<<(cases.size() + 31) / 32, 32>>>(static_cast<Case*>(descriptors.data),
                                           static_cast<InflateStatus*>(statuses.data), cases.size());
    check(cudaGetLastError());
    std::vector<InflateStatus> results(cases.size());
    check(cudaMemcpy(results.data(), statuses.data, results.size() * sizeof(InflateStatus), cudaMemcpyDeviceToHost));
    std::size_t valid = 0;
    for (std::size_t i = 0; i < host.size(); ++i) {
      auto const& c = host[i];
      auto expected = c.valid ? InflateStatus::success : InflateStatus::invalid_data;
      if (results[i] != expected) throw std::runtime_error(c.name + ": wrong status");
      std::vector<std::uint8_t> output(c.size + 32);
      check(cudaMemcpy(output.data(), allocations[2 * i + 1]->data, output.size(), cudaMemcpyDeviceToHost));
      for (std::size_t j = 0; j < output.size(); ++j) {
        if (j >= c.size && output[j] != 0xa5)
          throw std::runtime_error(c.name + ": output sentinel overwritten");
        if (c.valid && j < c.size && output[j] != c.bytes.at(j))
          throw std::runtime_error(c.name + ": output byte mismatch");
      }
      valid += c.valid;
    }
    std::cout << "PASS " << host.size() << " streams (" << valid << " valid, "
              << host.size() - valid << " invalid), full bytes and output sentinels\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
