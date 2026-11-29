// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "context_core.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"

#include <cassert>
#include <cstring>
#include <memory_resource>

int main() {
  using namespace cugeo::geometry::cudf::detail;
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  auto* context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(*context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  auto* program = copy_program(context, fixture.descriptor, preflight,
                               std::pmr::get_default_resource());
  auto original = program->info().normalized_record_digest;
  assert(program->descriptor().fields != fixture.fields.data());
  assert(program->descriptor().references != fixture.references.data());
  assert(program->descriptor().fields[0].name.data != fixture.fields[0].name.data);
  assert(program->descriptor().operations[0].semantic_name.data !=
         fixture.operations[0].semantic_name.data);
  assert(program->descriptor().semantics[1].text0.data != fixture.semantics[1].text0.data);
  assert(program->descriptor().semantics[22].text1.data != fixture.semantics[22].text1.data);
  fixture.contract.fill('x');
  fixture.seal.fill('y');
  fixture.source.fill('z');
  fixture.row_domain.fill('z');
  fixture.field_name.fill('z');
  fixture.parameter_name.fill('z');
  fixture.call_name.fill('z');
  fixture.call_detail.fill('z');
  fixture.semantics.fill({});
  fixture.stages.fill({});
  fixture.boundaries.fill({});
  fixture.fields.fill({});
  fixture.operations.fill({});
  fixture.references.fill({});
  fixture.stage_inputs.fill(99);
  assert(std::memcmp(original.bytes, program->info().normalized_record_digest.bytes, 32) == 0);
  assert(std::memcmp(original.bytes,
                     normalized_program_digest(program->descriptor()).bytes, 32) == 0);
  context->release();
  assert(program->info().program_identity.hi != 0 && program->info().program_identity.lo != 0);
  program->release();
}
