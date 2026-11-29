// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A shared library for tests/nanoarrow_binding_check_cases.cmake whose only
// undefined functions are C++ ones whose mangled names hold nanoarrow names:
// libcudf's from_arrow(ArrowSchema const*) and a function taking
// ArrowSchemaInit*, whose mangled name ends in that nanoarrow function name.
struct ArrowSchema;
struct ArrowSchemaInit;

namespace cudf {
int from_arrow(ArrowSchema const* schema);
}
int take(ArrowSchemaInit* value);

extern "C" int CugeoGeometryCudfArrowIpcDecoderInit(void* decoder) { return decoder != nullptr; }

int fixture_call() { return ::cudf::from_arrow(nullptr) + take(nullptr); }
