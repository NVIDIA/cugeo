// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only consumer of public Arrow CUDA uint64 maps and SDK-owned geometry.
// Maps and readiness events remain borrowed through blocking gather; outputs
// own both gathered columns. WKB setup and final snapshots alone use the host.
#include <Python.h>
#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo_geometry_cuda_test_support/sdk.hpp>

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace {
using namespace cugeo::geometry::cuda;
using cugeo::geometry::cuda::test_support::Device;
PyObject* sdk_error;
std::atomic<uint64_t> context_releases{};
std::mutex retirement_mutex;
std::unordered_set<unsigned long long> retired_streams;
void retired(void*) { context_releases.fetch_add(1); }
constexpr const char* context_name = "geometry_maps.context";
constexpr const char* pair_name = "geometry_maps.pair";

void driver(CUresult status) {
    if (status != CUDA_SUCCESS) throw std::runtime_error("CUDA driver status " + std::to_string(status));
}
struct Current {
    CUcontext native{};
    int32_t ordinal{};
    explicit Current(cugeo_geometry_cuda_context* context) {
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &d), d);
        driver(cuCtxPushCurrent(native));
    }
    ~Current() { CUcontext popped{}; cuCtxPopCurrent(&popped); }
};

struct Pair {
    cugeo_geometry_cuda_context* context;
    CUstream stream{};
    std::array<geometry, 2> columns;
    explicit Pair(cugeo_geometry_cuda_context* value) : context(value) {
        Current current(context);
        driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        cugeo_geometry_cuda_context_retain(context);
    }
    ~Pair() noexcept {
        columns = {};
        try {
            Current current(context);
            cuStreamDestroy(stream);
        } catch (...) {}
        cugeo_geometry_cuda_context_release(context);
    }
};

void release_context(PyObject* capsule) {
    cugeo_geometry_cuda_context_release(static_cast<cugeo_geometry_cuda_context*>(PyCapsule_GetPointer(capsule, context_name)));
}
void release_pair(PyObject* capsule) {
    delete static_cast<Pair*>(PyCapsule_GetPointer(capsule, pair_name));
}

cugeo_geometry_cuda_geometry_identity identity(int32_t srid) {
    static std::atomic<uint64_t> serial{1};
    cugeo_geometry_cuda_geometry_identity value{};
    value.hi = serial.fetch_add(1);
    value.srid = srid;
    value.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    return value;
}

PyObject* failure() {
    try { throw; }
    catch (const cugeo::geometry::cuda::error& e) {
        PyObject* error = PyObject_CallFunction(sdk_error, "s", e.what());
        if (error) {
            PyObject* status = PyLong_FromUnsignedLong(e.status());
            if (status) { PyObject_SetAttrString(error, "status", status); Py_DECREF(status); }
            PyErr_SetObject(sdk_error, error);
            Py_DECREF(error);
        }
    }
    catch (const std::exception& e) { PyErr_SetString(PyExc_RuntimeError, e.what()); }
    return nullptr;
}

PyObject* make_context(PyObject*, PyObject*) {
    try {
        auto options = cugeo::geometry::cuda::test_support::options();
        options.owned_device_limit_release = retired;
        auto owner = create_context(options);
        PyObject* capsule = PyCapsule_New(owner.get(), context_name, release_context);
        if (capsule) owner.release();
        return capsule;
    } catch (...) { return failure(); }
}

geometry decode(cugeo_geometry_cuda_context* context, PyObject* rows, cugeo_geometry_cuda_geometry_kind kind, int32_t srid) {
    if (!PyList_Check(rows)) throw std::runtime_error("WKB setup requires a list");
    const auto n = PyList_Size(rows);
    std::vector<uint8_t> bytes, valid((n + 7) / 8);
    std::vector<int32_t> offsets{0};
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* row = PyList_GetItem(rows, i);
        if (row != Py_None) {
            if (!PyBytes_Check(row)) throw std::runtime_error("WKB setup requires bytes or None");
            auto first = reinterpret_cast<const uint8_t*>(PyBytes_AsString(row));
            bytes.insert(bytes.end(), first, first + PyBytes_Size(row));
            valid[i / 8] |= 1u << (i % 8);
        }
        offsets.push_back(static_cast<int32_t>(bytes.size()));
    }
    auto column = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
    column.kind = kind;
    column.rows = n;
    column.payload = bytes.data(); column.payload_bytes = bytes.size();
    column.offsets = offsets.data(); column.offsets_bytes = offsets.size() * sizeof(int32_t);
    column.validity = valid.data(); column.validity_bytes = valid.size();
    column.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    column.identity = identity(srid);
    auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* raw{};
    check(cugeo_geometry_cuda_geometry_decode_wkb_host(context, &column, &raw, nullptr, &d), d);
    return geometry(raw);
}

PyObject* import_wkb(PyObject*, PyObject* args) {
    PyObject *capsule, *points, *regions;
    int srid = 0;
    if (!PyArg_ParseTuple(args, "OOO|i", &capsule, &points, &regions, &srid)) return nullptr;
    auto context = static_cast<cugeo_geometry_cuda_context*>(PyCapsule_GetPointer(capsule, context_name));
    if (!context) return nullptr;
    try {
        auto pair = std::make_unique<Pair>(context);
        pair->columns[0] = decode(context, points, CUGEO_GEOMETRY_CUDA_POINT, 0);
        pair->columns[1] = decode(context, regions, CUGEO_GEOMETRY_CUDA_REGION, srid);
        PyObject* out = PyCapsule_New(pair.get(), pair_name, release_pair);
        if (out) pair.release();
        return out;
    } catch (...) { return failure(); }
}

PyObject* gather(PyObject*, PyObject* args) {
    PyObject *pair_capsule, *schema_capsule, *array_capsule;
    unsigned long long stream = 0;
    if (!PyArg_ParseTuple(args, "OOO|K", &pair_capsule, &schema_capsule, &array_capsule, &stream)) return nullptr;
    auto source = static_cast<Pair*>(PyCapsule_GetPointer(pair_capsule, pair_name));
    auto schema = static_cast<ArrowSchema*>(PyCapsule_GetPointer(schema_capsule, "arrow_schema"));
    auto array = static_cast<ArrowDeviceArray*>(PyCapsule_GetPointer(array_capsule, "arrow_device_array"));
    if (!source || !schema || !array) return nullptr;
    try {
        if (!schema->release || !array->array.release || !schema->format ||
            std::strcmp(schema->format, "L") || array->array.n_buffers != 2 ||
            array->array.n_children || array->array.null_count != 0 || array->array.offset < 0 ||
            array->array.length < 0 || array->device_type != ARROW_DEVICE_CUDA)
            throw std::runtime_error("expected an all-valid public Arrow CUDA uint64 column");
        Current current(source->context);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        if (array->device_id != current.ordinal) throw std::runtime_error("map device differs from SDK device");
        if (!stream) stream = reinterpret_cast<uintptr_t>(source->stream);
        if (array->sync_event) driver(cuStreamWaitEvent(reinterpret_cast<CUstream>(stream),
                                                       *static_cast<CUevent*>(array->sync_event), 0));
        auto selection = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
        selection.count = array->array.length;
        selection.rows = static_cast<const uint64_t*>(array->array.buffers[1]);
        if (selection.rows) selection.rows += array->array.offset;
        selection.rows_bytes = selection.count * sizeof(uint64_t);
        selection.cuda_context = current.native; selection.device_ordinal = current.ordinal;
        selection.producer_stream = reinterpret_cast<CUstream>(stream);
        auto output = std::make_unique<Pair>(source->context);
        for (size_t i = 0; i < source->columns.size(); ++i) {
            const auto info = [&] {
                auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
                check(cugeo_geometry_cuda_geometry_get_info(source->context, source->columns[i].get(), &info, &d), d);
                return info;
            }();
            selection.identity = identity(info.identity.srid);
            cugeo_geometry_cuda_geometry* raw{};
            auto handle = source->columns[i].get();
            auto stats = descriptor<cugeo_geometry_cuda_stats>();
            check(cugeo_geometry_cuda_geometry_gather_device(source->context, &handle, 1, &selection, &raw, &stats, &d), d);
            PySys_WriteStdout("GeometryMapGather column=%zu rows=%llu h2d=%llu d2h=%llu d2d=%llu scalar_reads=%llu\n",
                i, static_cast<unsigned long long>(selection.count),
                static_cast<unsigned long long>(stats.h2d_bytes), static_cast<unsigned long long>(stats.d2h_bytes),
                static_cast<unsigned long long>(stats.d2d_bytes), static_cast<unsigned long long>(stats.scalar_reads));
            output->columns[i].reset(raw);
        }
        PyObject* out = PyCapsule_New(output.get(), pair_name, release_pair);
        if (out) output.release();
        return out;
    } catch (...) { return failure(); }
}

template<class T> std::vector<T> download(const void* source, size_t count) {
    std::vector<T> out(count);
    if (count) driver(cuMemcpyDtoH(out.data(), reinterpret_cast<CUdeviceptr>(source), count * sizeof(T)));
    return out;
}

struct Export {
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    ~Export() {
        if (array.array.release) array.array.release(&array.array);
        if (schema.release) schema.release(&schema);
    }
};

PyObject* metadata(const ArrowSchema& schema) {
    PyObject* out = PyDict_New();
    const char* cursor = schema.metadata;
    if (!cursor) return out;
    auto word = [&] { int32_t n{}; std::memcpy(&n, cursor, 4); cursor += 4; return n; };
    const auto count = word();
    for (int32_t i = 0; i < count; ++i) {
        auto n = word(); PyObject* key = PyUnicode_FromStringAndSize(cursor, n); cursor += n;
        n = word(); PyObject* value = PyUnicode_FromStringAndSize(cursor, n); cursor += n;
        PyDict_SetItem(out, key, value); Py_DECREF(key); Py_DECREF(value);
    }
    return out;
}

PyObject* snapshot(PyObject*, PyObject* capsule) {
    auto pair = static_cast<Pair*>(PyCapsule_GetPointer(capsule, pair_name));
    if (!pair) return nullptr;
    try {
        Current current(pair->context);
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        PyObject* output = PyDict_New();
        if (!output) return nullptr;
        std::unique_ptr<PyObject, decltype(&Py_DecRef)> keep(output, Py_DecRef);
        for (size_t i = 0; i < 2; ++i) {
            auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
            check(cugeo_geometry_cuda_geometry_get_info(pair->context, pair->columns[i].get(), &info, &d), d);
            Export exported;
            auto spec = descriptor<cugeo_geometry_cuda_cuda_geometry_export_desc>();
            spec.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
            spec.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS;
            spec.row_count = info.rows;
            check(cugeo_geometry_cuda_geometry_export_arrow_device(pair->context, pair->columns[i].get(), &spec,
                  &exported.schema, &exported.array, nullptr, nullptr, &d), d);
            auto& a = exported.array.array;
            auto offsets = download<int32_t>(a.buffers[1], info.rows + 1);
            auto payload = download<char>(a.buffers[2], offsets.back());
            auto mask = download<uint8_t>(a.buffers[0], a.buffers[0] ? (info.rows + 7) / 8 : 0);
            PyObject* wkb = PyList_New(info.rows);
            for (size_t r = 0; r < info.rows; ++r) {
                PyObject* value = !mask.empty() && !(mask[r / 8] & (1u << (r % 8)))
                    ? Py_NewRef(Py_None) : PyBytes_FromStringAndSize(payload.data() + offsets[r], offsets[r + 1] - offsets[r]);
                PyList_SET_ITEM(wkb, r, value);
            }
            const char* key = i ? "footprint" : "sample";
            PyDict_SetItemString(output, key, wkb); Py_DECREF(wkb);
            PyObject* schema = Py_BuildValue("(ssi)", exported.schema.name, exported.schema.format, info.identity.srid);
            PyDict_SetItemString(output, i ? "footprint_schema" : "sample_schema", schema); Py_DECREF(schema);
            PyObject* md = metadata(exported.schema);
            PyDict_SetItemString(output, i ? "footprint_metadata" : "sample_metadata", md); Py_DECREF(md);
            Device values(info.rows * sizeof(double)), validity(info.rows);
            auto measure = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
            measure.measure = CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA;
            measure.values = values.pointer; measure.values_bytes = info.rows * sizeof(double);
            measure.valid = static_cast<uint8_t*>(validity.pointer); measure.valid_bytes = info.rows;
            measure.cuda_context = current.native; measure.device_ordinal = current.ordinal;
            measure.producer_stream = pair->stream;
            check(cugeo_geometry_cuda_geometry_measure_device(pair->context, pair->columns[i].get(), &measure, nullptr, &d), d);
            auto areas = download<double>(values.pointer, info.rows);
            auto valid = download<uint8_t>(validity.pointer, info.rows);
            PyObject* result = PyList_New(info.rows);
            for (size_t r = 0; r < info.rows; ++r)
                PyList_SET_ITEM(result, r, valid[r] ? PyFloat_FromDouble(areas[r]) : Py_NewRef(Py_None));
            PyDict_SetItemString(output, i ? "area" : "sample_area", result); Py_DECREF(result);
        }
        return keep.release();
    } catch (...) { return failure(); }
}

PyObject* predicate(PyObject*, PyObject* args) {
    PyObject* capsule; unsigned int operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    if (!PyArg_ParseTuple(args, "O|I", &capsule, &operation)) return nullptr;
    auto pair = static_cast<Pair*>(PyCapsule_GetPointer(capsule, pair_name));
    if (!pair) return nullptr;
    try {
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto info = descriptor<cugeo_geometry_cuda_geometry_info>();
        check(cugeo_geometry_cuda_geometry_get_info(pair->context, pair->columns[0].get(), &info, &d), d);
        auto request = descriptor<cugeo_geometry_cuda_pairing_request>();
        request.operation = operation; request.mode = CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED;
        request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION; request.pair_count = info.rows;
        cugeo_geometry_cuda_result* raw{};
        check(cugeo_geometry_cuda_evaluate_pairing(pair->context, pair->columns[0].get(), pair->columns[1].get(),
                                   &request, &raw, nullptr, &d), d);
        result owner(raw);
        std::vector<uint8_t> values(info.rows), validity(info.rows);
        check(cugeo_geometry_cuda_result_copy_booleans_host(owner.get(), values.data(), validity.data(), info.rows, &d), d);
        PyObject* out = PyList_New(info.rows);
        for (size_t r = 0; r < info.rows; ++r)
            PyList_SET_ITEM(out, r, validity[r] ? PyBool_FromLong(values[r]) : Py_NewRef(Py_None));
        return out;
    } catch (...) { return failure(); }
}

PyObject* memory(PyObject*, PyObject* capsule) {
    auto context = static_cast<cugeo_geometry_cuda_context*>(PyCapsule_GetPointer(capsule, context_name));
    if (!context) return nullptr;
    try { return PyLong_FromUnsignedLongLong(cugeo::geometry::cuda::test_support::memory(context).owned_device_bytes); }
    catch (...) { return failure(); }
}

PyObject* stream_id(PyObject*, PyObject* capsule) {
    auto pair = static_cast<Pair*>(PyCapsule_GetPointer(capsule, pair_name));
    if (!pair) return nullptr;
    try {
        Current current(pair->context);
        unsigned long long id{};
        driver(cuStreamGetId(pair->stream, &id));
        return PyLong_FromUnsignedLongLong(id);
    } catch (...) { return failure(); }
}

PyObject* stream_retired(PyObject*, PyObject* value) {
    auto id = PyLong_AsUnsignedLongLong(value);
    if (PyErr_Occurred()) return nullptr;
    std::lock_guard<std::mutex> lock(retirement_mutex);
    return PyBool_FromLong(retired_streams.count(id) != 0);
}

PyObject* readiness_status(PyObject*, PyObject* capsule) {
    auto array = static_cast<ArrowDeviceArray*>(PyCapsule_GetPointer(capsule, "arrow_device_array"));
    if (!array) return nullptr;
    if (!array->sync_event) { PyErr_SetString(PyExc_ValueError, "producer omitted readiness event"); return nullptr; }
    return PyLong_FromLong(cuEventQuery(*static_cast<CUevent*>(array->sync_event)));
}

PyObject* released_contexts(PyObject*, PyObject*) {
    return PyLong_FromUnsignedLongLong(context_releases.load());
}

PyMethodDef methods[] = {
    {"context", make_context, METH_NOARGS, nullptr},
    {"stream_id", stream_id, METH_O, nullptr},
    {"stream_retired", stream_retired, METH_O, nullptr},
    {"readiness_status", readiness_status, METH_O, nullptr},
    {"released_contexts", released_contexts, METH_NOARGS, nullptr},
    {"import_wkb", import_wkb, METH_VARARGS, nullptr},
    {"gather", gather, METH_VARARGS, nullptr},
    {"snapshot", snapshot, METH_O, nullptr},
    {"predicate", predicate, METH_VARARGS, nullptr},
    {"memory", memory, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_geometry_maps", nullptr, -1, methods};
}

extern "C" CUresult CUDAAPI __real_cuStreamDestroy_v2(CUstream);

// Observe successful driver retirement using a live stream's program-unique ID.
// cuStreamDestroy retires resources after queued work completes; these blocking
// SDK calls have completed that work. Never query a destroyed stream handle.
extern "C" CUresult CUDAAPI __wrap_cuStreamDestroy_v2(CUstream stream) {
    unsigned long long id{};
    const auto queried = cuStreamGetId(stream, &id);
    const auto status = __real_cuStreamDestroy_v2(stream);
    if (queried == CUDA_SUCCESS && status == CUDA_SUCCESS) {
        try {
            std::lock_guard<std::mutex> lock(retirement_mutex);
            retired_streams.insert(id);
        } catch (...) { return CUDA_ERROR_OUT_OF_MEMORY; }
    }
    return status;
}

PyMODINIT_FUNC PyInit__geometry_maps() {
    PyObject* out = PyModule_Create(&module);
    if (!out) return nullptr;
    sdk_error = PyErr_NewException("_geometry_maps.SdkError", PyExc_RuntimeError, nullptr);
    PyModule_AddObject(out, "SdkError", sdk_error);
    PyModule_AddIntConstant(out, "BAD_DESCRIPTOR", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    PyModule_AddIntConstant(out, "NOT_READY", CUDA_ERROR_NOT_READY);
    PyModule_AddObject(out, "NULL_ROW", PyLong_FromUnsignedLongLong(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW));
    PyModule_AddIntConstant(out, "CRS_MISMATCH", CUGEO_GEOMETRY_CUDA_CRS_MISMATCH);
    PyModule_AddIntConstant(out, "WITHIN", CUGEO_GEOMETRY_CUDA_WITHIN);
    return out;
}
