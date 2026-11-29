// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Public geometry export: validates the request, runs the provider export and
// wraps its device buffers in Arrow C Data / C Device structures. The
// provider result that owns the buffers is a private cugeo_geometry_cuda_result: every
// ArrowArray node holds one reference, so the storage (and, through the
// resource, the context) lives until the last node is released.
#include "wkb_private.hpp"
#include <string>

namespace {
struct SchemaPrivate {
    std::string format, name, metadata;
    std::vector<ArrowSchema*> children;
};
void release_schema(ArrowSchema* schema) noexcept {
    if (!schema || !schema->release) return;
    auto* state = static_cast<SchemaPrivate*>(schema->private_data);
    for (auto* child : state->children) {
        if (child->release) child->release(child);
        delete child;
    }
    delete state;
    schema->release = nullptr;
}
struct ArrayPrivate {
    cugeo_geometry_cuda_result* owner = nullptr;
    const void* buffers[3] = {};
    std::vector<ArrowArray*> children;
    // A stream-ordered export's completion event, which the root's
    // sync_event points to; the owner result holds it.
    CUevent ready = nullptr;
};
void release_array(ArrowArray* array) noexcept {
    if (!array || !array->release) return;
    auto* state = static_cast<ArrayPrivate*>(array->private_data);
    for (auto* child : state->children) {
        if (child->release) child->release(child);
        delete child;
    }
    cugeo_geometry_cuda_result_release(state->owner);
    delete state;
    array->release = nullptr;
}
void destroy_schema(ArrowSchema* schema) noexcept { if (schema) { release_schema(schema); delete schema; } }
void destroy_array(ArrowArray* array) noexcept { if (array) { release_array(array); delete array; } }
using SchemaPtr = std::unique_ptr<ArrowSchema, void (*)(ArrowSchema*) noexcept>;
using ArrayPtr = std::unique_ptr<ArrowArray, void (*)(ArrowArray*) noexcept>;

SchemaPtr schema_node(const char* format, const char* name, int64_t flags, std::string metadata,
                      std::vector<SchemaPtr> children) {
    auto state = std::make_unique<SchemaPrivate>();
    state->format = format; state->name = name; state->metadata = std::move(metadata);
    state->children.reserve(children.size());
    SchemaPtr node(new ArrowSchema{}, destroy_schema);
    for (auto& child : children) state->children.push_back(child.release());
    node->format = state->format.c_str(); node->name = state->name.c_str();
    node->metadata = state->metadata.empty() ? nullptr : state->metadata.data();
    node->flags = flags; node->n_children = int64_t(state->children.size());
    node->children = state->children.empty() ? nullptr : state->children.data();
    node->dictionary = nullptr; node->private_data = state.release(); node->release = release_schema;
    return node;
}
ArrayPtr array_node(cugeo_geometry_cuda_result* owner, int64_t length, int64_t null_count,
                    std::initializer_list<const void*> buffers, std::vector<ArrayPtr> children) {
    auto state = std::make_unique<ArrayPrivate>();
    state->children.reserve(children.size());
    ArrayPtr node(new ArrowArray{}, destroy_array);
    unsigned count = 0;
    for (const void* buffer : buffers) state->buffers[count++] = buffer;
    for (auto& child : children) state->children.push_back(child.release());
    node->length = length; node->null_count = null_count; node->offset = 0;
    node->n_buffers = count; node->buffers = state->buffers;
    node->n_children = int64_t(state->children.size());
    node->children = state->children.empty() ? nullptr : state->children.data();
    node->dictionary = nullptr;
    cugeo_geometry_cuda_result_retain(owner); state->owner = owner;
    node->private_data = state.release(); node->release = release_array;
    return node;
}
// Arrow C metadata: int32 pair count, then length-prefixed keys and values.
std::string extension_metadata(const char* extension) {
    std::string blob;
    auto put = [&](const std::string& text) {
        const int32_t size = int32_t(text.size());
        blob.append(reinterpret_cast<const char*>(&size), 4); blob.append(text);
    };
    const int32_t pairs = 2;
    blob.append(reinterpret_cast<const char*>(&pairs), 4);
    put("ARROW:extension:name"); put(extension);
    put("ARROW:extension:metadata"); put("{}");
    return blob;
}
struct Assembled { SchemaPtr schema; ArrayPtr array; };

Assembled assemble(cugeo_geometry_cuda_result* owner, const cugeo_geometry_cuda_provider_geometry_export& v, uint32_t flags) {
    const auto rows = int64_t(v.rows), nulls = int64_t(v.null_count);
    const void* validity = v.validity;
    if (v.encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT) {
        auto schema = schema_node(v.offset_width == 8 ? "U" : "u", "wkt", ARROW_FLAG_NULLABLE, {}, {});
        auto array = array_node(owner, rows, nulls, {validity, v.offsets[0], v.payload}, {});
        return {std::move(schema), std::move(array)};
    }
    if (v.encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB || v.encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY) {
        const bool plain = (flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) != 0 ||
                           v.encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY;
        auto schema = schema_node(v.offset_width == 8 ? "Z" : "z",
                                  v.encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB ? "geometry" : "order_key",
                                  ARROW_FLAG_NULLABLE,
                                  plain ? std::string() : extension_metadata("geoarrow.wkb"), {});
        auto array = array_node(owner, rows, nulls, {validity, v.offsets[0], v.payload}, {});
        return {std::move(schema), std::move(array)};
    }
    if (v.encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX) {
        static const char* names[4] = {"xmin", "ymin", "xmax", "ymax"};
        std::vector<SchemaPtr> fields; std::vector<ArrayPtr> children;
        for (unsigned k = 0; k < 4; ++k) {
            fields.push_back(schema_node("g", names[k], ARROW_FLAG_NULLABLE, {}, {}));
            children.push_back(array_node(owner, rows, nulls, {validity, v.ordinates[k]}, {}));
        }
        return {schema_node("+s", "bbox", ARROW_FLAG_NULLABLE, {}, std::move(fields)),
                array_node(owner, rows, nulls, {validity}, std::move(children))};
    }
    static const char* extensions[7] = {"", "geoarrow.point", "geoarrow.linestring", "geoarrow.polygon",
                                        "geoarrow.multipoint", "geoarrow.multilinestring", "geoarrow.multipolygon"};
    static const char* level_names[7][3] = {{}, {}, {"vertices"}, {"rings", "vertices"}, {"points"},
                                            {"linestrings", "vertices"}, {"polygons", "rings", "vertices"}};
    static const char* ordinate_names[4] = {"x", "y", "z", "m"};
    const bool top_coordinates = v.depth == 0;
    // Coordinates: a struct of float64 children, the top level for Point.
    std::vector<SchemaPtr> fields; std::vector<ArrayPtr> children;
    for (uint32_t k = 0; k < v.ordinate_count; ++k) {
        const char* name = ordinate_names[k == 2 && v.dimension == CUGEO_GEOMETRY_CUDA_XYM ? 3 : k];
        fields.push_back(schema_node("g", name, 0, {}, {}));
        children.push_back(array_node(owner, int64_t(v.coordinates), 0, {nullptr, v.ordinates[k]}, {}));
    }
    const std::string top_metadata = extension_metadata(extensions[v.family]);
    SchemaPtr schema = schema_node("+s", top_coordinates ? "geometry" : level_names[v.family][v.depth - 1],
                                   top_coordinates ? ARROW_FLAG_NULLABLE : 0,
                                   top_coordinates ? top_metadata : std::string(), std::move(fields));
    ArrayPtr array = array_node(owner, top_coordinates ? rows : int64_t(v.coordinates), top_coordinates ? nulls : 0,
                                {top_coordinates ? validity : nullptr}, std::move(children));
    // List levels, innermost first; level k's elements are lengths[k].
    for (uint32_t level = v.depth; level-- > 0;) {
        const bool top = level == 0;
        std::vector<SchemaPtr> field; field.push_back(std::move(schema));
        std::vector<ArrayPtr> child; child.push_back(std::move(array));
        schema = schema_node(v.offset_width == 8 ? "+L" : "+l", top ? "geometry" : level_names[v.family][level - 1],
                             top ? ARROW_FLAG_NULLABLE : 0, top ? top_metadata : std::string(), std::move(field));
        array = array_node(owner, int64_t(v.lengths[level]), top ? nulls : 0,
                           {top ? validity : nullptr, v.offsets[level]}, std::move(child));
    }
    return {std::move(schema), std::move(array)};
}
struct ResultReference {
    cugeo_geometry_cuda_result* value;
    ~ResultReference() { cugeo_geometry_cuda_result_release(value); }
};
}

static cugeo_geometry_cuda_status export_arrow_device(
    cugeo_geometry_cuda_context* c, void* resource, cugeo_geometry_cuda_geometry* source, const cugeo_geometry_cuda_cuda_geometry_export_desc* input,
    ArrowSchema* schema, ArrowDeviceArray* array, cugeo_geometry_cuda_geometry_export_info* info,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    // A failed export leaves released (never dangling) outputs.
    if (schema) schema->release = nullptr;
    if (array) array->array.release = nullptr;
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        descriptor(input); stats_init(stats);
        if (info) output_descriptor(info);
        require(schema && array, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "missing ArrowSchema or ArrowDeviceArray output");
        require(input->encoding >= CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB && input->encoding <= CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown geometry export encoding");
        require(!(input->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS |
                                           CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN)),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown geometry export flags");
        require(!(input->flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) || input->encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "EWKB requires the WKB encoding");
        require(!(input->flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT) || input->encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "EWKT requires the WKT encoding");
        require(input->decimal_digits == 0 || input->encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "decimal digits require the WKT encoding");
        require(!(input->flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN) || input->encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "big-endian output requires the WKB encoding");
        require(!(input->effective_srids || input->effective_srids_bytes) ||
                    (input->encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB &&
                     (input->flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB)),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "effective SRIDs require EWKB export");
        const uint32_t declared_family = input->geometry_type % 1000, declared_dimension = input->geometry_type / 1000;
        require(input->geometry_type == 0 ||
                    (declared_family >= 1 && declared_family <= 6 && declared_dimension <= CUGEO_GEOMETRY_CUDA_XYZM),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown declared geometry type");
        require(input->geometry_type == 0 || input->encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a declared geometry type requires the GEOARROW encoding");
        require(c->provider->geometry_export_arrow, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION, "provider geometry export unavailable");
        ResultReference result{new cugeo_geometry_cuda_result(c)};
        cugeo_geometry_cuda_provider_geometry_export view{};
        cugeo_geometry_cuda_geometry_export_info value = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
        cugeo_geometry_cuda_stats s = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status; int32_t ordinal = -1;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status = c->provider->geometry_export_arrow(c->state, resource, input, &result.value->state, &view,
                                                      &value, stats ? &s : nullptr, d);
          void* cuda_context = nullptr;
          if (!status) status = c->provider->context_identity(c->state, &cuda_context, &ordinal, d); }
        stats_copy(stats, s); if (status) return status;
        if (input->stream) { retain(source); result.value->source = source; }
        auto assembled = assemble(result.value, view, input->flags);
        auto* root = static_cast<ArrayPrivate*>(assembled.array->private_data);
        root->ready = static_cast<CUevent>(view.ready);
        // Move the root nodes into the caller's structures.
        *schema = *assembled.schema; assembled.schema->release = nullptr;
        ArrowDeviceArray device{};
        device.array = *assembled.array; assembled.array->release = nullptr;
        device.device_id = ordinal; device.device_type = ARROW_DEVICE_CUDA;
        device.sync_event = root->ready ? &root->ready : nullptr;
        *array = device;
        if (info) { const auto size = info->struct_size; *info = value; info->struct_size = size; }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_export_arrow_device(
    cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* geometry, const cugeo_geometry_cuda_cuda_geometry_export_desc* input,
    ArrowSchema* schema, ArrowDeviceArray* array, cugeo_geometry_cuda_geometry_export_info* info,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) {
    if (schema) schema->release=nullptr;
    if (array) array->array.release=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        same_owner(c,static_cast<Resource*>(geometry)); descriptor(input);
        if (!input->stream) not_pending(geometry);
        return export_arrow_device(c,geometry->state,geometry,input,schema,array,info,stats,d);
    });
}
cugeo_geometry_cuda_status cugeo_geometry_cuda::private_wkb::Geometry::export_arrow(CUstream producer,uint64_t first,uint64_t count,
    ArrowSchema* schema,ArrowDeviceArray* array,cugeo_geometry_cuda_geometry_export_info* info,
    cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) const {
    if (schema) schema->release=nullptr;
    if (array) array->array.release=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        auto* c=owner();
        const auto status=cuda_cpp::guarded(d,[&] {
            std::lock_guard<std::mutex> lock(c->mutex);
            auto* context=static_cast<cuda_cpp::Context*>(c->state);
            cuda_cpp::Scope scope(context); cuda_cpp::stream_owner(context,producer);
            cuda_cpp::Event ready;
            cuda_cpp::driver(cuEventRecord(ready.value,producer));
            cuda_cpp::driver(cuStreamWaitEvent(static_cast<CUstream>(context->stream),ready.value,0));
        });
        if (status) return status;
        cugeo_geometry_cuda_cuda_geometry_export_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
        input.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB; input.first_row=first; input.row_count=count;
        input.flags=(value_->identity.srid || value_->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE)
            ? uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) : 0u;
        return export_arrow_device(c,value_.get(),nullptr,&input,schema,array,info,stats,d);
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_stream_failure_status(uint64_t failure, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        return select_provider(CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT)->stream_failure_status(failure, d);
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_export_relate_arrow_device(
    cugeo_geometry_cuda_result* result, CUstream consumer, ArrowSchema* schema,
    ArrowDeviceArray* array, cugeo_geometry_cuda_diagnostic* d) {
    if (schema) schema->release=nullptr;
    if (array) array->array.release=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(result && schema && array,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing relation Arrow output");
        cugeo_geometry_cuda_cuda_result_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(result);
        {
            std::lock_guard<std::mutex> lock(result->owner->mutex);
            const auto borrowed=lease->borrow([&](void** state) {
                return result->provider->result_borrow(result->owner->state,result->state,consumer,&view,state,d);
            });
            if (borrowed) return borrowed;
            const auto released=result->provider->lease_release(result->owner->state,lease->state,d);
            if (released) { lease->retire_unpublished(); return released; }
            lease->state=nullptr;
        }
        require(view.kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"Arrow relation export requires relation cells");
        auto field=schema_node("w:9","",ARROW_FLAG_NULLABLE,{},{});
        auto data=array_node(result,int64_t(view.length),-1,{view.validity_bitmap,view.values},{});
        *schema=*field; field->release=nullptr;
        ArrowDeviceArray device{};
        device.array=*data; data->release=nullptr;
        device.device_id=view.device_ordinal; device.device_type=ARROW_DEVICE_CUDA;
        *array=device; return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
