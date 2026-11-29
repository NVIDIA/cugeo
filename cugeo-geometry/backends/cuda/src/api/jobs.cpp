// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "proximity_internal.hpp"
struct cugeo_geometry_cuda_job {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    const cugeo_geometry_cuda_provider_table* provider;
    cugeo_geometry_cuda_geometry* points=nullptr;
    cugeo_geometry_cuda_geometry* regions=nullptr;
    cugeo_geometry_cuda_index* index=nullptr;
    cugeo_geometry_cuda_result* result=nullptr;
    void* cancel=nullptr;
    cugeo_geometry_cuda_pairs_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairs_request);
    std::vector<uint64_t> targets;
    // Every submission entry point sets its operation before starting the worker.
    enum class Operation { LegacyPairs,Prepared,DWithinPairs,PointRegionReduction };
    Operation operation=Operation::LegacyPairs;
    cugeo_geometry_cuda_dwithin_pairs_request dwithin_pairs=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_dwithin_pairs_request);
    std::vector<uint64_t> right_indices;
    std::vector<double> radii;
    std::vector<uint8_t> radius_validity;
    uint64_t staging_bytes=0; // Immutable after submission; safe for progress reads.
    cugeo_geometry_cuda_prepared_request prepared_request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_prepared_request);
    cugeo_geometry_cuda_cuda_point_region_reduction_desc reduction_request=
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_desc);
    std::vector<cugeo_geometry_cuda_cuda_point_region_accumulator_desc> reduction_accumulators;
    cugeo_geometry_cuda_point_region_reduction_telemetry reduction_telemetry=
        CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_reduction_telemetry);
    uint64_t host_bytes=0;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable completion;
    bool cancellation_requested=false;
    uint32_t state=CUGEO_GEOMETRY_CUDA_JOB_QUEUED;
    cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_NOT_READY;
    cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    cugeo_geometry_cuda_stats stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    explicit cugeo_geometry_cuda_job(cugeo_geometry_cuda_context* c):owner(c),provider(c->provider) { cugeo_geometry_cuda_context_retain(c); }
    void release_inputs() noexcept {
        cugeo_geometry_cuda_geometry_release(std::exchange(points,nullptr));
        cugeo_geometry_cuda_geometry_release(std::exchange(regions,nullptr));
        cugeo_geometry_cuda_index_release(std::exchange(index,nullptr));
        std::vector<uint64_t>().swap(targets);
        std::vector<uint64_t>().swap(right_indices);
        std::vector<double>().swap(radii);
        std::vector<uint8_t>().swap(radius_validity);
        std::vector<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>().swap(
            reduction_accumulators);
        if (host_bytes) {
            std::lock_guard<std::mutex> lock(owner->mutex);
            provider->host_release(owner->state,host_bytes); host_bytes=0;
        }
    }
    ~cugeo_geometry_cuda_job() {
        // The worker never owns a job reference; only callers can initiate this
        // destructor. Join before touching any state the worker might access.
        if (worker.joinable()) worker.join();
        release_inputs(); cugeo_geometry_cuda_result_release(result);
        if (cancel) provider->cancel_destroy(cancel);
        cugeo_geometry_cuda_context_release(owner);
    }
};
namespace {
bool terminal(uint32_t state) { return state>=CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED; }
void job_execute(cugeo_geometry_cuda_job* job) noexcept {
    cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    std::unique_ptr<cugeo_geometry_cuda_result> result;
    auto status=boundary(&diagnostic,[&]() -> cugeo_geometry_cuda_status {
        result=std::make_unique<cugeo_geometry_cuda_result>(job->owner);
        std::lock_guard<std::mutex> context_lock(job->owner->mutex);
        { std::lock_guard<std::mutex> lock(job->mutex);
            if (job->cancellation_requested) return CUGEO_GEOMETRY_CUDA_CANCELLED;
            job->state=CUGEO_GEOMETRY_CUDA_JOB_RUNNING; }
        if (job->operation==cugeo_geometry_cuda_job::Operation::DWithinPairs) return job->provider->evaluate_dwithin_pairs(job->owner->state,job->points->state,job->regions->state,
            &job->dwithin_pairs,job->cancel,&result->state,&job->stats,&diagnostic);
        if (job->operation==cugeo_geometry_cuda_job::Operation::PointRegionReduction)
            return job->provider->reduce_prepared_point_regions(
                job->owner->state,job->points->state,job->index->state,
                &job->reduction_request,job->cancel,&result->state,
                &job->reduction_telemetry,&job->stats,&diagnostic);
        if (job->operation==cugeo_geometry_cuda_job::Operation::Prepared) return job->provider->execute_prepared(job->owner->state,job->points->state,job->index->state,
            &job->prepared_request,job->cancel,&result->state,&job->stats,&diagnostic);
        return job->provider->evaluate_pairs(job->owner->state,job->points->state,job->regions->state,
            &job->request,job->cancel,&result->state,&job->stats,&diagnostic);
    });
    // Retire all input uses and staging before publishing terminal completion.
    // Result destruction must occur outside the context lock.
    if (status) result.reset();
    job->release_inputs();
    { std::lock_guard<std::mutex> lock(job->mutex);
        if (job->cancellation_requested) {
            status=CUGEO_GEOMETRY_CUDA_CANCELLED;
            diagnostic.status=CUGEO_GEOMETRY_CUDA_CANCELLED;
            std::snprintf(diagnostic.message,sizeof(diagnostic.message),"job cancelled; submitted work has drained");
        }
        if (status==CUGEO_GEOMETRY_CUDA_SUCCESS) job->result=result.release();
        else result.reset();
        job->status=status; job->diagnostic=diagnostic;
        job->state=status==CUGEO_GEOMETRY_CUDA_SUCCESS ? CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED : (status==CUGEO_GEOMETRY_CUDA_CANCELLED ? CUGEO_GEOMETRY_CUDA_JOB_CANCELLED : CUGEO_GEOMETRY_CUDA_JOB_FAILED);
    }
    job->completion.notify_all();
}
void copy_job_diagnostic(cugeo_geometry_cuda_diagnostic* out,const cugeo_geometry_cuda_diagnostic& source) {
    if (out) { const auto size=out->struct_size; *out=source; out->struct_size=size; }
}
std::unique_ptr<cugeo_geometry_cuda_job> new_job(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_geometry* points) {
    auto job=std::make_unique<cugeo_geometry_cuda_job>(context); job->cancel=job->provider->cancel_create();
    require(job->cancel,CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,"could not allocate provider cancellation token");
    job->points=points; cugeo_geometry_cuda_geometry_retain(points); return job;
}
}
namespace {
uint64_t staging_add(uint64_t,uint64_t);
cugeo_geometry_cuda_status reserve_staging(cugeo_geometry_cuda_context*,cugeo_geometry_cuda_job*,uint64_t,
                             cugeo_geometry_cuda_diagnostic*);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairs_submit(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_pairs_request* request,cugeo_geometry_cuda_job** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { owner(c,points); owner(c,regions); descriptor(request);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job output");
        require(request->flags==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown pair request flags");
        require(request->operation == CUGEO_GEOMETRY_CUDA_INTERSECTS && operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT &&
                    operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported operation/geometry tuple");
        require(request->target_count==points->rows && (!points->rows || request->targets),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"target span/extent mismatch");
        require(!request->targets || reinterpret_cast<uintptr_t>(request->targets)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned target span");
        require(request->target_count<=UINT64_MAX/8 && request->target_count<=SIZE_MAX/8,CUGEO_GEOMETRY_CUDA_CAPACITY,"target staging size overflow");
        const auto bytes=request->target_count*8; auto job=new_job(c,points);
        job->regions=regions; cugeo_geometry_cuda_geometry_retain(regions);
        { std::lock_guard<std::mutex> lock(c->mutex); const auto status=job->provider->host_reserve(c->state,bytes,d);
            if (status) return status; job->host_bytes=job->staging_bytes=bytes; }
        if (request->target_count) job->targets.assign(request->targets,request->targets+request->target_count);
        for (const auto target:job->targets) require(target==UINT64_MAX || target<regions->rows,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"target row outside region extent");
        job->operation=cugeo_geometry_cuda_job::Operation::LegacyPairs; job->request=*request; job->request.struct_size=sizeof(cugeo_geometry_cuda_pairs_request); job->request.targets=job->targets.data();
        job->worker=std::thread(job_execute,job.get()); *out=job.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_execute_prepared_submit(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,const cugeo_geometry_cuda_prepared_request* request,cugeo_geometry_cuda_job** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        prepared_metadata(c,points,index,request); require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job output");
        auto job=new_job(c,points); job->index=index; cugeo_geometry_cuda_index_retain(index);
        { std::lock_guard<std::mutex> lock(c->mutex); const auto status=job->provider->host_reserve(c->state,sizeof(*request),d);
            if (status) return status; job->host_bytes=job->staging_bytes=sizeof(*request); }
        job->operation=cugeo_geometry_cuda_job::Operation::Prepared; job->prepared_request=*request; job->prepared_request.struct_size=sizeof(*request);
        job->worker=std::thread(job_execute,job.get()); *out=job.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit(
    cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,
    const cugeo_geometry_cuda_cuda_point_region_reduction_desc* request,cugeo_geometry_cuda_job** out,
    cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        point_region_reduction_metadata(c,points,index,request);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job output");
        const auto bytes=staging_add(sizeof(*request),request->accumulators_bytes);
        auto job=new_job(c,points);job->index=index;cugeo_geometry_cuda_index_retain(index);
        const auto status=reserve_staging(c,job.get(),bytes,d);
        if (status) return status;
        job->operation=cugeo_geometry_cuda_job::Operation::PointRegionReduction;
        job->reduction_request=*request;
        job->reduction_request.struct_size=sizeof(*request);
        job->reduction_accumulators.assign(
            request->accumulators,
            request->accumulators+request->accumulator_count);
        job->reduction_request.accumulators=
            job->reduction_accumulators.data();
        job->worker=std::thread(job_execute,job.get());*out=job.release();
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
namespace {
uint64_t staging_add(uint64_t a,uint64_t b) {
    require(b<=UINT64_MAX-a,CUGEO_GEOMETRY_CUDA_CAPACITY,"asynchronous host staging byte overflow"); return a+b;
}
cugeo_geometry_cuda_status reserve_staging(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_job* job,uint64_t bytes,cugeo_geometry_cuda_diagnostic* d) {
    std::lock_guard<std::mutex> lock(c->mutex); const auto status=job->provider->host_reserve(c->state,bytes,d);
    if (!status) job->host_bytes=job->staging_bytes=bytes; return status;
}
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_dwithin_pairs_submit(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* left,cugeo_geometry_cuda_geometry* right,const cugeo_geometry_cuda_dwithin_pairs_request* request,cugeo_geometry_cuda_job** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        dwithin_pairs_descriptor(c,left,right,request); require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job output");
        uint64_t bytes=staging_add(sizeof(*request),staging_add(request->left_indices_bytes,request->right_indices_bytes));
        bytes=staging_add(bytes,staging_add(request->radius.host_values_bytes,request->radius.host_validity_bytes));
        auto job=new_job(c,left); job->regions=right; cugeo_geometry_cuda_geometry_retain(right);
        const auto status=reserve_staging(c,job.get(),bytes,d); if (status) return status;
        job->operation=cugeo_geometry_cuda_job::Operation::DWithinPairs; job->dwithin_pairs=*request; job->dwithin_pairs.struct_size=sizeof(*request);
        auto& copied=job->dwithin_pairs;
        if (request->mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED && request->pair_count) {
            job->targets.assign(request->left_indices,request->left_indices+request->pair_count);
            job->right_indices.assign(request->right_indices,request->right_indices+request->pair_count);
            copied.left_indices=job->targets.data(); copied.right_indices=job->right_indices.data();
        } else copied.left_indices=copied.right_indices=nullptr;
        if (request->radius.mode==CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR && request->radius.count) {
            job->radii.resize(request->radius.count); job->radius_validity.resize(request->radius.count);
            std::memcpy(job->radii.data(),request->radius.host_values,request->radius.host_values_bytes);
            std::memcpy(job->radius_validity.data(),request->radius.host_validity,request->radius.host_validity_bytes);
            copied.radius.host_values=job->radii.data(); copied.radius.host_validity=job->radius_validity.data();
        } else { copied.radius.host_values=nullptr; copied.radius.host_validity=nullptr; }
        job->worker=std::thread(job_execute,job.get()); *out=job.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" void cugeo_geometry_cuda_job_retain(cugeo_geometry_cuda_job* job) { retain(job); }
extern "C" void cugeo_geometry_cuda_job_release(cugeo_geometry_cuda_job* job) { release(job); }
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_job_query(cugeo_geometry_cuda_job* job,cugeo_geometry_cuda_job_info* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(job,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job"); descriptor(out);
        require(!out->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        std::lock_guard<std::mutex> lock(job->mutex); out->state=job->state; out->provider=job->provider->provider;
        out->execution_status=job->status; out->submission_progress=job->provider->cancel_progress(job->cancel);
        out->host_staging_bytes=terminal(job->state) ? 0 : job->staging_bytes; return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_job_wait(cugeo_geometry_cuda_job* job,uint64_t timeout_ms,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(job,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job"); std::unique_lock<std::mutex> lock(job->mutex);
        if (timeout_ms==UINT64_MAX) job->completion.wait(lock,[&] { return terminal(job->state); });
        else {
            require(timeout_ms<=uint64_t(INT64_MAX)/1000000,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"timeout exceeds supported duration");
            if (!job->completion.wait_for(lock,std::chrono::milliseconds(timeout_ms),[&] { return terminal(job->state); })) {
                diagnostic(d,CUGEO_GEOMETRY_CUDA_NOT_READY,"job has not completed"); return CUGEO_GEOMETRY_CUDA_NOT_READY; }
        }
        copy_job_diagnostic(d,job->diagnostic); return job->status; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_job_cancel(cugeo_geometry_cuda_job* job,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(job,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job"); std::lock_guard<std::mutex> lock(job->mutex);
        if (!terminal(job->state)) { job->cancellation_requested=true; job->provider->cancel_request(job->cancel); }
        return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_job_get_result(cugeo_geometry_cuda_job* job,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(job && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job or result output"); std::lock_guard<std::mutex> lock(job->mutex);
        if (!terminal(job->state)) { diagnostic(d,CUGEO_GEOMETRY_CUDA_NOT_READY,"job has not completed"); return CUGEO_GEOMETRY_CUDA_NOT_READY; }
        copy_job_diagnostic(d,job->diagnostic); if (job->status) return job->status;
        cugeo_geometry_cuda_result_retain(job->result); *out=job->result; return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_job_get_stats(cugeo_geometry_cuda_job* job,cugeo_geometry_cuda_stats* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(job,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job"); output_descriptor(out); std::lock_guard<std::mutex> lock(job->mutex);
        if (!terminal(job->state)) { diagnostic(d,CUGEO_GEOMETRY_CUDA_NOT_READY,"job has not completed"); return CUGEO_GEOMETRY_CUDA_NOT_READY; }
        stats_copy(out,job->stats); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_job_get_point_region_reduction_telemetry(
    cugeo_geometry_cuda_job* job,cugeo_geometry_cuda_point_region_reduction_telemetry* out,
    cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(job,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing job");output_descriptor(out);
        std::lock_guard<std::mutex> lock(job->mutex);
        require(job->operation==cugeo_geometry_cuda_job::Operation::PointRegionReduction,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "job is not a point-region reduction");
        if (!terminal(job->state)) {
            diagnostic(d,CUGEO_GEOMETRY_CUDA_NOT_READY,"job has not completed");
            return CUGEO_GEOMETRY_CUDA_NOT_READY;
        }
        const auto size=out->struct_size;*out=job->reduction_telemetry;
        out->struct_size=size;return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
