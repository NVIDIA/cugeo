// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

__device__ bool count_add(unsigned long long* p,uint64_t amount,int* error) {
    return cugeo_geometry_cuda::fragments::checked_increment(p,amount,error);
}
__global__ void validate_offsets(RegionView z,int* error) {
    const auto count=max(z.rows,max(z.parts,z.rings));
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<=count;i+=uint64_t(gridDim.x)*blockDim.x)
        if (!cugeo_geometry_cuda::geometry::region_offsets(z,i)) atomicExch(error,1);
}
// When requested, also publishes the largest directed-edge count of any part so
// the part Y-directory can decline all-small inputs without device work, and
// that of any one areal ring so the region-pair topology can skip its
// long-ring pass. Sets bit 1 of *error for a structural defect and bit 2 for a
// vertex with a non-finite X or Y, so a caller can tell the two apart.
__global__ void validate_geometry(ZonesView z,int* error,bool with_ids,unsigned long long* max_part_edges=nullptr,
                                  int* increasing_keys_rejected=nullptr,
                                  unsigned long long* max_ring_edges=nullptr) {
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    // Every lane reaches the verdict publication or leaves with its full warp.
    if (warp.any((cugeo_geometry_cuda::cccl::atomic_ref(error).load(cuda::std::memory_order_relaxed)&1)!=0)) return;
    bool rejected=false;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<z.vertices;i+=uint64_t(gridDim.x)*blockDim.x)
        if (!cugeo_geometry_cuda::geometry::finite_xy(z.coordinates,z.coordinate_stride,i)) atomicOr(error,2);
    for (uint64_t r=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;r<z.rows;r+=uint64_t(gridDim.x)*blockDim.x) {
        if (z.identity.srid_mode==1 && z.states[r]<=2 && z.states[r]!=0 &&
            (z.row_srid[r]<0 || z.row_srid[r]>999999)) atomicExch(error,1);
        if (increasing_keys_rejected)
            rejected|=!cugeo_geometry_cuda::preparation::increasing_key(z.ids,z.id_valid,r);
        if ((with_ids && z.id_valid[r]>1) ||
            !cugeo_geometry_cuda::geometry::region_row(z,z.coordinate_stride,r,cugeo_geometry_cuda::geometry::upload_families,true)) {
            atomicOr(error,1);
            continue;
        }
        if (!max_part_edges && !max_ring_edges) continue;
        const bool areal=z.families[r]==3 || z.families[r]==6;
        for (uint64_t part=z.row_parts[r];part<z.row_parts[r+1];++part) {
            unsigned long long part_edges=0,ring_edges=0;
            for (uint64_t ring=z.part_rings[part];ring<z.part_rings[part+1];++ring) {
                const unsigned long long edges=z.ring_coordinates[ring+1]-z.ring_coordinates[ring]-1;
                part_edges+=edges;
                if (areal) ring_edges=max(ring_edges,edges);
            }
            if (max_part_edges && part_edges>*max_part_edges)
                atomicMax(max_part_edges,part_edges);
            if (max_ring_edges && ring_edges>*max_ring_edges)
                atomicMax(max_ring_edges,ring_edges);
        }
    }
    if (increasing_keys_rejected)
        cugeo_geometry_cuda::warp::publish_flag(warp,increasing_keys_rejected,rejected);
}
// geometry::point_region_box admits a NONEMPTY Point with NaN or infinite XY
// to no region.
__global__ void validate_points(cugeo_geometry_cuda_rt_points p,int* error) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        if (!cugeo_geometry_cuda::geometry::point_row(p.states,p.dimensions,p.operand_rows.slot(i))) atomicExch(error,1);
    }
}
// Outward-saturated bounds must retain every edge admitted by exact-Y
// checks, including harmless overfetch at ring/geometry boundaries.
__global__ void edge_bounds(RegionView z,EdgeBounds* bounds,uint64_t n) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        EdgeBounds b{INFINITY,-INFINITY,-INFINITY};
        const auto begin=i*edge_block_size,end=min(begin+edge_block_size,z.vertices-1);
        for (auto v=begin;v<=end;++v) {
            const auto y=xy(z,v,1);
            b.ymin=fminf(b.ymin,profile_down(y)); b.ymax=fmaxf(b.ymax,profile_up(y));
            b.xmax=fmaxf(b.xmax,profile_up(xy(z,v,0)));
        }
        bounds[i]=b;
    }
}
// Superblock k is the exact union of edge blocks [32k, 32k+32): it covers
// every edge starting in [1024k, 1024k+1024) and that edge's endpoint.
__global__ void edge_superbounds(const EdgeBounds* blocks,uint64_t block_count,EdgeBounds* superblocks,uint64_t n) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        EdgeBounds b{INFINITY,-INFINITY,-INFINITY};
        const auto begin=i*32,end=min(begin+32,block_count);
        for (auto k=begin;k<end;++k) {
            b.ymin=fminf(b.ymin,blocks[k].ymin); b.ymax=fmaxf(b.ymax,blocks[k].ymax);
            b.xmax=fmaxf(b.xmax,blocks[k].xmax);
        }
        superblocks[i]=b;
    }
}
// Part superblock k is the exact union of part boxes [32k, 32k+32).
__global__ void box_superbounds(const Box* boxes,uint64_t count,Box* superblocks,uint64_t n) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        Box b=cugeo_geometry_cuda::geometry::empty_box();
        const auto begin=i*32,end=min(begin+32,count);
        for (auto k=begin;k<end;++k) b=cugeo_geometry_cuda::geometry::merge(b,boxes[k]);
        superblocks[i]=b;
    }
}
// Leaf order is a Hilbert curve over envelope centres quantized to 32 bits
// per axis inside the union of all row envelopes. Every subtree holds one run
// of consecutive keys, and a Hilbert run is a chain of edge-adjacent cells, so
// a subtree's box stays compact where a Morton run would jump across quadrant
// boundaries. Order changes pruning and the outputs contracts/prepared-tree.md
// names (sequences, representatives and certificate values), never which
// leaves exist or which results a query returns: every internal box is the
// exact union of its children.
__device__ uint32_t curve_axis(float lower,float upper,float minimum,float maximum) {
    const double span=double(maximum)-double(minimum);
    if (!(span>0)) return 0;
    const double centre=.5*double(lower)+.5*double(upper);
    const double scaled=(centre-double(minimum))/span*4294967294.0;
    // Keep UINT64_MAX for absent envelopes: the largest axis code is 2^32-2,
    // and only cell (2^32-1, 0) has Hilbert index 2^64-1.
    return scaled<=0 ? 0u : scaled>=4294967294.0 ? 4294967294u : static_cast<uint32_t>(scaled);
}
__device__ uint64_t spatial_sort_key(const Box& b,const Box& extent) {
    if (!present(b)) return UINT64_MAX;
    return cugeo_geometry_cuda::geometry::hilbert_code::encode(
        curve_axis(b.xmin,b.xmax,extent.xmin,extent.xmax),
        curve_axis(b.ymin,b.ymax,extent.ymin,extent.ymax),32);
}
__global__ void index_keys(Box* b,uint64_t rows,const cugeo_geometry_cuda_region_pair_box_facts* facts,uint64_t* keys,uint64_t* order,unsigned long long* variation) {
    const auto f=*facts;
    Box domain; domain.xmin=float(f.xmin); domain.ymin=float(f.ymin); domain.xmax=float(f.xmax); domain.ymax=float(f.ymax);
    const uint64_t first=variation ? spatial_sort_key(b[0],domain) : 0;
    unsigned long long local=0;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        order[i]=i;
        const auto key=spatial_sort_key(b[i],domain); keys[i]=key;
        if (variation) local|=key^first;
    }
    if (variation) cugeo_geometry_cuda_radix_range::finish(local,variation);
}
__global__ void id_keys(ZonesView z,uint64_t* keys,uint64_t* rows) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<z.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        rows[i]=i;
        // Invalid key payload is never read. Validity is a separate sort pass.
        keys[i]=z.id_valid[i] ? uint64_t(z.ids[i])^0x8000000000000000ull : 0;
    }
}
__global__ void validity_keys(ZonesView z,const uint64_t* rows,uint64_t* keys) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<z.rows;i+=uint64_t(gridDim.x)*blockDim.x)
        keys[i]=z.id_valid[rows[i]];
}
__global__ void run_heads(ZonesView z,const uint64_t* rows,uint64_t* heads) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<z.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto r=rows[i];
        heads[i]=!i || z.id_valid[r]!=z.id_valid[rows[i-1]] ||
            (z.id_valid[r] && z.ids[r]!=z.ids[rows[i-1]]);
    }
}
__global__ void scatter_groups(ZonesView z,const uint64_t* rows,const uint64_t* scan,
                               uint64_t* codes,int64_t* keys,uint8_t* valid) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<z.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto r=rows[i];
        const bool head=!i || z.id_valid[r]!=z.id_valid[rows[i-1]] ||
            (z.id_valid[r] && z.ids[r]!=z.ids[rows[i-1]]);
        const auto g=scan[i]+uint64_t(head)-1;
        codes[r]=g;
        if (head) { valid[g]=z.id_valid[r]; keys[g]=z.id_valid[r] ? z.ids[r] : 0; }
    }
}
__global__ void pad_order(uint64_t* order,uint64_t rows,uint64_t n) {
    for (uint64_t i=rows+uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x)
        order[i]=UINT64_MAX;
}
__global__ void parents(Box* tree,const Box* bounds,const uint64_t* order,uint64_t n,uint64_t base) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<base;i+=uint64_t(gridDim.x)*blockDim.x)
        tree[base+i]=merge(cugeo_geometry_cuda::geometry::tree_box(tree,bounds,order,n,2*(base+i)),
                           cugeo_geometry_cuda::geometry::tree_box(tree,bounds,order,n,2*(base+i)+1));
}
struct PointState:cugeo_geometry_cuda::geometry::State { uint64_t node; int active; };
__global__ void start_points(cugeo_geometry_cuda_rt_points p,PointState* states) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        states[i]={}; states[i].node=1; states[i].done=p.states[i]!=2;
    }
}
__device__ void finish_zone(PointState& s,bool hit,const uint64_t* codes,unsigned long long* counts,unsigned long long* metrics,int* error,bool bounded_counts) {
    bool counted=false;
    if (hit) {
        if (bounded_counts) { atomicAdd(counts+codes[s.zone],1ull); counted=true; }
        else counted=count_add(counts+codes[s.zone],1,error);
    }
    if (counted) atomicAdd(metrics+1,1ull);
    s.active=0; s.node=cugeo_geometry_cuda::geometry::next_node(s.node);
}
// Existing Intersects can stop on either boundary or interior. It shares the
// resumable exact state machine with every public point-region predicate.
template<bool UseDirectory,bool Images>
__device__ __forceinline__ cugeo_geometry_cuda::geometry::PointRegionStepResult polygon_step(
    PointState& s,RegionView z,double px,double py,
    unsigned long long* metrics,const EdgeBounds* bounds,Box point_envelope,
    uint64_t work_remaining,
    const cugeo_geometry_cuda::geometry::PointRegionYDirectory* directory=nullptr) {
    const auto fallback=cugeo_geometry_cuda::geometry::EdgeRangeSkip{bounds,point_envelope};
    auto result=cugeo_geometry_cuda::geometry::point_region_step<UseDirectory,Images>(
        s,z,px,py,directory,fallback,work_remaining,metrics+2);
    if (result.location>=0)
        result.location=result.location!=cugeo_geometry_cuda::geometry::Outside;
    return result;
}
// `pending` is a grid-wide "some lane still owes work" flag: it is only ever
// set to 1, and only ever read by the host between launches. Firing one
// same-address atomicExch per unfinished lane costs up to one atomic per row.
// A single ballot after the grid-stride loop collapses that to at most one
// atomic per warp per launch, with the identical published value. These
// kernels have no early return, so every launched thread reaches this point;
// both are launched with 128 threads per block, so every warp is full. That is
// exactly the warp-uniform contract `cugeo_geometry_cuda::warp::publish_flag` requires.
// Each lane visits at most work index nodes / part/ring transitions / edges.
// State is retained explicitly; no per-thread geometry stack or pair list.
// Images: the regions carry source families (geometry::step).
template<bool UseDirectory=true,bool Images=false>
__global__ void match_step(cugeo_geometry_cuda_rt_points p,RegionView z,const Box* tree,const Box* bounds,const uint64_t* order,uint64_t n,
                            const uint64_t* codes,const EdgeBounds* edge_ranges,
                            cugeo_geometry_cuda::geometry::PointRegionYDirectory point_region_y,
                            PointState* states,uint64_t work,
                            unsigned long long* counts,unsigned long long* metrics,int* pending,int* error,bool bounded_counts) {
    bool unfinished=false;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i];
        if (s.done) continue;
        const double px=p.coordinates[4*i],py=p.coordinates[4*i+1];
        const auto box=cugeo_geometry_cuda::geometry::point_region_box(px,py);
        uint64_t consumed_work=0;
        while (consumed_work<work && s.node) {
            if (!s.active) {
                if (!overlaps(box,cugeo_geometry_cuda::geometry::tree_box(tree,bounds,order,n,s.node))) { s.node=cugeo_geometry_cuda::geometry::next_node(s.node); ++consumed_work; continue; }
                if (s.node<n) { s.node*=2; ++consumed_work; continue; }
                s.zone=order[s.node-n];
                cugeo_geometry_cuda::geometry::begin_part<UseDirectory>(s,z.row_parts[s.zone]);
                s.active=1;
                atomicAdd(metrics,1ull);
                ++consumed_work;
                continue;
            }
            const auto outcome=polygon_step<UseDirectory,Images>(
                s,z,px,py,metrics,edge_ranges,box,work-consumed_work,
                &point_region_y);
            consumed_work+=outcome.consumed_work;
            if (outcome.location>=0)
                finish_zone(s,outcome.location==1,codes,counts,metrics,error,
                            bounded_counts);
        }
        s.done=s.node==0;
        unfinished|=!s.done;
    }
    cugeo_geometry_cuda::warp::publish_flag(cugeo_geometry_cuda::warp::full_warp(),pending,unfinished);
}
__global__ void start_pairs(cugeo_geometry_cuda_rt_points p,RegionView z,const uint64_t* targets,PointState* states,uint8_t* values,uint8_t* valid,int* error) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i]; s={}; values[i]=0; valid[i]=0; s.zone=targets[i]; s.done=1;
        if (s.zone==UINT64_MAX) continue;
        if (s.zone>=z.rows) { atomicExch(error,1); continue; }
        const auto point=p.operand_rows.slot(i);
        valid[i]=p.states[point]!=0 && z.states[s.zone]!=0;
        s.done=p.states[point]!=2 || z.states[s.zone]!=2;
    }
}
template<bool Images>
__global__ void pairs_step(cugeo_geometry_cuda_rt_points p,RegionView z,const Box* bounds,PointState* states,uint64_t work,
                           uint8_t* values,unsigned long long* metrics,int* pending) {
    bool unfinished=false;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<p.rows;i+=uint64_t(gridDim.x)*blockDim.x) {
        auto& s=states[i];
        if (s.done) continue;
        const auto point=p.operand_rows.slot(i);
        const double px=p.coordinates[4*point],py=p.coordinates[4*point+1];
        for (uint64_t step=0;step<work && !s.done;++step) {
            if (!s.active) {
                if (!overlaps(cugeo_geometry_cuda::geometry::point_region_box(px,py),bounds[s.zone])) { s.done=1; continue; }
                cugeo_geometry_cuda::geometry::begin_part<false>(s,z.row_parts[s.zone]);
                s.active=1;
                atomicAdd(metrics,1ull); continue;
            }
            const auto outcome=polygon_step<false,Images>(s,z,px,py,metrics,nullptr,{},1,nullptr);
            if (outcome.location>=0) {
                values[i]=outcome.location; s.done=1;
                if (outcome.location) atomicAdd(metrics+1,1ull);
            }
        }
        unfinished|=!s.done;
    }
    cugeo_geometry_cuda::warp::publish_flag(cugeo_geometry_cuda::warp::full_warp(),pending,unfinished);
}
__global__ void assemble(const int64_t* keys,const uint8_t* key_valid,const uint64_t* selected,const unsigned long long* counts,
                          int64_t* ids,uint8_t* valid,int64_t* output,const unsigned long long* size) {
    for (uint64_t j=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;j<*size;j+=uint64_t(gridDim.x)*blockDim.x) {
        const auto i=selected[j];
        ids[j]=keys[i]; valid[j]=key_valid[i]; output[j]=counts[i];
    }
}
