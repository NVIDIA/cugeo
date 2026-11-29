// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Private C++ allocation policy, included inside cugeo_geometry_cuda::cuda_cpp after Context.
// The public context mutex serializes these operations. A slot may retire only
// after the existing Buffer owner has drained every producer/consumer stream.
// The slots of one shared page of `bytes` bytes.
struct PageSlots {
    static constexpr unsigned slots_count=64, end=slots_count;
    struct Slot { uint64_t offset=0, extent=0; unsigned next=end; };
    uint64_t bytes=0, used=0;
    // Narrow so the temporary count fits the descriptor's existing padding.
    uint8_t head=end, live=0;
    // Live slots of Buffers a TemporaryScope counts.
    uint8_t temporary=0;
    Slot slots[slots_count]{};

    // Sorted intrusive slot chain; slots themselves never move. At most 64
    // comparisons, no heap allocation, and aligned extents include padding.
    bool gap(uint64_t extent,uint64_t& offset,unsigned& before) const {
        if (live==slots_count) return false;
        offset=0; before=end;
        for (unsigned i=head;i!=end;i=slots[i].next) {
            if (extent<=slots[i].offset-offset) return true;
            offset=slots[i].offset+slots[i].extent; before=i;
        }
        return offset<=bytes && extent<=bytes-offset;
    }
    unsigned insert(uint64_t offset,uint64_t extent,unsigned before) noexcept {
        const unsigned slot=static_cast<unsigned>(__builtin_ctzll(~used));
        slots[slot]={offset,extent,before==end ? head : slots[before].next};
        if (before==end) head=static_cast<uint8_t>(slot); else slots[before].next=slot;
        used|=uint64_t(1)<<slot; ++live; return slot;
    }
    void erase(unsigned slot) noexcept {
        unsigned before=end;
        for (unsigned i=head;i!=slot;i=slots[i].next) before=i;
        if (before==end) head=static_cast<uint8_t>(slots[slot].next);
        else slots[before].next=slots[slot].next;
        used&=~(uint64_t(1)<<slot); slots[slot]={}; --live;
    }
    // Frees `slot`; true when that leaves the page empty, and it retires.
    bool release(unsigned slot) noexcept { erase(slot); return !live; }
};

struct LivePage : PageSlots {
    Context* owner;
    LivePage *previous=nullptr,*next=nullptr;
    cugeo_geometry_cuda_rt_runtime_buffer* allocation=nullptr;
    void* address=nullptr;
    // placement() admitted the descriptor counting free mirror blocks as
    // room; reserve_host frees them when the budget needs their bytes.
    explicit LivePage(Context* c):owner(c) {
        c->reserve_host(sizeof(LivePage),"page descriptor exceeds host budget");
    }
    ~LivePage() {
        if (allocation) cugeo_geometry_cuda_rt_runtime_free(allocation);
        owner->release_host(sizeof(LivePage));
    }
};

// Where a Buffer of `size` (nonzero) bytes goes in `c` with `reserved` host
// bytes reserved, its live pages walked in list order by `step` (step(nullptr)
// is the first page, step(p) the page after p, null past the last). A Buffer
// whose 256-aligned `extent` is below the granularity takes a slot of the
// first page with a gap (`page`, the slot's `offset` and its chain position
// `before`); else, when the host budget holds one more page descriptor, the
// first slot of a new page of `bytes` (the granularity) at the list's head
// (`fresh`); else a dedicated allocation of `bytes` (`size` rounded up to the
// granularity). The one placement rule of Buffer and PlacementDryRun.
template<class Page> struct Placement {
    Page* page=nullptr;
    bool fresh=false;
    uint64_t extent=0,offset=0,bytes=0;
    unsigned before=PageSlots::end;
};
template<class Page,class Step>
Placement<Page> placement(const Context* c,uint64_t size,uint64_t reserved,Step&& step) {
    Placement<Page> out;
    out.extent=align(size,256);
    if (out.extent<c->granularity) {
        for (Page* p=step(nullptr);p;p=step(p))
            if (p->gap(out.extent,out.offset,out.before)) { out.page=p; return out; }
        out.offset=0; out.before=PageSlots::end;
        if (reserved<=c->options.host_output_bytes &&
            sizeof(LivePage)<=c->options.host_output_bytes-reserved) {
            out.fresh=true; out.bytes=c->granularity; return out;
        }
    }
    out.bytes=align(size,c->granularity);
    return out;
}

// The physical union of the temporary Buffer pins of one private operation
// call (contracts/allocation-accounting.md, scratch_bytes): every Buffer of
// the context constructed while its TemporaryScope is open counts until it is
// destroyed. A page counts once while any counted slot pins it; a dedicated
// allocation counts its bytes. Updates are constant time and cannot throw.
struct TemporaryPins {
    uint64_t current=0, peak=0;
    // The peak before the last counted Buffer was constructed.
    uint64_t before_last=0;
    const Buffer* last=nullptr;
};

struct Buffer {
    Context* owner;
    Buffer *previous=nullptr,*next=nullptr;
    cugeo_geometry_cuda_rt_runtime_buffer* allocation=nullptr; // Dedicated allocation only.
    void* address=nullptr;
    uint64_t bytes=0; // Physical pin footprint; NOT additive across shared pages.
    uint64_t logical_bytes=0,extent=0;
    LivePage* page=nullptr;
    unsigned slot=LivePage::end;
    bool temporary=false; // Counted by the context's TemporaryScope.

    struct Bind {
        void* previous;
        explicit Bind(sx::DeviceAllocator* a):previous(cugeo_geometry_cuda_cpp_runtime_allocator(a)) {}
        ~Bind() { cugeo_geometry_cuda_cpp_runtime_allocator(previous); }
    };

    void publish() noexcept {
        next=owner->live_buffers;
        if (next) next->previous=this;
        owner->live_buffers=this;
        if (auto* pins=owner->temporary_pins) {
            temporary=true;
            pins->before_last=pins->peak;
            pins->current+=page ? (page->temporary++ ? 0 : page->bytes) : bytes;
            pins->peak=std::max(pins->peak,pins->current);
            pins->last=this;
        }
    }
    void uncount() noexcept {
        if (!temporary) return;
        temporary=false;
        const uint64_t unpinned=page ? (--page->temporary ? 0 : page->bytes) : bytes;
        if (auto* pins=owner->temporary_pins) pins->current-=unpinned;
    }

    // The caller has admitted the owned budget and, for VMM, free memory;
    // the runtime need not sample telemetry this Buffer never reads.
    struct Presampled {
        int previous;
        Presampled():previous(cugeo_geometry_cuda_cpp_runtime_presampled(1)) {}
        ~Presampled() { cugeo_geometry_cuda_cpp_runtime_presampled(previous); }
    };
    // On an integrated device the context's free mirror blocks hold memory of
    // the device's one pool, so every refusal here for lack of memory first
    // frees them (free_mirrors_for_device). A caller allocator receives `room`
    // after the owned-budget and allocation-plan checks; its CUGEO_GEOMETRY_CUDA_CAPACITY
    // refusal is retried once when that freed blocks, and is otherwise final.
    // VMM admission also bounds `bytes` by device free memory and trims the
    // caller's pool when needed. That free sample may predate other owners'
    // allocations or releases, so a free-memory refusal the owned budget
    // admits, or a VMM exhaustion, retries once on a fresh sample when blocks
    // were freed or the sample was reused. The retry's refusal is final, as
    // is one on a fresh sample with nothing freed.
    template<class Allocate> static void admit(Context* c,uint64_t room,uint64_t bytes,Allocate&& allocate) {
        if (c->allocator) {
            require(bytes<=room,CUGEO_GEOMETRY_CUDA_CAPACITY,"owned device allocation exceeds budget");
            c->allocation_preflight(bytes);
            try { allocate(room); return; }
            catch (const Failure& e) {
                if (e.status!=CUGEO_GEOMETRY_CUDA_CAPACITY || !c->free_mirrors_for_device()) throw;
            }
            allocate(room);
            return;
        }
        for (bool first=true;;first=false) {
            const bool reused=c->sample_current();
            const auto retry=[&] {
                const bool freed=c->free_mirrors_for_device();
                if (!first || !(freed || reused)) return false;
                c->forget_residency(); return true;
            };
            const uint64_t free_bytes=c->device_free(),cap=c->device_cap(room,free_bytes);
            if (bytes>cap) {
                if (bytes<=room && retry()) continue;
                throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,"owned device allocation exceeds budget");
            }
            c->allocation_preflight(bytes);
            c->device_room(bytes,free_bytes);
            try { allocate(cap); return; }
            catch (const Failure& e) {
                if (e.status!=CUGEO_GEOMETRY_CUDA_CAPACITY || !retry()) throw;
            }
        }
    }
    Buffer(Context* c,uint64_t size):owner(c),logical_bytes(size) {
        if (!size) return;
        require(c && c->granularity && c->granularity%256==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid allocation context granularity");
        // Reuse is an admission event too: a context already above its owned
        // budget rejects before slot state changes, even with zero new
        // commitment. Device-wide residency is not an admission input, so
        // free device memory is queried only for a new physical allocation.
        const uint64_t room=c->budget_room();
        const auto where=placement<LivePage>(c,size,c->host_held(),[c](LivePage* p) {
            auto* next=p ? p->next : c->live_pages;
            require(!next || next->owner==c,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"allocation page owner mismatch");
            return next;
        });
        extent=where.extent;
        if (where.page) {
            page=where.page; slot=page->insert(where.offset,extent,where.before); bytes=page->bytes;
            address=static_cast<uint8_t*>(page->address)+where.offset; publish(); return;
        }
        // Fixed descriptor storage is charged once. If that optional host
        // charge cannot fit, the placement is dedicated.
        if (where.fresh) {
            std::unique_ptr<LivePage> p;
            admit(c,room,where.bytes,[&](uint64_t cap) {
                auto fresh=std::make_unique<LivePage>(c);
                cugeo_geometry_cuda_rt_query_stats stats{};
                // No swallowed CUDA failure. Existing runtime allocation owns
                // reserve/create/map/access rollback and the original message.
                {
                    Bind bind(c->allocator);
                    Presampled presampled;
                    check(cugeo_geometry_cuda_rt_runtime_allocate(where.bytes,cap,&fresh->allocation,&fresh->address,&stats));
                }
                require(stats.retained_bytes==where.bytes,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"allocation granularity changed");
                fresh->bytes=stats.retained_bytes; p=std::move(fresh);
            });
            page=p.get(); slot=p->insert(where.offset,extent,where.before);
            bytes=p->bytes; address=p->address;
            c->allocation_committed(bytes);
            p->next=c->live_pages; if (p->next) p->next->previous=p.get();
            c->live_pages=p.release(); publish(); return;
        }
        const auto physical=where.bytes;
        cugeo_geometry_cuda_rt_query_stats stats{};
        admit(c,room,physical,[&](uint64_t cap) {
            // The context's allocator, whatever the calling thread has bound.
            Bind bind(c->allocator);
            Presampled presampled;
            stats={};
            check(cugeo_geometry_cuda_rt_runtime_allocate(size,cap,&allocation,&address,&stats));
        });
        // A malformed runtime receipt must also free an allocation whose
        // Buffer constructor has not completed. No state is committed yet.
        std::unique_ptr<cugeo_geometry_cuda_rt_runtime_buffer,decltype(&cugeo_geometry_cuda_rt_runtime_free)> rollback(allocation,cugeo_geometry_cuda_rt_runtime_free);
        require(stats.retained_bytes==physical,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"allocation granularity changed");
        bytes=stats.retained_bytes; c->allocation_committed(bytes);
        rollback.release();
        publish();
    }
    // Release frees its slot for the next Buffer, or frees the allocation.
    // Every use of the storage is enqueued on the owner's stream, so a slot's
    // next user, and a host allocator's deallocate on that stream, run after
    // the work queued on it: release never waits. A VMM mapping is the
    // exception: cuMemUnmap and cuMemRelease take no stream, and unmapping
    // memory that queued work still reads faults, so without a host
    // allocator the owner's stream is retired before an unmap. A throw
    // (cancellation, a failed submission or a later allocation) can unwind
    // past work still queued on this storage, so on that path the owner's
    // stream is retired first, whatever the declaration order of this Buffer
    // and any Drain. Either retirement waits only while the stream has work
    // pending, so releases after a retire, and every release after the first
    // wait of a batch, do not wait.
    ~Buffer() {
        if (address && owner->stream
            && (std::uncaught_exceptions() || (!owner->allocator && (page ? page->live==1 : allocation!=nullptr)))
            && cuStreamQuery(static_cast<CUstream>(owner->stream))!=CUDA_SUCCESS)
            cugeo_geometry_cuda_rt_runtime_stream_sync(owner->stream);
        uncount();
        if (address) {
            if (previous) previous->next=next;
            else owner->live_buffers=next;
            if (next) next->previous=previous;
        }
        if (page) {
            if (page->release(slot)) {
                if (page->previous) page->previous->next=page->next;
                else owner->live_pages=page->next;
                if (page->next) page->next->previous=page->previous;
                delete page; // Actual unmap/release/address-free before accounting.
                owner->owned-=bytes; owner->owned_changed();
            }
        } else if (allocation) { cugeo_geometry_cuda_rt_runtime_free(allocation); owner->owned-=bytes; owner->owned_changed(); }
    }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    // Move the unique_ptr owner, never the slot-bearing object itself.
    Buffer(Buffer&&)=delete;
    Buffer& operator=(Buffer&&)=delete;
    const void* physical_identity() const { return page ? static_cast<void*>(page) : allocation; }
};

// Counts the temporary pins of `c` (TemporaryPins) from construction to
// destruction; one scope per context at a time, under the context's
// serialization.
class TemporaryScope {
public:
    explicit TemporaryScope(Context* c):c_(c) {
        require(!c->temporary_pins,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"temporary footprint scope invariant");
        c->temporary_pins=&pins_;
    }
    ~TemporaryScope() { c_->temporary_pins=nullptr; }
    TemporaryScope(const TemporaryScope&)=delete;
    TemporaryScope& operator=(const TemporaryScope&)=delete;
    // The scratch footprint of a call returning `output`, its last Buffer:
    // the peak of the other pins, which only an allocation raises. Stops
    // counting `output`, which outlives the scope. False, leaving the count,
    // when another Buffer was constructed after `output`.
    bool finish(Buffer& output,uint64_t& scratch) noexcept {
        if (pins_.last!=&output) return false;
        output.uncount();
        scratch=pins_.before_last; return true;
    }
private:
    Context* c_;
    TemporaryPins pins_;
};

// A dry run of Buffer placement in `c` from its live pages and the host bytes
// its work holds (Context::host_held) as they stand: the owned bytes a sequence of Buffer
// constructions and releases commits beyond c->owned, each placed by
// placement() as Buffer places it. Read under the context's serialization, it
// is what those Buffers then commit while no other Buffer of the context is
// constructed or released in between. Admission is not modelled: a Buffer it
// places may still be refused. Copyable, so two continuations of one sequence
// can be compared.
class PlacementDryRun {
public:
    explicit PlacementDryRun(const Context* c):c_(c),reserved_(c->host_held()) {
        size_t live=0;
        for (const auto* p=c->live_pages;p;p=p->next) ++live;
        pages_.reserve(live);
        for (const auto* p=c->live_pages;p;p=p->next) {
            Page page;
            static_cast<PageSlots&>(page)=*p;
            if (!pages_.empty()) { page.previous=pages_.size()-1; pages_.back().next=pages_.size(); }
            else head_=0;
            pages_.push_back(page);
        }
    }
    // Places a Buffer of `size` bytes; returns its handle for release().
    size_t place(uint64_t size) {
        Placed out;
        if (size) {
            const auto where=placement<Page>(c_,size,reserved_,[this](Page* p) {
                const size_t next=p ? p->next : head_;
                return next==npos ? nullptr : &pages_[next];
            });
            if (where.page) {
                out.page=static_cast<size_t>(where.page-pages_.data());
                out.slot=where.page->insert(where.offset,where.extent,where.before);
            } else if (where.fresh) {
                Page fresh;
                fresh.bytes=where.bytes;
                out.page=pages_.size();
                out.slot=fresh.insert(where.offset,where.extent,where.before);
                fresh.next=head_;
                if (head_!=npos) pages_[head_].previous=out.page;
                head_=out.page;
                pages_.push_back(fresh);
                reserved_+=sizeof(LivePage);
                commit(where.bytes);
            } else commit(out.dedicated=where.bytes);
        }
        placed_.push_back(out);
        return placed_.size()-1;
    }
    void release(size_t handle) {
        auto& placed=placed_[handle];
        if (placed.page!=npos) {
            auto& page=pages_[placed.page];
            if (page.release(placed.slot)) {
                if (page.previous!=npos) pages_[page.previous].next=page.next;
                else head_=page.next;
                if (page.next!=npos) pages_[page.next].previous=page.previous;
                reserved_-=sizeof(LivePage);
                committed_-=page.bytes;
            }
        } else committed_-=placed.dedicated;
        placed={};
    }
    uint64_t committed() const { return committed_; }
    uint64_t peak() const { return peak_; }
private:
    static constexpr size_t npos=SIZE_MAX;
    struct Page : PageSlots { size_t previous=npos,next=npos; };
    struct Placed { size_t page=npos; unsigned slot=PageSlots::end; uint64_t dedicated=0; };
    void commit(uint64_t bytes) { committed_=add(committed_,bytes); peak_=std::max(peak_,committed_); }
    const Context* c_;
    std::vector<Page> pages_;
    std::vector<Placed> placed_;
    size_t head_=npos;
    uint64_t reserved_,committed_=0,peak_=0;
};

// Small fixed provider resource sets, not a hidden heap collection. Pin
// footprints may overlap; context totals count each physical page only once.
inline uint64_t pin_bytes(const Buffer* const* first,const Buffer* const* last) {
    uint64_t bytes=0;
    for (auto i=first;i!=last;++i) {
        if (!*i || !(*i)->bytes) continue;
        bool seen=false;
        for (auto j=first;j!=i;++j)
            seen|=*j && (*j)->physical_identity()==(*i)->physical_identity();
        if (!seen) bytes=add(bytes,(*i)->bytes);
    }
    return bytes;
}
inline uint64_t pin_bytes(std::initializer_list<const Buffer*> buffers) {
    return pin_bytes(buffers.begin(),buffers.end());
}
inline uint64_t reclaimable_bytes(std::initializer_list<const Buffer*> buffers) {
    uint64_t bytes=0;
    for (auto i=buffers.begin();i!=buffers.end();++i) {
        const auto* b=*i; if (!b || !b->bytes) continue;
        bool seen=false;
        for (auto j=buffers.begin();j!=i;++j)
            seen|=*j && (*j)->physical_identity()==b->physical_identity();
        if (seen) continue;
        uint64_t count=0;
        for (auto j=buffers.begin();j!=buffers.end();++j) {
            if (!*j || (*j)->physical_identity()!=b->physical_identity()) continue;
            bool duplicate=false;
            for (auto k=buffers.begin();k!=j;++k) duplicate|=*k==*j;
            count+=!duplicate;
        }
        if (!b->page || count==b->page->live) bytes=add(bytes,b->bytes);
    }
    return bytes;
}
