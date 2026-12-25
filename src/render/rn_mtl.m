// Metal 4 (see rn_mtl.h)
#include <stdatomic.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <mach/mach.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"
#include "rn_mtl.h"

static id<MTL4CommandQueue> q4, q4p;   // q4p: the present copies' own queue (rn_swap.m)
__thread int rn_commit_tag;   // 1: the command buffer being committed is the present copy (rn_gap_add)
static id<MTLDevice> dev(void) { return RN_OBJ(id<MTLDevice>, rn_gpu.mtl); }

void rn_mtl_init(void) {
    static bool done; if (done) return; done = true;
    id<MTLDevice> d = dev();
    q4 = [d newMTL4CommandQueue]; q4p = [d newMTL4CommandQueue];
    if (!q4 || !q4p) { RN_LOG("Metal 4: no command queue\n"); abort(); }
}
void *rn_mtl_queue4(void) { return (__bridge void *)q4; }
void *rn_mtl_queue4_present(void) { return (__bridge void *)q4p; }
void rn_mtl_residency(void *set) {
    if (q4 && set) [q4 addResidencySet:RN_OBJ(id<MTLResidencySet>, set)];
    if (q4p && set) [q4p addResidencySet:RN_OBJ(id<MTLResidencySet>, set)];
}

// ---------------- command buffers ----------------
typedef void (^Done)(double, double, NSError *);
@interface RnCB4 : NSObject {
@public
    id<MTL4CommandBuffer> cb;
    id<MTL4CommandAllocator> alloc;
    NSMutableArray<Done> *done;
    uint64_t serial;
    double created; char kinds[16]; int nkinds;   // RT_RN_TIMELINE (rn_debug.m)
    bool used;                      // something was encoded into it
    _Atomic bool ended;             // its completion was handled (the present queue's: present_sweep)
    bool finished; NSMutableArray *after;   // (cb_commit: empty command buffers that complete when this one does)
}
@end
@implementation RnCB4
@end

// allocators and command buffers come back to their pools once their work has run
static pthread_mutex_t pool_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray *free_alloc, *free_cb;
// A level load has hundreds of command buffers alive at once (602 in one run, against some 200 in play), and an
// allocator keeps its memory when it is reset: the ones that play doesn't need would hold it for good. The pool hands
// out the last one returned first, so the ones at its start are the unused ones, and the fewest that were free at any
// moment of the last second is how many of them there are: those are released.
static NSUInteger alloc_least;      // the fewest free allocators since alloc_trimmed (under pool_mu)
static uint64_t alloc_trimmed;      // when the unused ones were last released
static _Atomic int64_t alloc_made, alloc_freed;
static id pool_take(NSMutableArray *__strong *list) {
    pthread_mutex_lock(&pool_mu);
    id o = (*list).lastObject;
    if (o) [*list removeLastObject];
    if (list == &free_alloc) alloc_least = MIN(alloc_least, (*list).count);
    pthread_mutex_unlock(&pool_mu);
    return o;
}
static void pool_give(NSMutableArray *__strong *list, id o) {
    pthread_mutex_lock(&pool_mu);
    if (!*list) *list = [NSMutableArray new];
    [*list addObject:o];
    pthread_mutex_unlock(&pool_mu);
}
// releases the allocators nothing needed for a second, away from the caller: one takes some 0.1 ms
static void alloc_trim(void) {
    uint64_t now = rn_now();
    NSArray *unused = nil;
    pthread_mutex_lock(&pool_mu);
    if (now - alloc_trimmed > 1000000000ull) {
        NSRange r = NSMakeRange(0, alloc_trimmed ? MIN(alloc_least, free_alloc.count) : 0);
        if (r.length) {
            unused = [free_alloc subarrayWithRange:r];
            [free_alloc removeObjectsInRange:r];
        }
        alloc_least = free_alloc.count;
        alloc_trimmed = now;
    }
    pthread_mutex_unlock(&pool_mu);
    if (!unused) return;
    alloc_freed += unused.count;
    __block NSArray *last = unused;
    unused = nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ last = nil; });
}
// for the log: how many allocators there are, how many were made, and what the free ones hold
void rn_alloc_stats(int64_t *now, int64_t *made, double *free_mb) {
    uint64_t held = 0;
    pthread_mutex_lock(&pool_mu);
    for (id<MTL4CommandAllocator> a in free_alloc) held += a.allocatedSize;
    pthread_mutex_unlock(&pool_mu);
    *made = alloc_made;
    *now = alloc_made - alloc_freed;
    *free_mb = held / 1048576.0;
}

// The command buffers that exist (recording, or committed and not finished), by creation order: a deferred release
// waits for every one that existed when it was asked for (they don't retain what they use, and the engine records
// some long before it submits them: a level load, a stalled frame).
static pthread_mutex_t live_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t live[1024], live_next = 1; static uint32_t nlive;
static uint64_t live_add(void) {
    pthread_mutex_lock(&live_mu);
    uint64_t s = live_next++; if (nlive < 1024) live[nlive++] = s;
    pthread_mutex_unlock(&live_mu);
    return s;
}
static void live_remove(uint64_t s) {
    pthread_mutex_lock(&live_mu);
    for (uint32_t i = 0; i < nlive; i++) if (live[i] == s) { live[i] = live[--nlive]; break; }
    pthread_mutex_unlock(&live_mu);
}
static uint64_t live_oldest(uint64_t *next) {
    pthread_mutex_lock(&live_mu);
    uint64_t m = live_next; for (uint32_t i = 0; i < nlive; i++) if (live[i] < m) m = live[i];
    if (next) *next = live_next;
    pthread_mutex_unlock(&live_mu);
    return m;
}
void *rn_cb_new(void) {
    RnCB4 *w = [RnCB4 new];
    w->alloc = pool_take(&free_alloc);
    if (!w->alloc) {
        w->alloc = [dev() newCommandAllocator];
        alloc_made++;
    }
    w->cb = pool_take(&free_cb) ?: [dev() newCommandBuffer];
    w->done = [NSMutableArray new];
    w->serial = live_add();
    { extern double CACurrentMediaTime(void); w->created = CACurrentMediaTime(); }
    [w->cb beginCommandBufferWithAllocator:w->alloc];
    return RN_RETAIN(w);
}
// a mark in the command buffer's timeline entry (rn_debug.m): what kind of work went into it
void rn_cb_note(void *cb, char c) { if (!cb) return; RnCB4 *w = (__bridge RnCB4 *)cb; if (w->nkinds < 15) w->kinds[w->nkinds++] = c; }
void *rn_cb_mtl4(void *cb) { if (!cb) return NULL; ((__bridge RnCB4 *)cb)->used = true; return (__bridge void *)((__bridge RnCB4 *)cb)->cb; }
void rn_cb_done(void *cb, void (^h)(double, double, NSError *)) {
    if (!cb) return;
    [((__bridge RnCB4 *)cb)->done addObject:h];
}
static void recycle(RnCB4 *w) {
    live_remove(w->serial);
    [w->alloc reset];
    pool_give(&free_alloc, w->alloc);
    alloc_trim();
    pool_give(&free_cb, w->cb);
    w->alloc = nil; w->cb = nil;
}
void (*rn_cb_hook)(void *cb, bool committed);   // rn_rt.m: a command buffer is committed (in queue order) or dropped
// Encode-only run (RT_RN_ENCODE_ONLY=1): everything is recorded into real command buffers, and none of
// them is ever committed, so nothing the game records can run on (or hang) the GPU. Run under Metal's validation
// layer (MTL_DEBUG_LAYER=1) it checks every call the real renderer makes. Each buffer's completion handlers are
// called as if it had run without error.
bool rn_encode_only(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("RT_RN_ENCODE_ONLY"); v = e && e[0] && strcmp(e, "0");
        if (v) RN_LOG("encode-only run: command buffers are recorded and dropped, none reaches the GPU\n");
    }
    return v;
}
// (debugging, RT_RN_MEM_WATCH=1) jumps of the process's memory by 100 MB or more, at the command buffer that ended then
static void mem_watch(uint64_t serial, NSString *kinds) {
    static int on = -1; if (on < 0) on = getenv("RT_RN_MEM_WATCH") != NULL;
    if (!on) return;
    static _Atomic int64_t was;
    task_vm_info_data_t v; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &n) != KERN_SUCCESS) return;
    int64_t now = (int64_t)(v.phys_footprint >> 20), before = was;
    if (llabs(now - before) < 100 || !atomic_compare_exchange_strong(&was, &before, now)) return;
    RN_LOG("memory watch: %lld MB -> %lld MB (Metal's %.0f) as command buffer %llu ended (%s)\n", (long long)before, (long long)now,
           dev().currentAllocatedSize / 1048576.0, (unsigned long long)serial, kinds.UTF8String);
}
// The present queue's command buffers, until they complete. After a GPU error (another program's is enough: ours are
// "discarded, innocent victim") Metal goes on running that queue and no longer calls its feedback handlers: each frame
// then lost its command allocator, and, counted as running for good, held back every deferred release. So the queue also
// signals an event after each one, and one whose event came without its feedback is
// completed here, a few frames later. (debugging) RT_RN_LOSE_FEEDBACK=N: the feedback after the Nth is ignored
typedef struct { void *w; uint64_t at; } PresentWait;
static PresentWait pwait[256]; static uint32_t npwait; static uint64_t pwait_at; static id<MTLSharedEvent> pwait_done;
static pthread_mutex_t pwait_mu = PTHREAD_MUTEX_INITIALIZER;
static void present_sweep(RnCB4 *w) {   // w was committed on the present queue
    enum { LATE = 8 };
    RnCB4 *late[256]; uint32_t n = 0;
    pthread_mutex_lock(&pwait_mu);
    if (!pwait_done) pwait_done = [dev() newSharedEvent];
    [q4p signalEvent:pwait_done value:++pwait_at];
    uint64_t ran = pwait_done.signaledValue; uint32_t k = 0;
    for (uint32_t i = 0; i < npwait; i++) {
        RnCB4 *p = (__bridge RnCB4 *)pwait[i].w;
        if (p->ended) { CFRelease(pwait[i].w); continue; }
        if (pwait[i].at + LATE <= ran) { late[n++] = (__bridge_transfer RnCB4 *)pwait[i].w; continue; }
        pwait[k++] = pwait[i];
    }
    npwait = k;
    if (npwait < 256) pwait[npwait++] = (PresentWait){RN_RETAIN(w), pwait_at};
    pthread_mutex_unlock(&pwait_mu);
    for (uint32_t i = 0; i < n; i++) {
        if (atomic_exchange(&late[i]->ended, true)) continue;
        static _Atomic int said; if (!said++) RN_LOG("present queue: Metal no longer reports its command buffers' completion (a GPU error); going by its event\n");
        for (Done h in late[i]->done) h(0, 0, nil);
        recycle(late[i]);
    }
}
static void cb_commit(void *cb, bool present);
void rn_cb_commit(void *cb) { cb_commit(cb, false); }
void rn_cb_commit_present(void *cb) { cb_commit(cb, true); }   // on the present queue
static void cb_commit(void *cb, bool present) {
    if (!cb) return;
    rn_count_add(0);
    if (rn_encode_only()) {
        if (rn_cb_hook) rn_cb_hook(cb, false);
        RnCB4 *w = (__bridge_transfer RnCB4 *)cb;
        [w->cb endCommandBuffer];
        NSArray<Done> *hs = w->done;
        static _Atomic uint64_t dropped; if (++dropped % 5000 == 0) RN_LOG("encode-only: %llu command buffers recorded and dropped\n", dropped);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{   // (as Metal calls them: off this thread)
            for (Done h in hs) h(0, 0, nil);
            recycle(w);
        });
        return;
    }
    if (rn_cb_hook) rn_cb_hook(cb, true);
    rn_resident_commit();   // what it uses that was made while it recorded
    RnCB4 *w = (__bridge_transfer RnCB4 *)cb;
    [w->cb endCommandBuffer];
    NSArray<Done> *hs = w->done;
    // Nothing was encoded into it (over a third of the engine's command buffers: a context that recorded nothing,
    // the part of one before a render pass that got its own): it is not sent to the GPU. Its handlers (the engine's
    // timestamps among them) still run in commit order: when the command buffer committed before it completes.
    static pthread_mutex_t last_mu = PTHREAD_MUTEX_INITIALIZER; static RnCB4 *last;
    static int send_empty = -1; if (send_empty < 0) send_empty = getenv("RT_RN_COMMIT_EMPTY") != NULL;
    if (!w->used && !present && !send_empty) {
        void (^finish)(void) = ^{ for (Done h in hs) h(0, 0, nil); recycle(w); };
        pthread_mutex_lock(&last_mu);
        bool wait = last && !last->finished;
        if (wait) [last->after addObject:finish];
        pthread_mutex_unlock(&last_mu);
        if (!wait) dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), finish);
        rn_count_site(9);
        return;
    }
    if (!present) { w->after = [NSMutableArray new]; pthread_mutex_lock(&last_mu); last = w; pthread_mutex_unlock(&last_mu); }
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    extern double CACurrentMediaTime(void); double committed = CACurrentMediaTime(); int tag = rn_commit_tag;
    uint64_t serial = w->serial; double created = w->created; NSString *kinds = @(w->kinds);
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (present) {
            static int lose = -1; if (lose < 0) lose = getenv("RT_RN_LOSE_FEEDBACK") ? atoi(getenv("RT_RN_LOSE_FEEDBACK")) : 0;
            static _Atomic int seen; if (lose && ++seen > lose) return;
            if (atomic_exchange(&w->ended, true)) return;
        }
        if (!present) rn_gap_add(committed, fb.GPUStartTime, fb.GPUEndTime, tag);
        rn_timeline_add(serial, created, committed, fb.GPUStartTime, fb.GPUEndTime, kinds, present ? 2 : tag);
        rn_trace_cb(serial, created, committed, fb.GPUStartTime, fb.GPUEndTime, kinds.UTF8String, present ? 2 : tag);
        mem_watch(serial, kinds);
        for (Done h in hs) h(fb.GPUStartTime, fb.GPUEndTime, fb.error);
        if (!present) {   // the GPU-busy clock over every command buffer: the part of [start, end] not covered yet
            extern _Atomic uint64_t rn_gpu_all_ns;
            static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static double covered;
            double s0 = fb.GPUStartTime, e0 = fb.GPUEndTime;
            pthread_mutex_lock(&mu);
            double from = s0 > covered ? s0 : covered;
            if (e0 > from) rn_gpu_all_ns += (uint64_t)((e0 - from) * 1e9);
            if (e0 > covered) covered = e0;
            pthread_mutex_unlock(&mu);
            pthread_mutex_lock(&last_mu);
            w->finished = true; NSArray *after = w->after; w->after = nil;
            if (last == w) last = nil;
            pthread_mutex_unlock(&last_mu);
            for (void (^f)(void) in after) f();
        }
        recycle(w);
    }];
    id<MTL4CommandBuffer> one = w->cb;
    {   // time the calling thread spends inside the commit call, by the command buffer's tag (rn_debug.m logs it)
        extern _Atomic uint64_t rn_call_ns[8], rn_call_max[8], rn_call_n[8];
        uint64_t t0 = rn_now();
        [present ? q4p : q4 commit:&one count:1 options:o];
        uint64_t dt = rn_now() - t0; int k = tag & 7;
        rn_call_ns[k] += dt; rn_call_n[k]++;
        uint64_t mx = rn_call_max[k]; while (dt > mx && !atomic_compare_exchange_weak(&rn_call_max[k], &mx, dt)) {}
    }
    if (present) { static int off = -1; if (off < 0) off = getenv("RT_RN_NO_SWEEP") != NULL; if (!off) present_sweep(w); }
}
void rn_cb_drop(void *cb) {
    if (!cb) return;
    if (rn_cb_hook) rn_cb_hook(cb, false);
    RnCB4 *w = (__bridge_transfer RnCB4 *)cb;
    [w->cb endCommandBuffer];
    recycle(w);
}
void rn_queue_signal(void *event, uint64_t value) {
    [q4 signalEvent:RN_OBJ(id<MTLSharedEvent>, event) value:value];
}

// ---------------- encoders and bindings ----------------
static id<MTL4ArgumentTable> new_table(void) {
    static MTL4ArgumentTableDescriptor *d; static dispatch_once_t once;
    dispatch_once(&once, ^{
        d = [MTL4ArgumentTableDescriptor new];
        d.maxBufferBindCount = 31; d.maxTextureBindCount = 8; d.maxSamplerStateBindCount = 2;
    });
    NSError *err = nil;
    id<MTL4ArgumentTable> t = [dev() newArgumentTableWithDescriptor:d error:&err];
    if (!t) RN_LOG("Metal 4: argument table: %s\n", err.localizedDescription.UTF8String);
    return t;
}
#define M4_WORK (MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
void **rn_spare_tables(void) { static __thread void *at[3]; return at; }
static void *table(void **at, int stage) {   // unretained: the caller bridges it
    if (!at[stage]) at[stage] = RN_RETAIN(new_table());
    return at[stage];
}
#define TABLE(at, stage) ((__bridge id<MTL4ArgumentTable>)table((at) ? (at) : rn_spare_tables(), (stage)))

void *rn_cb_encoder(void *cb, int kind, MTLRenderPassDescriptor *rp, void **at) {
    rn_count_add(2 + kind);
    id<MTL4CommandBuffer> b = ((__bridge RnCB4 *)cb)->cb;
    { RnCB4 *w = (__bridge RnCB4 *)cb; w->used = true; if (w->nkinds < 15) w->kinds[w->nkinds++] = "?RCBA"[kind < 0 || kind > 4 ? 0 : kind]; }
    if (!at) at = rn_spare_tables();
    if (kind == RN_ENC_RENDER) {
        MTL4RenderPassDescriptor *d = [MTL4RenderPassDescriptor new];
        for (int i = 0; i < 8; i++) if (rp.colorAttachments[i].texture) d.colorAttachments[i] = rp.colorAttachments[i];
        if (rp.depthAttachment.texture) d.depthAttachment = rp.depthAttachment;
        if (rp.stencilAttachment.texture) d.stencilAttachment = rp.stencilAttachment;
        d.renderTargetWidth = rp.renderTargetWidth; d.renderTargetHeight = rp.renderTargetHeight;
        d.defaultRasterSampleCount = rp.defaultRasterSampleCount;
        id<MTL4RenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:d];
        if (!e) return NULL;
        [e setArgumentTable:TABLE(at, RN_VERT) atStages:MTLRenderStageVertex];
        [e setArgumentTable:TABLE(at, RN_FRAG) atStages:MTLRenderStageFragment];
        if (rn_nsparse) [e barrierAfterQueueStages:MTLStageResourceState beforeStages:MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment
                                 visibilityOptions:MTL4VisibilityOptionNone];
        rn_trace_begin(cb, ((__bridge RnCB4 *)cb)->serial, (__bridge void *)e, kind, (__bridge void *)rp);
        return RN_RETAIN(e);
    }
    id<MTL4ComputeCommandEncoder> e = [b computeCommandEncoder];
    if (!e) return NULL;
    [e setArgumentTable:TABLE(at, RN_COMP)];
    // sparse buffer pages the engine bound before this was committed (vkQueueBindSparse) are mapped before it runs
    if (rn_nsparse) [e barrierAfterQueueStages:MTLStageResourceState beforeStages:M4_WORK visibilityOptions:MTL4VisibilityOptionNone];
    rn_trace_begin(cb, ((__bridge RnCB4 *)cb)->serial, (__bridge void *)e, kind, NULL);
    return RN_RETAIN(e);
}

void rn_bind_buffer(void *enc, void **at, int stage, __unsafe_unretained id<MTLBuffer> b, uint64_t offset, uint32_t index) {
    [TABLE(at, stage) setAddress:b.gpuAddress + offset atIndex:index];
}
void rn_bind_address(void *enc, void **at, int stage, uint64_t address, uint32_t index) {
    [TABLE(at, stage) setAddress:address atIndex:index];
}
uint64_t rn_ring_gpu(uint32_t size, uint8_t **cpu);   // rn_draw.m
void rn_bind_bytes(void *enc, void **at, int stage, const void *bytes, uint32_t length, uint32_t index) {
    uint8_t *cpu; uint64_t a = rn_ring_gpu(length, &cpu);
    memcpy(cpu, bytes, length);
    [TABLE(at, stage) setAddress:a atIndex:index];
}
void rn_bind_texture(void *enc, void **at, int stage, __unsafe_unretained id<MTLTexture> t, uint32_t index) {
    [TABLE(at, stage) setTexture:t.gpuResourceID atIndex:index];
}

static bool no_queue_barrier(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_NO_QUEUE_BARRIER") != NULL; return v; }
void rn_enc_barrier(void *enc, int kind) {
    if (!enc) return;
    rn_count_add(1);
    rn_trace_barrier(enc);
    if (kind != RN_ENC_RENDER)
        [RN_OBJ(id<MTL4ComputeCommandEncoder>, enc) barrierAfterEncoderStages:M4_WORK beforeEncoderStages:M4_WORK visibilityOptions:MTL4VisibilityOptionDevice];
}

// Everything committed to the queue before this (compute or blit) encoder has finished, and is visible,
// before the encoder's work starts. Acceleration structure builds and ray traces read what earlier passes wrote
// (skinned vertices, instance buffers, the structures themselves) by GPU address: nothing else orders them.
void rn_enc_after_queue(void *enc) {
    if (!enc || no_queue_barrier()) return;
    [RN_OBJ(id<MTL4ComputeCommandEncoder>, enc) barrierAfterQueueStages:M4_WORK | MTLStageVertex | MTLStageFragment
                                                          beforeStages:M4_WORK visibilityOptions:MTL4VisibilityOptionDevice];
}
// the same for a render pass: its draws (their indirect records, vertex and fragment reads) start after everything
// committed before. The order fence only orders encoders inside one command buffer, so a pass that opens a command
// buffer could otherwise read what the previous one's compute is still writing (strandsrastercomposite after the
// strands passes, which end the command buffer before it)
void rn_render_after_queue(void *enc) {
    if (!enc || no_queue_barrier()) return;
    [RN_OBJ(id<MTL4RenderCommandEncoder>, enc) barrierAfterQueueStages:M4_WORK | MTLStageVertex | MTLStageFragment
                                                         beforeStages:MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
}

// Beside acceleration structure builds (rn_debug.m): after everything committed before except the builds.
void rn_after_queue_beside(void *enc, int kind) {
    if (!enc) return;
    MTLStages after = MTLStageDispatch | MTLStageBlit | MTLStageVertex | MTLStageFragment;
    if (kind == RN_ENC_RENDER)
        [RN_OBJ(id<MTL4RenderCommandEncoder>, enc) barrierAfterQueueStages:after
                                                             beforeStages:MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment
                                                        visibilityOptions:MTL4VisibilityOptionDevice];
    else
        [RN_OBJ(id<MTL4ComputeCommandEncoder>, enc) barrierAfterQueueStages:after beforeStages:M4_WORK visibilityOptions:MTL4VisibilityOptionDevice];
}
// What the encoder records from here on waits for the builds too. It is put in the middle of an encoder, before the
// first draw or dispatch that uses a structure. vertex: a vertex shader uses it (none of the game's does)
void rn_after_structures(void *enc, int kind, bool vertex) {
    if (!enc) return;
    if (kind == RN_ENC_RENDER) {
        MTLStages before = MTLStageFragment;
        if (vertex) before |= MTLStageVertex | MTLStageObject | MTLStageMesh;
        [RN_OBJ(id<MTL4RenderCommandEncoder>, enc) barrierAfterQueueStages:MTLStageAccelerationStructure beforeStages:before
                                                        visibilityOptions:MTL4VisibilityOptionDevice];
    }
    else
        [RN_OBJ(id<MTL4ComputeCommandEncoder>, enc) barrierAfterQueueStages:MTLStageAccelerationStructure beforeStages:M4_WORK
                                                         visibilityOptions:MTL4VisibilityOptionDevice];
}

// with overlap (rn_debug.m): the vertex stage after the compute, copy and acceleration structure work committed
// before, the fragment stage after the fragment stages committed before as well
void rn_render_after_queue_overlap(void *enc) {
    if (!enc || no_queue_barrier()) return;
    [RN_OBJ(id<MTL4RenderCommandEncoder>, enc) barrierAfterQueueStages:M4_WORK
                                                         beforeStages:MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
    [RN_OBJ(id<MTL4RenderCommandEncoder>, enc) barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
}

// ---------------- deferred release ----------------
// kept two seconds: far longer than any frame in flight
typedef struct { void *obj; uint64_t t, cb; bool resident; } Deferred;   // cb: every command buffer before this one has to be gone
static Deferred *dq; static uint32_t dq_head, dq_n, dq_cap;   // a ring that grows: never released early (a level's
static pthread_mutex_t dq_mu = PTHREAD_MUTEX_INITIALIZER;     // streaming retires thousands of structures a second)
// (debugging, RT_RN_DEFER_CHECK=1) what is still alive ten seconds after the queue let go of it, by kind and size
static void defer_check(void *obj) {   // (dq_mu held)
    static int on = -1; if (on < 0) on = getenv("RT_RN_DEFER_CHECK") != NULL;
    if (!on) return;
    enum { N = 65536 };
    static struct { const char *cls; uint64_t kb, n, alive; long rc; } k[512]; static int nk; static uint64_t last;
    static struct { __weak id o; uint64_t t; int k; } *w; static uint32_t head, n;
    if (!w) w = (typeof(w))calloc(N, sizeof *w);
    @autoreleasepool {
        id o = (__bridge id)obj; uint64_t now = rn_now();
        uint64_t kb = [o respondsToSelector:@selector(allocatedSize)] ? ((id<MTLAllocation>)o).allocatedSize >> 10 : 0; const char *cls = object_getClassName(o);
        int i = 0; while (i < nk && (k[i].cls != cls || k[i].kb != kb)) i++;
        if (i == nk && nk < 512) { nk++; k[i].cls = cls; k[i].kb = kb; }
        if (i < nk && n < N) { uint32_t at = (head + n++) % N; w[at].o = o; w[at].t = now; w[at].k = i; }
        while (n && now - w[head].t > 10000000000ull) {
            id x = w[head].o; k[w[head].k].n++; if (x) { k[w[head].k].alive++; k[w[head].k].rc = CFGetRetainCount((__bridge void *)x) - 1; }
            w[head].o = nil; head = (head + 1) % N; n--;
        }
        if (now - last > 10000000000ull) { last = now; for (int j = 0; j < nk; j++) if (k[j].alive) RN_LOG("defer check: %s %llu KB: %llu let go, %llu of them alive after 10 s (%ld refs)\n", k[j].cls, k[j].kb, k[j].n, k[j].alive, k[j].rc); }
    }
}
static void defer(void *obj, bool resident) {
    if (!obj) return;
    uint64_t now = rn_now(), next, oldest = live_oldest(&next);
    pthread_mutex_lock(&dq_mu);
    while (dq_n && now - dq[dq_head].t > 2000000000ull && dq[dq_head].cb <= oldest) {
        if (dq[dq_head].resident) rn_resident(dq[dq_head].obj, false);
        defer_check(dq[dq_head].obj);
        CFRelease(dq[dq_head].obj); dq_head = (dq_head + 1) % dq_cap; dq_n--;
    }
    if (dq_n == dq_cap) {
        uint32_t cap = dq_cap ? dq_cap * 2 : 4096; Deferred *n = malloc(cap * sizeof *n);
        for (uint32_t i = 0; i < dq_n; i++) n[i] = dq[(dq_head + i) % dq_cap];
        free(dq); dq = n; dq_cap = cap; dq_head = 0;
        if (cap > 4096) RN_LOG("deferred releases: %u pending\n", dq_n);
    }
    dq[(dq_head + dq_n++) % dq_cap] = (Deferred){obj, now, next, resident};
    pthread_mutex_unlock(&dq_mu);
}
void rn_defer_release(void *obj) { defer(obj, false); }
// a resident allocation: it stays in the residency set until it is released too (in flight work may still use it)
void rn_defer_retire(void *obj) { defer(obj, true); }

// ---------------- waiting for the GPU ----------------
// vkDeviceWaitIdle(device): everything submitted has run. The engine calls it before it frees and reallocates its
// resources (settings changes such as turning ray tracing on); Metal 4 command buffers don't keep what they use alive,
// so returning early let the GPU read freed memory (and hang).
void rn_wait_idle(void) {
    static id<MTLSharedEvent> ev; static uint64_t v;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!ev) ev = [dev() newSharedEvent];
    rn_queue_signal((__bridge void *)ev, ++v);
    uint64_t t0 = rn_now();
    if (![ev waitUntilSignaledValue:v timeoutMS:5000]) RN_LOG("device wait idle: timed out\n");
    static uint64_t total; total += rn_now() - t0;
    if (v <= 5 || v % 100 == 0) RN_LOG("device wait idle: %llu calls, %.1f ms waited in all\n", (unsigned long long)v, total / 1e6);
    pthread_mutex_unlock(&mu);
}
void I_vulkan_1_dll_vkDeviceWaitIdle(CPU *c) { rn_wait_idle(); RET(VK_SUCCESS); }
