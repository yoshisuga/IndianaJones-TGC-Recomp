// id Tech 8's draws and dispatches on Metal (Engine -> Metal, as DOOM Eternal's renderer: the engine's own draw bodies).
//
// A draw body works out everything a draw needs into its own frame and the draw context, then hands it to the API one
// call at a time; those calls (bind pipeline, sets, viewport, ...) stay unwired, and the native at the body's final
// draw call reads the same engine state and issues the whole draw on the open render encoder (offsets at each entry
// point below and in DCTX_*). Descriptor sets become tier-2 argument buffers per stage, laid out as the shader's
// manifest says (tools/shaders.py).
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include "rn.h"
#include "rn_objects.h"
#include "rn_pipeline.h"
#include "rn_mtl.h"

// ---------------- argument buffer ring ----------------
// 64 MB: e1m1 peaks near 18 MB a frame on high settings. The whole ring counts as memory in use (it is resident), so
// it is no larger than a few frames; a frame that would lap one still in flight waits for it (ring_wait).
#define RING_SIZE (64u << 20)
static id<MTLBuffer> ring;
static uint64_t ring_gpu;   // its GPU address
static uint64_t ring_head;
// Overrun guard: every frame submit marks the ring head with its fence value (rn_ring_mark). Space before a mark is
// free again once that frame's fence signals; an allocation that would lap memory a frame still in flight may be
// reading waits for that frame instead of overwriting its argument buffers (which made effects explode under load).
typedef struct RingMark { void *event; uint64_t value, head; } RingMark;
#define NMARK 16
static RingMark marks[NMARK];
static uint32_t mark_first, mark_n;
static pthread_mutex_t mark_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t ring_limit = RING_SIZE;   // (__atomic builtins)   // allocations may run up to this absolute head
static uint32_t ring_frame;               // (__atomic builtins)   // counts the marks: a thread's chunk is one frame's
static void spill_mark(void *event, uint64_t value);
void rn_ring_mark(void *event, uint64_t value) {
    pthread_mutex_lock(&mark_mu);
    if (mark_n == NMARK) { mark_first = (mark_first + 1) % NMARK; mark_n--; }   // oldest dropped: limit stays where it was
    marks[(mark_first + mark_n++) % NMARK] = (RingMark){event, value, __atomic_load_n(&ring_head, __ATOMIC_RELAXED)};
    __atomic_add_fetch(&ring_frame, 1, __ATOMIC_RELAXED);
    spill_mark(event, value);
    // usage per frame, for the log
    static uint64_t last, peak; static uint32_t frames;
    uint64_t h = marks[(mark_first + mark_n - 1) % NMARK].head, used = h - last; last = h;
    if (used > peak) peak = used;
    if (frames % 600 == 0) { extern void rn_mem_report(void); rn_mem_report(); }
    if (++frames % 600 == 0) { RN_LOG("argument ring: peak %.1f MB per frame (ring %u MB)\n", peak / 1048576.0, RING_SIZE >> 20); peak = 0; }
    pthread_mutex_unlock(&mark_mu);
}
static void ring_wait(uint64_t need) {   // until allocations up to absolute head `need` can't overwrite in-flight work
    pthread_mutex_lock(&mark_mu);
    while (need > __atomic_load_n(&ring_limit, __ATOMIC_RELAXED)) {
        if (!mark_n) break;   // nothing submitted to wait for: one frame alone fills the ring (the caller overflows)
        RingMark *m = &marks[mark_first];
        id<MTLSharedEvent> ev = RN_OBJ(id<MTLSharedEvent>, m->event);
        if (ev.signaledValue < m->value) {
            static _Atomic uint32_t waits; if (waits++ % 100 == 0) RN_LOG("argument ring: waiting for the GPU (%u times)\n", waits);
            uint64_t t0_w = rn_now();
            bool got = [ev waitUntilSignaledValue:m->value timeoutMS:1000];
            rn_wait_add(RN_WAIT_RING, rn_now() - t0_w);
            if (!got) { RN_LOG("argument ring: GPU wait timed out\n"); break; }
        }
        __atomic_store_n(&ring_limit, m->head + RING_SIZE, __ATOMIC_RELAXED);
        mark_first = (mark_first + 1) % NMARK; mark_n--;
    }
    pthread_mutex_unlock(&mark_mu);
}
// Overflow: a frame whose argument buffers don't fit in the ring (the Icon of Sin's arena draws some 36,000 times a
// frame) used to lap itself: with no older frame to wait for, the ring handed out memory the same frame's earlier
// draws still pointed at, the GPU read addresses out of the overwritten buffers and faulted, and Metal then ignored
// every later command buffer (the game froze). Such a frame now takes the rest of its argument buffers from overflow
// buffers, made when first needed and free again once the frame that used them has run on the GPU.
#define SPILL_SIZE (64u << 20)
#define NSPILL 16
typedef struct Spill { id<MTLBuffer> buf; uint64_t gpu, used; void *event; uint64_t value; int state; uint32_t idle; } Spill;   // state: 0 free, 1 this frame's, 2 in flight
static Spill spills[NSPILL];
static int spill_cur = -1;
static bool spilling;   // (__atomic builtins)   // this frame has outgrown the ring
static pthread_mutex_t spill_mu = PTHREAD_MUTEX_INITIALIZER;
static bool spill_alloc(uint32_t size, uint8_t **cpu, id<MTLBuffer> __unsafe_unretained *buf, uint64_t *at) {
    pthread_mutex_lock(&spill_mu);
    Spill *s = spill_cur >= 0 ? &spills[spill_cur] : NULL;
    if (!s || s->used + size > SPILL_SIZE) {
        s = NULL;
        for (int i = 0; i < NSPILL && !s; i++) {
            Spill *c = &spills[i];
            if (c->buf && c->state == 2 && RN_OBJ(id<MTLSharedEvent>, c->event).signaledValue >= c->value) c->state = 0;
            if (c->buf && c->state == 0) s = c;
        }
        for (int i = 0; i < NSPILL && !s; i++) if (!spills[i].buf) {
            s = &spills[i];
            s->buf = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:SPILL_SIZE options:MTLResourceStorageModeShared |
                      MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
            if (!s->buf) { s = NULL; break; }
            s->buf.label = @"argument buffers (overflow)";
            s->gpu = s->buf.gpuAddress;
            rn_resident((__bridge void *)s->buf, true);
            RN_LOG("argument ring: a frame needs more than %u MB: overflow buffer %d (%u MB)\n", RING_SIZE >> 20, i + 1, SPILL_SIZE >> 20);
        }
        if (!s) { pthread_mutex_unlock(&spill_mu); return false; }
        s->used = 0; s->state = 1; s->idle = 0; spill_cur = (int)(s - spills);
    }
    *at = s->used; s->used += size; *buf = s->buf; *cpu = ((uint8_t *)rn_contents(s->buf)) + *at;
    pthread_mutex_unlock(&spill_mu);
    return true;
}
// a frame was submitted: its overflow buffers are in flight until its fence signals; ones unused for a while go
static void spill_mark(void *event, uint64_t value) {
    pthread_mutex_lock(&spill_mu);
    for (int i = 0; i < NSPILL; i++) {
        Spill *s = &spills[i];
        if (!s->buf) continue;
        if (s->state == 1) { s->state = 2; s->event = event; s->value = value; s->idle = 0; }
        else if (s->state == 2 && RN_OBJ(id<MTLSharedEvent>, s->event).signaledValue >= s->value) s->state = 0;
        if (s->state == 0 && ++s->idle > 600) { rn_resident((__bridge void *)s->buf, false); s->buf = nil; }
    }
    spill_cur = -1;
    __atomic_store_n(&spilling, false, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&spill_mu);
}
// size bytes of argument buffer memory: the buffer it is in (the ring, or an overflow buffer) and the offset there
static uint64_t ring_alloc_shared(uint32_t size, uint8_t **cpu, id<MTLBuffer> __unsafe_unretained *buf) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ring = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:RING_SIZE options:MTLResourceStorageModeShared |
                MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
        ring.label = @"argument buffers";
        ring_gpu = ring.gpuAddress;
        rn_resident((__bridge void *)ring, true);
    });
    size = (size + 255) & ~255u;
    uint64_t at;
    if (__atomic_load_n(&spilling, __ATOMIC_RELAXED) && spill_alloc(size, cpu, buf, &at)) return at;
    for (;;) {
        uint64_t h = __atomic_load_n(&ring_head, __ATOMIC_RELAXED), o = h % RING_SIZE;
        uint64_t n = o + size > RING_SIZE ? h + (RING_SIZE - o) + size : h + size;
        if (n > __atomic_load_n(&ring_limit, __ATOMIC_RELAXED)) {
            ring_wait(n);
            if (n > __atomic_load_n(&ring_limit, __ATOMIC_RELAXED)) {   // nothing left to wait for: this frame alone fills the ring
                __atomic_store_n(&spilling, true, __ATOMIC_RELAXED);
                if (spill_alloc(size, cpu, buf, &at)) return at;
                static int said; if (said++ < 4) RN_LOG("argument ring: no overflow buffer left: a frame overwrites its own argument buffers\n");
                __atomic_store_n(&ring_limit, n, __ATOMIC_RELAXED);
            }
        }
        if (__atomic_compare_exchange_n(&ring_head, &h, n, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { at = (n - size) % RING_SIZE; break; }
    }
    *cpu = ((uint8_t *)rn_contents(ring)) + at;
    *buf = ring;
    return at;
}
// Each thread carves its argument buffers out of its own chunk of the ring, so the draw threads don't all fight over
// ring_head (an atomic every draw). A chunk is dropped at the next frame mark: a thread that draws little would
// otherwise still be writing into its chunk after the ring has come round and handed that memory out again.
#define RING_CHUNK (256u << 10)
static uint64_t ring_alloc(uint32_t size, uint8_t **cpu, id<MTLBuffer> __unsafe_unretained *buf) {
    static __thread uint64_t at, end; static __thread uint8_t *base; static __thread uint32_t frame;
    static __thread id<MTLBuffer> __unsafe_unretained chunk_buf;
    size = (size + 255) & ~255u;
    if (size > RING_CHUNK / 4) return ring_alloc_shared(size, cpu, buf);
    uint32_t f = __atomic_load_n(&ring_frame, __ATOMIC_RELAXED);
    if (!base || at + size > end || frame != f) { at = ring_alloc_shared(RING_CHUNK, &base, &chunk_buf); end = at + RING_CHUNK; base -= at; frame = f; }
    *cpu = base + at; *buf = chunk_buf;
    uint64_t r = at; at += size;
    return r;
}
static uint64_t ring_address(id<MTLBuffer> __unsafe_unretained buf, uint64_t at) { return (buf == ring ? ring_gpu : buf.gpuAddress) + at; }

uint64_t rn_accel_rid(void *accel, void **mtl);   // rn_rt.m
// Empty descriptor slots. Vulkan lets a shader hold a descriptor it never reads, and PC drivers shrug at a
// read of an empty one (a UI quad whose texture index names a bindless slot not filled yet); on Apple GPUs a null
// handle in an argument buffer faults the GPU ("MMU interrupt"), which the queue reports as a hang. Empty slots get
// placeholders instead: a 1x1 texture, 1 MB of zeroes, a default sampler. RT_RN_NULL_SLOTS=1: leave them 0
static uint64_t nil_tex, nil_buf, nil_smp;
static void nil_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (getenv("RT_RN_NULL_SLOTS")) return;
        id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td.storageMode = MTLStorageModePrivate;
        td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = [d newTextureWithDescriptor:td];
        id<MTLBuffer> b = [d newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new]; sd.supportArgumentBuffers = YES;
        id<MTLSamplerState> sm = [d newSamplerStateWithDescriptor:sd];
        if (t) { rn_resident((__bridge void *)t, true); nil_tex = t.gpuResourceID._impl; CFBridgingRetain(t); }
        if (b) { rn_resident((__bridge void *)b, true); nil_buf = b.gpuAddress; CFBridgingRetain(b); }
        if (sm) { nil_smp = sm.gpuResourceID._impl; CFBridgingRetain(sm); }
        rn_resident_commit();
        RN_LOG("empty descriptor slots: placeholders (texture %d, buffer %d, sampler %d)\n", t != nil, b != nil, sm != nil);
    });
}
static uint64_t buffer_address(const RnSlot *s) {
    if (s->type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)   // an argument buffer holds its resource ID
        { void *m; return rn_accel_rid(s->obj, &m); }
    RnBuffer *b = s->obj;
    if (!b || !b->mtl) return nil_buf;
    id<MTLBuffer> __unsafe_unretained m = (__bridge id<MTLBuffer>)b->mtl;
    if (b->gpu_of != b->mtl) { b->gpu = m.gpuAddress; b->gpu_of = b->mtl; }
    return b->gpu + b->offset + s->offset;
}
static uint64_t texture_id(const RnSlot *s) {
    RnImageView *v = s->obj;
    if (!v || !v->tex) return nil_tex;
    id<MTLTexture> __unsafe_unretained t = (__bridge id<MTLTexture>)v->tex;
    if (v->rid_of != v->tex) { v->rid = t.gpuResourceID._impl; v->rid_of = v->tex; }
    return v->rid;
}
static uint64_t sampler_id(const RnSlot *s) {
    RnSampler *sm = s->sampler;
    if (!sm || !sm->mtl) return nil_smp;
    if (sm->rid_of != sm->mtl) { sm->rid = ((__bridge id<MTLSamplerState>)sm->mtl).gpuResourceID._impl; sm->rid_of = sm->mtl; }
    return sm->rid;
}

// Each shader binding that is given a minimum / maximum sampler, once: with RT_RN_MINMAX_TRACE=1 all of them (the
// list tools/minmax_samplers.txt is made from), and on a GPU whose shaders reduce (rn_minmax_emulated) the ones in a
// shader that can't, which then draws as if the sampler averaged
static void minmax_trace(const RnShaderInfo *si, uint32_t s, const RnField *fl, const RnSlot *sl, uint32_t n) {
    static int on = -1;
    if (on < 0) on = getenv("RT_RN_MINMAX_TRACE") != NULL;
    for (uint32_t k = 0; k < n; k++) {
        RnSampler *sm = sl[k].sampler;
        if (!sm || !sm->reduce) continue;
        bool uncovered = !si->minmax && rn_minmax_emulated();
        if (!on && !uncovered) continue;
        static uint64_t seen[256]; static int nseen; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
        uint64_t key = si->hash ^ ((uint64_t)s << 56) ^ ((uint64_t)fl->binding << 40) ^ ((uint64_t)k << 32) ^ sm->reduce;
        pthread_mutex_lock(&mu);
        bool fresh = true;
        for (int i = 0; i < nseen && fresh; i++) fresh = seen[i] != key;
        if (fresh && nseen < 256) seen[nseen++] = key;
        pthread_mutex_unlock(&mu);
        if (fresh) RN_LOG("minmax: shader %016llx set %u binding %u element %u: %s sampler (filter %d/%d, mip %d, address %d)%s\n",
                          (unsigned long long)si->hash, s, fl->binding, k, sm->reduce == 1 ? "minimum" : "maximum",
                          sm->ci.minFilter, sm->ci.magFilter, sm->ci.mipmapMode, sm->ci.addressModeU,
                          uncovered ? ": not in tools/minmax_samplers.txt, averaged on this GPU" : "");
    }
}

// encode the fields of set s into an argument buffer (everything is resident: nothing to declare on the encoder).
// Every field element is written (missing ones as 0), so the buffer needs no clearing first.
static void encode_set(uint8_t *cpu, uint32_t cap, const RnShaderInfo *si, uint32_t s, RnSet *set) {
    const RnSetLayout *l = set->layout;
    nil_init();
    for (uint32_t f = 0; f < si->nfield; f++) {
        const RnField *fl = &si->field[f];
        if (fl->set != s) continue;
        uint64_t *out = (uint64_t *)(cpu + fl->offset);
        uint32_t base = rn_slot_of(l, fl->binding, 0, set->nslot), k = 0;
        uint32_t count = fl->count ? fl->count : base != UINT32_MAX ? MAX(set->nslot - base, 1u) : 1;   // 0: runtime-sized
        if ((uint64_t)fl->offset + 8ull * count > cap) {   // never past the argument buffer (a set that changed size under the draw, or a layout the sizing missed)
            static _Atomic int said;
            if (said++ < 12) RN_LOG("encode_set: shader %016llx set %u field %u (kind %c binding %u count %u) at %u needs %u elements, buffer holds %u bytes (set %p: %u slots, base %u, size %u, unsized field %u)\n",
                                    (unsigned long long)si->hash, s, f, fl->kind, fl->binding, fl->count, fl->offset, count, cap, (void *)set, set->nslot, base, si->set_size[s], si->set_unsized[s]);
            count = fl->offset < cap ? (cap - fl->offset) / 8 : 0;
        }
        if (base != UINT32_MAX) {
            uint32_t n = MIN(count, set->nslot - base);   // as the per-element lookup bounded it
            const RnSlot *sl = &set->slot[base];
            switch (fl->kind) {
            case 'b': case 'B': for (; k < n; k++) out[k] = buffer_address(&sl[k]); break;
            case 's': minmax_trace(si, s, fl, sl, n); for (; k < n; k++) out[k] = sampler_id(&sl[k]); break;
            case 'c': for (; k < n; k++) { extern uint64_t rn_accel_ci(void *); uint64_t a = sl[k].type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR ? rn_accel_ci(sl[k].obj) : 0; out[k] = a ? a : nil_buf; } break;
            default: for (; k < n; k++) out[k] = texture_id(&sl[k]); break;
            }
        }
        uint64_t none = fl->kind == 'b' || fl->kind == 'B' || fl->kind == 'c' ? nil_buf : fl->kind == 's' ? nil_smp : nil_tex;
        for (; k < count; k++) out[k] = none;
    }
}
// the bytes set s takes for this set: the shader's layout, with a runtime-sized array (the bindless tables, which
// SPIRV-Cross declares with one element) as long as the bound set's binding is (its variable descriptor count)
static uint32_t set_bytes(const RnShaderInfo *si, uint32_t s, const RnSet *set) {
    if (!set || !si->set_unsized[s]) return si->set_size[s];
    const RnField *fl = &si->field[si->set_unsized[s] - 1];
    uint32_t base = rn_slot_of(set->layout, fl->binding, 0, set->nslot);
    uint32_t n = base != UINT32_MAX ? MAX(set->nslot - base, 1u) : 1;
    return MAX(si->set_size[s], fl->offset + 8 * n);
}

// Large sets (the engine's bindless texture table: tens of thousands of textures) keep one argument buffer each,
// re-encoded when the set changes; their resources are reached through the residency set (rn_resident).
#define BIG_SET 4096
typedef struct BigSet { RnSet *set; uint64_t sig, version, used; void *buf; uint32_t size; } BigSet;
static uint32_t set_bytes(const RnShaderInfo *si, uint32_t s, const RnSet *set);
#define NBIG 512
static BigSet big[NBIG];
// bumped (under big_mu) whenever a cached buffer is retired: the per-thread caches drop what they hold, since a
// retired buffer is freed later and its memory can come back as another set's table
static uint64_t big_epoch, big_clock;
static pthread_mutex_t big_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t set_sig(const RnShaderInfo *si, uint32_t s) {
    if (si->set_sig[s]) return si->set_sig[s];
    uint64_t h = 0xcbf29ce484222325ull ^ si->set_size[s];
    for (uint32_t f = 0; f < si->nfield; f++) if (si->field[f].set == s) {
        const RnField *fl = &si->field[f];
        uint64_t v = (uint64_t)fl->binding | (uint64_t)fl->kind << 16 | (uint64_t)fl->offset << 24 | (uint64_t)fl->count << 44;
        h = (h ^ v) * 0x100000001b3ull;
    }
    ((RnShaderInfo *)si)->set_sig[s] = h | 1;   // never 0
    return h | 1;
}
// A replaced big set's buffer is still named, by address, in command buffers that are recorded or in flight (draws,
// and every trace: its hit shaders' sets), and held unretained by draws on other threads until they bind it. It stays
// resident and alive until all of those have run (rn_defer_retire); releasing it after a fixed number of later
// replacements freed tables a recorded trace still pointed at whenever the bindless set changed (texture streaming).
_Atomic uint64_t rn_big_ns, rn_big_n, rn_big_bytes;   // (the frame report, rn_debug.m: what re-encoding the bindless tables costs)
static void *big_set_locked(const RnShaderInfo *si, uint32_t s, RnSet *set, uint64_t sig, uint64_t *version);
// Per-thread cache in front of the shared table: the same few bindless sets are bound draw after draw, so a draw
// finds its buffer without the lock while the set's version is unchanged (a buffer replaced meanwhile stays alive in
// the retire ring until long after any draw that looked it up has bound it).
static void *big_set(const RnShaderInfo *si, uint32_t s, RnSet *set) {
    uint64_t sig = set_sig(si, s) ^ (uint64_t)set_bytes(si, s, set) << 1, ver = __atomic_load_n(&set->version, __ATOMIC_ACQUIRE);
    uint64_t ep = __atomic_load_n(&big_epoch, __ATOMIC_ACQUIRE);
    static __thread struct { RnSet *set; uint64_t sig, version, epoch; void *buf; } tc[8];
    static __thread uint32_t next;
    for (int i = 0; i < 8; i++) if (tc[i].set == set && tc[i].sig == sig && tc[i].version == ver && tc[i].epoch == ep) return tc[i].buf;
    uint64_t v; void *b = big_set_locked(si, s, set, sig, &v);
    ep = __atomic_load_n(&big_epoch, __ATOMIC_ACQUIRE);
    tc[next % 8].set = set; tc[next % 8].sig = sig; tc[next % 8].version = v; tc[next % 8].epoch = ep; tc[next % 8].buf = b; next++;
    return b;
}
static void *big_set_locked(const RnShaderInfo *si, uint32_t s, RnSet *set, uint64_t sig, uint64_t *version) {
    pthread_mutex_lock(&big_mu);
    BigSet *e = NULL, *lru = &big[0];
    for (int i = 0; i < NBIG && !e; i++) {
        if (big[i].set == set && big[i].sig == sig) e = &big[i];
        else if (lru->set && (!big[i].set || big[i].used < lru->used)) lru = &big[i];
    }
    if (!e) {
        e = lru;
        if (e->buf) { rn_defer_retire(e->buf); e->buf = NULL; __atomic_add_fetch(&big_epoch, 1, __ATOMIC_RELEASE); }
        uint32_t size = set_bytes(si, s, set);
        id<MTLBuffer> b = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:size options:MTLResourceStorageModeShared |
                           MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
        *e = (BigSet){set, sig, ~0ull, 0, RN_RETAIN(b), size};
        rn_resident(e->buf, true);
    }
    if (e->version != set->version) {
        if (e->version != ~0ull) {
            // command buffers recorded or in flight read the old table: the new one is encoded into a fresh buffer
            rn_defer_retire(e->buf); e->buf = NULL; __atomic_add_fetch(&big_epoch, 1, __ATOMIC_RELEASE);
            e->buf = RN_RETAIN([RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:e->size options:MTLResourceStorageModeShared |
                                MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked]);
            rn_resident(e->buf, true);
        }
        e->version = set->version;
        uint64_t t0 = rn_now();
        encode_set(rn_contents(RN_OBJ(id<MTLBuffer>, e->buf)), e->size, si, s, set);
        rn_big_ns += rn_now() - t0; rn_big_n++; rn_big_bytes += e->size;
    }
    e->used = ++big_clock;
    void *b = e->buf;
    *version = e->version;
    pthread_mutex_unlock(&big_mu);
    return b;
}

// a stage's argument buffers: each set it uses, encoded and bound at the shader's buffer index

// rn_debug.m: a dispatch recorded after builds in the same command buffer: what its shader may write
static void order_writes(RnCmd *cmd, const RnShaderInfo *si, RnSet **sets, uint32_t nset) {
    for (uint32_t f = 0; f < si->nfield; f++) {
        const RnField *fl = &si->field[f];
        if (fl->kind != 'B' && fl->kind != 'w') continue;
        RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
        uint32_t base = set ? rn_slot_of(set->layout, fl->binding, 0, set->nslot) : UINT32_MAX;
        if (base == UINT32_MAX) continue;
        uint32_t count = fl->count ? fl->count : set->nslot - base;
        for (uint32_t k = 0; k < count && base + k < set->nslot && cmd->beside; k++) {
            const RnSlot *sl = &set->slot[base + k];
            if (!sl->obj) continue;
            if (fl->kind == 'B') rn_order_dispatch_writes(cmd, ((RnBuffer *)sl->obj)->mtl);
            else if (((RnImageView *)sl->obj)->magic == RN_VIEW_MAGIC) rn_order_dispatch_writes(cmd, ((RnImageView *)sl->obj)->tex);
        }
    }
}
static void bind_sets(id<MTLCommandEncoder> __unsafe_unretained e, void **tabs, const RnShaderInfo *si, int stage, RnSet **sets, uint32_t nset) {
    for (uint32_t s = 0; s < RN_SETS; s++) {
        if (si->set_index[s] < 0 || !si->set_size[s]) continue;
        RnSet *set = s < nset ? sets[s] : NULL;
        id<MTLBuffer> __unsafe_unretained buf; uint64_t at = 0;   // owned by the ring / big-set cache: no retain per draw
        uint32_t size = set_bytes(si, s, set);
        if (set && size > BIG_SET) buf = (__bridge id<MTLBuffer>)big_set(si, s, set);
        else {
            uint8_t *cpu; at = ring_alloc(size, &cpu, &buf);
            if (!si->set_gaps[s]) {   // fields the reflection couldn't map still take space: those bytes must read 0
                uint64_t covered = 0;
                for (uint32_t f = 0; f < si->nfield; f++) if (si->field[f].set == s) covered += 8ull * si->field[f].count;
                ((RnShaderInfo *)si)->set_gaps[s] = covered == si->set_size[s] && !si->set_unsized[s] ? 1 : 2;
            }
            if (!set || si->set_gaps[s] == 2) memset(cpu, 0, size);
            if (set) encode_set(cpu, size, si, s, set);
        }
        rn_bind_address((__bridge void *)e, tabs, stage, ring_address(buf, at), (uint32_t)si->set_index[s]);
    }
}

// rn_rt.m: argument buffer memory (GPU address), and one shader's set encoded there for a trace
// (rn_ring_buffer: the buffer this thread's last rn_ring_gpu memory is in)
static __thread id<MTLBuffer> __unsafe_unretained ring_last;
uint64_t rn_ring_gpu(uint32_t size, uint8_t **cpu) { id<MTLBuffer> __unsafe_unretained b; uint64_t at = ring_alloc(size, cpu, &b); ring_last = b; return ring_address(b, at); }
void *rn_ring_buffer(void) { return (__bridge void *)(ring_last ?: ring); }
uint64_t rn_rt_set(void *encp, const RnShaderInfo *si, uint32_t s, RnSet *set) {
    (void)encp;
    if (s >= RN_SETS || !si->set_size[s]) return 0;
    uint32_t size = set_bytes(si, s, set);
    if (set && size > BIG_SET) {
        id<MTLBuffer> __unsafe_unretained b = (__bridge id<MTLBuffer>)big_set(si, s, set);
        return b.gpuAddress;
    }
    uint8_t *cpu; id<MTLBuffer> __unsafe_unretained rb;
    uint64_t at = ring_alloc(size, &cpu, &rb);
    memset(cpu, 0, size);
    if (set) encode_set(cpu, size, si, s, set);
    return ring_address(rb, at);
}

static struct { _Atomic uint64_t draws, no_enc, no_pipe; } st;

// dry run (RT_RN_DRY=1): the game runs as usual but no draw, dispatch or ray tracing work reaches the GPU (copies,
// clears and presents still do), so nothing it encodes can hang the GPU; every pipeline's bindings and every
// dispatch's size are checked instead, and problems are logged ("check NAME: ..." and "dry: ..." lines)
bool rn_dry(void) {
    static int dry = -1;
    if (dry < 0) {
        const char *e = getenv("RT_RN_DRY"); dry = e && e[0] && strcmp(e, "0");
        if (dry) RN_LOG("dry run: no draws, dispatches or ray tracing reach the GPU; bindings and dispatch sizes are checked\n");
    }
    return dry;
}

// debugging: RT_RN_CHECK_SETS=name1,name2 checks every texture the named pipelines' shaders can read (even when the
// skip file skips their draws): a destroyed view still in a set, a view without a texture, or a texture whose memory
// is not resident (on Metal 4 any of these can fault or hang the GPU). In a dry run every pipeline is checked: its
// first 8 uses, then every 4096th, logged only when something is wrong (in detail for its first 3 such checks)
static void check_sets(RnPipeline *p, RnSet **sets, uint32_t nset, const RnCmd *pass) {
    static const char *list; static int init;
    if (!init) { list = getenv("RT_RN_CHECK_SETS"); init = 1; }
    bool named = false;
    if (list) {
        size_t ln = strlen(p->name); const char *f = strstr(list, p->name);
        while (f && ((f != list && f[-1] != ',') || (f[ln] && f[ln] != ','))) f = strstr(f + 1, p->name);
        named = f != NULL;
    }
    bool dry = !named && rn_dry();
    if (!named && !dry) return;
    if (named) { static _Atomic int checks; if (checks++ > 400) return; }
    if (dry) {
        uint32_t n = p->dry_uses++;
        if (!n) RN_LOG("dry: first use of %s\n", p->name);   // (so a log shows how far the game got)
        if (n >= 8 && n % 4096) return;
    }
    bool loud = named || p->dry_bad < 3;
    uint32_t feedback = 0;
    uint32_t total = 0, empty = 0, unbound = 0, dead = 0, notex = 0, absent = 0;
    uint32_t nbuf = 0, nobuf = 0, nomtl = 0, unres = 0, sparse = 0, oob = 0, nsamp = 0, nosamp = 0;
    for (int k = 0; k < RN_STAGES; k++) {
        const RnShaderInfo *si = p->stage[k];
        for (uint32_t fi = 0; si && fi < si->nfield; fi++) {
            const RnField *fl = &si->field[fi];
            RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
            uint32_t base = set ? rn_slot_of(set->layout, fl->binding, 0, set->nslot) : UINT32_MAX;
            if (fl->kind == 's') {
                nsamp++;
                if (base == UINT32_MAX || !set->slot[base].sampler) { if (nosamp++ < 4 && loud) RN_LOG("check %s: set %u binding %u: no sampler\n", p->name, fl->set, fl->binding); }
                continue;
            }
            if (fl->kind == 'b' || fl->kind == 'B') {
                nbuf++;
                if (base == UINT32_MAX) { if (nobuf++ < 4 && loud) RN_LOG("check %s: set %u binding %u: no buffer slot\n", p->name, fl->set, fl->binding); continue; }
                const RnSlot *sl = &set->slot[base]; RnBuffer *bf = sl->obj;
                if (!bf) { if (nobuf++ < 4 && loud) RN_LOG("check %s: set %u binding %u: empty buffer slot\n", p->name, fl->set, fl->binding); continue; }
                if (!bf->mtl) { if (nomtl++ < 4 && loud) RN_LOG("check %s: set %u binding %u: buffer %p without a Metal buffer (size %llu, sparse %d)\n", p->name, fl->set, fl->binding, (void *)bf, (unsigned long long)bf->size, bf->sparse); continue; }
                if (bf->sparse || bf->sparse_binding) sparse++;
                if (bf->unres) { if (unres++ < 4 && loud) RN_LOG("check %s: set %u binding %u: sparse buffer with nothing bound (size %llu)\n", p->name, fl->set, fl->binding, (unsigned long long)bf->size); }
                id<MTLBuffer> m = (__bridge id<MTLBuffer>)bf->mtl;
                if (bf->offset + sl->offset > m.length) { if (oob++ < 4 && loud) RN_LOG("check %s: set %u binding %u: offset 0x%llx past the buffer (0x%lx)\n", p->name, fl->set, fl->binding, (unsigned long long)(bf->offset + sl->offset), (unsigned long)m.length); }
                void *alloc = m.heap ? (__bridge void *)m.heap : (__bridge void *)m;
                if (!bf->sparse && !rn_resident_has(alloc)) { if (absent++ < 4 && loud) RN_LOG("check %s: set %u binding %u: buffer not resident\n", p->name, fl->set, fl->binding); }
                continue;
            }
            if (fl->kind != 't' && fl->kind != 'w') continue;
            if (base == UINT32_MAX) {   // (a single image the shader reads with nothing there: a real problem)
                if (fl->count == 1) { if (unbound++ < 4 && loud) RN_LOG("check %s: set %u binding %u: no image slot\n", p->name, fl->set, fl->binding); }
                else empty++;
                continue;
            }
            uint32_t n = fl->count ? MIN(fl->count, set->nslot - base) : set->nslot - base;
            for (uint32_t e = 0; e < n; e++) {
                RnImageView *v = set->slot[base + e].obj; total++;
                if (!v) {
                    if (fl->count == 1) { if (unbound++ < 4 && loud) RN_LOG("check %s: set %u binding %u: empty image slot\n", p->name, fl->set, fl->binding); }
                    else empty++;
                    continue;
                }
                if (v->magic != RN_VIEW_MAGIC) { if (dead++ < 4 && loud) RN_LOG("check %s: set %u binding %u [%u]: destroyed view %p\n", p->name, fl->set, fl->binding, e, (void *)v); continue; }
                if (!v->tex) { if (notex++ < 4 && loud) RN_LOG("check %s: set %u binding %u [%u]: view without a texture (format %d)\n", p->name, fl->set, fl->binding, e, v->ci.format); continue; }
                id<MTLTexture> t = (__bridge id<MTLTexture>)v->tex;
                id<MTLTexture> root = t.parentTexture ?: t;
                // a texture the shader writes that the render pass also draws into (undefined on Metal; can hang)
                for (int a = 0; pass && fl->kind == 'w' && a < 10; a++)
                    if (pass->rt_att[a] && pass->rt_att[a] == (__bridge void *)root) {
                        if (feedback++ < 4 && loud) RN_LOG("check %s: set %u binding %u: writes %s %u of its own render pass (%lux%lu fmt %lu)\n", p->name, fl->set, fl->binding,
                            a < 8 ? "color" : a == 8 ? "depth" : "stencil", a < 8 ? a : 0, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat);
                    }
                void *alloc = root.heap ? (__bridge void *)root.heap : (__bridge void *)root;
                if (!rn_resident_has(alloc)) { if (absent++ < 4 && loud) RN_LOG("check %s: set %u binding %u [%u]: not resident (%lux%lu fmt %lu, %s)\n", p->name, fl->set, fl->binding, e,
                    (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat, root.heap ? "heap" : "texture"); }
            }
        }
    }
    uint32_t bad = feedback + unbound + dead + notex + nobuf + nomtl + unres + oob + nosamp + absent;
    if (dry && !bad) return;
    if (dry && p->dry_bad++ >= 3) return;
    RN_LOG("check %s: %u written render targets; %u textures (%u empty, %u single ones unbound, %u destroyed, %u without texture); %u buffers (%u missing, %u without Metal, %u sparse, %u unbound sparse, %u out of range); %u samplers (%u missing); %u not resident\n",
           p->name, feedback, total, empty, unbound, dead, notex, nbuf, nobuf, nomtl, sparse, unres, oob, nsamp, nosamp, absent);
}

// one draw, as an engine draw body has worked it out (the bodies keep the same fields at different frame offsets)
typedef struct Draw {
    uint64_t ctx;
    RnPipeline *pipe;
    uint64_t args;          // the draw record: +0x04 vertex base offset, +0x10 vertex buffer, +0x6c index offset,
                            // +0x78 index buffer, +0x104 index count
    uint64_t vb_offsets;    // first..first+nvb-1 offsets (8 bytes each), already biased by +0x04
    int32_t first, nvb;
    bool indirect, index32;
    uint64_t push;          // prog+0x26c0 dwords
    uint64_t sets; uint32_t nset;
    RnBuffer *ib; uint64_t ib_off;        // set: the index buffer instead of the record's
    RnBuffer *ind; uint64_t ind_off;      // set: an indirect draw ({count, instances, first, vertex offset, first instance})
    bool ind_own;                         // ind is a copy of ours (indirect count draws): its records are checked already
    uint32_t ind_reps;                    // that many records in a row, one draw each (0: 1)
    void *icb; uint64_t icb_range;        // set: the records were encoded into this indirect command buffer; the range to run is at that address
    uint32_t npush;                       // push constant dwords at push
    uint32_t instances, first_instance;   // direct draws (0 instances: 1)
    uint8_t pflags;                       // prog+0x8d8: 0x20 / 0x40: the push values start with one / two GPU addresses
    // Indy's MOTOR (rn_vk_draw_indexed): Vulkan binds instead of the engine's draw record
    RnBuffer *const *vbs;                 // set: binding first+i reads vbs[i] (each binding its own buffer), not args+0x10
    int32_t base_vertex;                  // vkCmdDrawIndexed's vertexOffset
    bool dyn_raster; int cull; bool ccw;  // set: cull mode and winding from vkCmdSetCullModeEXT / vkCmdSetFrontFaceEXT
} Draw;

// id Tech 8's draw context (the draw bodies' rbx): the command buffer holder, dynamic state the bodies hand to the API
enum {
    DCTX_CMD = 0x1e8,        // -> VkCommandBuffer
    DCTX_STATE = 0x270,      // bit 12 depth bias, bits 20..27 stencil reference, 28..35 stencil compare / write mask
    DCTX_BIAS_SLOPE = 0x27c, DCTX_BIAS_CONST = 0x280,
    DCTX_SCISSOR = 0x4d0,    // x y w h
    DCTX_VIEWPORT = 0x4e0,   // x y w h (ints; depth 0..1)
};

// The GPU addresses a draw or dispatch hands its shaders in its push constants (id Tech 8: ctx+0x220 when prog+0x8d8
// has 0x20, then ctx+0x2f0 when it has 0x40; the shaders read their view and pass constants straight through them).
// An address in no live buffer faults the GPU. Logged once per pipeline and address: which, and its value.
extern bool rn_bda_live(uint64_t a, uint64_t *off, uint64_t *len);
static bool check_push_addresses(RnPipeline *p, uint8_t pflags, uint64_t push) {
    const char *name = p->name;
    bool ok = true; uint32_t at = 0;
    for (int k = 0; k < 2; k++) {
        if (!(pflags & (k ? 0x40 : 0x20))) continue;
        uint64_t a = rd64(push + 4ull * at), off = 0, len = 0; at += 2;
        if (rn_bda_live(a, &off, &len)) continue;
        ok = false;
        if (!(atomic_fetch_or(&p->addr_said, (uint8_t)(1 << k)) & (1 << k))) RN_LOG("push address: %s: address %d (ctx+0x%x) is 0x%llx, in no live buffer handed out\n", name, k, k ? 0x2f0 : 0x220, (unsigned long long)a);
    }
    return ok;
}

// dry run: what this draw would ask of the GPU: over 2^26 vertices (indices x instances), indices past the index
// buffer, or an indirect record that is missing or past its buffer, is logged (3 times a pipeline). Indirect records
// the GPU writes cannot be read here (they are 0 until it does)
static void dry_draw(const Draw *d) {
    RnPipeline *p = d->pipe;
    RnBuffer *ib = d->ib ? d->ib : PTR(rd64(d->args + 0x78));
    uint32_t a[5] = {0}; const char *what = NULL; bool known = true;
    if (d->ind) {
        if (!d->ind->mtl) what = "indirect buffer without a Metal buffer";
        else if (d->ind->offset + d->ind_off + 20 > ((__bridge id<MTLBuffer>)d->ind->mtl).length) what = "indirect record past the buffer";
        else if (d->ind->mem && d->ind->mem->map) memcpy(a, (const uint8_t *)d->ind->mem->map + d->ind->offset + d->ind_off, 20);
        else known = false;
    } else { a[0] = rd32(d->args + 0x104); a[1] = MAX(d->instances, 1u); }
    if (!what && known && (uint64_t)a[0] * MAX(a[1], 1u) > (1ull << 26)) what = "over 2^26 vertices";
    if (!what && known && ib && ib->mtl && a[0]) {
        uint64_t first = d->ind ? a[2] : 0, ioff = d->ib ? d->ib_off : d->indirect ? 0 : (uint64_t)(int64_t)(int32_t)rd32(d->args + 0x6c);
        if (ib->offset + ioff + (first + a[0]) * (d->index32 ? 4 : 2) > ((__bridge id<MTLBuffer>)ib->mtl).length) what = "indices past the index buffer";
    }
    if (what && p->dry_bad++ < 3)
        RN_LOG("dry: draw %s: %s (%u indices x %u instances, first %u%s)\n", p->name, what, a[0], a[1], a[2], d->ind ? ", indirect" : "");
    // the vertices its indices reach, against each per-vertex binding's buffer (where the indices can be read here)
    RnBuffer *vb = PTR(rd64(d->args + 0x10));
    if (!what && !d->ind && p->vb_mask && vb && vb->mtl && ib && ib->mtl && a[0]) {
        static _Atomic uint64_t seen, blind;
        uint64_t ioff = d->ib ? d->ib_off : d->indirect ? 0 : (uint64_t)(int64_t)(int32_t)rd32(d->args + 0x6c);
        const uint8_t *im = ib->mem && ib->mem->map ? (const uint8_t *)ib->mem->map + ib->offset + ioff : NULL;
        seen++;
        if (!im) { if (!blind++) RN_LOG("dry: draw %s: its index buffer cannot be read here (private memory): vertex reach unchecked\n", p->name); return; }
        uint32_t n = MIN(a[0], 1u << 20), mx = 0;
        for (uint32_t i = 0; i < n; i++) { uint32_t v = d->index32 ? ((const uint32_t *)im)[i] : ((const uint16_t *)im)[i]; if (v > mx) mx = v; }
        uint64_t len = ((__bridge id<MTLBuffer>)vb->mtl).length;
        for (int32_t i = 0; i < d->nvb && d->first + i < 16; i++) {
            uint32_t st_ = p->vb_stride[d->first + i]; if (!st_) continue;
            uint64_t off = vb->offset + rd64(d->vb_offsets + 8ull * i);
            if (off + (uint64_t)(mx + 1) * st_ > len && p->dry_bad++ < 3)
                RN_LOG("dry: draw %s: vertex %u of binding %d (stride %u, offset 0x%llx) is past its buffer (0x%llx bytes); %u indices, %d-bit\n",
                       p->name, mx, d->first + i, st_, (unsigned long long)off, (unsigned long long)len, a[0], d->index32 ? 32 : 16);
        }
    }
}

// Indirect draws whose records the GPU writes (particles, GPU-driven surfaces): a garbage record asks for millions of
// indices or a vertex offset far outside the buffers, and the fetch faults ("MMU interrupt"), which kills the
// command buffer and, repeated, the GPU. Each buffer indirect draws have read from is remembered (its 20-byte
// records, at the phase the draws use); before a render pass starts a kernel walks those records and zeroes the
// counts of any that are absurd. A buffer's first draw is skipped (its records were not checked for that pass).
// RT_RN_NO_DRAW_GUARD=1 turns it off.
typedef struct { RnBuffer *b; uint64_t addr; uint32_t n, phase; bool off; } IndBuf;
static IndBuf ind_bufs[8]; static uint32_t ind_n; static pthread_mutex_t ind_mu = PTHREAD_MUTEX_INITIALIZER;
static id<MTLBuffer> ind_stats;   // shared: [0] records zeroed so far, [1..5] the last one, [6] its index
static id<MTLComputePipelineState> ind_pso(void) {
    static id<MTLComputePipelineState> pso; static int tried;
    if (tried++) return pso;
    if (getenv("RT_RN_NO_DRAW_GUARD")) return nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "struct Stats { atomic_uint bad; uint last[5]; uint at; };\n"
        "kernel void rn_guard_draws(device uint *rec [[buffer(0)]], device Stats &st [[buffer(1)]], constant uint &n [[buffer(2)]],\n"
        "                           uint3 tid [[thread_position_in_grid]]) {\n"
        "  if (tid.x >= n) return;\n"
        "  device uint *r = rec + tid.x * 5u;\n"
        "  uint count = r[0], inst = r[1], first = r[2], fi = r[4]; int base = int(r[3]);\n"
        "  if (count == 0u || inst == 0u) return;\n"
        "  bool bad = count > (1u << 24) || inst > (1u << 20) || first > (3u << 30) || base > (1 << 28) || base < -(1 << 28);\n"
        "  if (!bad) return;\n"
        "  atomic_fetch_add_explicit(&st.bad, 1u, memory_order_relaxed);\n"
        "  for (uint i = 0u; i < 5u; i++) st.last[i] = r[i];\n"
        "  st.at = tid.x; r[0] = 0u; r[1] = 0u;\n"
        "}\n";
    NSError *e = nil;
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
    id<MTLFunction> f = [lib newFunctionWithName:@"rn_guard_draws"];
    pso = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
    if (pso) { ind_stats = [d newBufferWithLength:64 options:MTLResourceStorageModeShared]; rn_resident((__bridge void *)ind_stats, true); rn_resident_commit(); }
    RN_LOG("indirect draw guard: %s\n", pso ? "on" : e.localizedDescription.UTF8String);
    return pso;
}
// Indirect draws with a GPU-written count (vkCmdDrawIndexedIndirectCount: the GPU-driven world geometry). Metal has no
// such draw, so each call's records are copied, before the render pass starts, into a buffer of ours where the ones
// past the count (and absurd ones) draw nothing; the pass then issues all maxDrawCount indirect draws from the copy.
// A call is known by its buffers, offsets, maximum and the targets of the pass it is issued in (key: its copy is made
// before the passes that render to those, not before every pass); its first appearance draws nothing (no copy was
// made for that pass), and one not seen for 0.4 seconds is dropped.
typedef struct { RnBuffer *args, *cnt; uint64_t aoff, coff, used, key; uint32_t max; void *copy; RnBuffer fake; } CntDraw;
#define NCNT 1024
#define CNT_MAX 65536u
static CntDraw cnt_draws[NCNT]; static uint32_t cnt_n;
static id<MTLBuffer> cnt_stats;   // shared: what the copies let through (the kernel's CStats), logged every few seconds
static id<MTLComputePipelineState> cnt_pso(void) {
    static id<MTLComputePipelineState> pso; static int tried;
    if (tried++) return pso;
    if (getenv("RT_RN_NO_COUNT_DRAWS")) return nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "struct CStats { atomic_uint on, bad, cnt, idx, inst, fi, over, sum; uint last[5]; uint at, of, mx; };\n"
        "kernel void rn_count_draws(device const uint *rec [[buffer(0)]], device uint *dst [[buffer(1)]], device const uint *cnt [[buffer(2)]],\n"
        "                           constant uint &mx [[buffer(3)]], device CStats &st [[buffer(4)]], uint3 tid [[thread_position_in_grid]]) {\n"
        "  if (tid.x >= mx) return;\n"
        "  if (tid.x == 0u) { atomic_fetch_max_explicit(&st.cnt, cnt[0], memory_order_relaxed); if (cnt[0] > mx) atomic_fetch_add_explicit(&st.over, 1u, memory_order_relaxed); }\n"
        "  device const uint *r = rec + tid.x * 5u; device uint *d = dst + tid.x * 5u;\n"
        "  uint count = r[0], inst = r[1], first = r[2], fi = r[4]; int base = int(r[3]);\n"
        "  bool on = tid.x < min(cnt[0], mx) && !(count > (1u << 24) || inst > (1u << 20) || first > (3u << 30) || base > (1 << 28) || base < -(1 << 28));\n"
        "  d[0] = on ? count : 0u; d[1] = on ? inst : 0u; d[2] = on ? first : 0u; d[3] = on ? r[3] : 0u; d[4] = on ? fi : 0u;\n"
        "  if (tid.x >= min(cnt[0], mx)) return;\n"
        "  if (!on) { atomic_fetch_add_explicit(&st.bad, 1u, memory_order_relaxed); for (uint i = 0u; i < 5u; i++) st.last[i] = r[i]; st.at = tid.x; st.of = cnt[0]; st.mx = mx; return; }\n"
        "  if (count == 0u || inst == 0u) return;\n"
        "  atomic_fetch_add_explicit(&st.on, 1u, memory_order_relaxed); atomic_fetch_add_explicit(&st.sum, count * inst / 3u, memory_order_relaxed);\n"
        "  atomic_fetch_max_explicit(&st.idx, count, memory_order_relaxed); atomic_fetch_max_explicit(&st.inst, inst, memory_order_relaxed);\n"
        "  atomic_fetch_max_explicit(&st.fi, fi, memory_order_relaxed);\n"
        "}\n";
    NSError *e = nil;
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
    id<MTLFunction> f = [lib newFunctionWithName:@"rn_count_draws"];
    pso = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
    if (pso) { cnt_stats = [d newBufferWithLength:64 options:MTLResourceStorageModeShared]; rn_resident((__bridge void *)cnt_stats, true); rn_resident_commit(); }
    RN_LOG("indirect count draws: %s\n", pso ? "on" : e.localizedDescription.UTF8String);
    return pso;
}
// the copy this call draws from, in *out (false: none yet, or not supported: the call draws nothing). By value: the
// table is shared by the threads recording command buffers, and another's call can move the entry
static bool cnt_entry(RnBuffer *args, uint64_t aoff, RnBuffer *cnt, uint64_t coff, uint32_t max, uint64_t key, RnBuffer *out) {
    if (!cnt_pso() || !args || !cnt || !args->mtl || !cnt->mtl || !max) return false;
    if (max > CNT_MAX) { static _Atomic int said; if (!said++) RN_LOG("indirect count draws: a call of up to %u draws: only %u drawn\n", max, CNT_MAX); max = CNT_MAX; }
    if (aoff + 20ull * max > args->size || coff + 4 > cnt->size) { static _Atomic int said; if (said++ < 4) RN_LOG("indirect count draws: records or count past their buffers: skipped\n"); return false; }
    uint64_t now = rn_now(); bool r = false;
    pthread_mutex_lock(&ind_mu);
    for (uint32_t i = 0; i < cnt_n;) {   // (drop what the engine stopped drawing)
        if (now - cnt_draws[i].used > 400000000ull) { rn_defer_retire(cnt_draws[i].copy); cnt_draws[i] = cnt_draws[--cnt_n]; } else i++;
    }
    uint32_t i = 0; while (i < cnt_n && !(cnt_draws[i].args == args && cnt_draws[i].cnt == cnt && cnt_draws[i].aoff == aoff && cnt_draws[i].coff == coff && cnt_draws[i].max == max && cnt_draws[i].key == key)) i++;
    if (i < cnt_n) { cnt_draws[i].used = now; *out = cnt_draws[i].fake; r = true; }
    else if (cnt_n < NCNT) {
        id<MTLBuffer> b = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:20ull * max options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        if (b) {
            rn_resident((__bridge void *)b, true);
            CntDraw *c = &cnt_draws[cnt_n++];
            *c = (CntDraw){args, cnt, aoff, coff, now, key, max, RN_RETAIN(b), {0}};
            c->fake.size = 20ull * max; c->fake.mtl = c->copy;
            static _Atomic int said; if (said++ < 12 || (cnt_n & (cnt_n - 1)) == 0) RN_LOG("indirect count draws: call of up to %u draws (records %p + 0x%llx, count %p + 0x%llx), %u calls live\n", max, (void *)args, (unsigned long long)aoff, (void *)cnt, (unsigned long long)coff, cnt_n);
        }
    } else { static _Atomic int said; if (!said++) RN_LOG("indirect count draws: more than %d calls live: the rest draw nothing\n", NCNT); }
    pthread_mutex_unlock(&ind_mu);
    return r;
}
// a draw reads its record from b at off: true if b's records are being checked already (false: new, skip this draw)
static bool ind_known(RnBuffer *b, uint64_t off) {
    if (!ind_pso()) return true;
    bool known = false, full = false;
    pthread_mutex_lock(&ind_mu);
    uint32_t i = 0; while (i < ind_n && ind_bufs[i].b != b) i++;
    if (i < ind_n) {
        known = true;
        if (!ind_bufs[i].off && ind_bufs[i].phase != off % 20) { ind_bufs[i].off = true; RN_LOG("indirect draw guard: buffer %p has records at two phases (%u, %llu): left unchecked\n", (void *)b, ind_bufs[i].phase, (unsigned long long)(off % 20)); }
    } else if (ind_n < 8) {
        uint32_t phase = (uint32_t)(off % 20);
        ind_bufs[ind_n++] = (IndBuf){b, RN_OBJ(id<MTLBuffer>, b->mtl).gpuAddress + b->offset + phase, (uint32_t)MIN((b->size - MIN(b->size, phase)) / 20, 1u << 16), phase, false};
        RN_LOG("indirect draw guard: checking buffer %p (%u records, usage 0x%x)\n", (void *)b, ind_bufs[ind_n - 1].n, b->usage);
    } else { known = full = true; }
    pthread_mutex_unlock(&ind_mu);
    if (full) { static _Atomic int said; if (!said++) RN_LOG("indirect draw guard: more than 8 buffers: the rest unchecked\n"); }
    return known;
}
// Indirect count draws, the default way: no copy and no count. The engine's record writers (preparesurfacedraws and
// the like) put a call's records at the start of its range and count them with an atomic; nothing else writes the
// range. So if the whole record buffer is zero before a frame's writers run, the records past the count are zero
// and draw nothing, and a call can issue all maxDrawCount indirect draws straight from the engine's buffer: nothing
// depends on having seen the call before (its offsets move with the view, every frame). Each buffer count draws read
// from is zeroed in the present's blit once the frame that drew from it is over (the engine alternates two, a frame
// each). RT_RN_COUNT_COPY=1 goes back to the trimmed copies above.
#define NZERO 16
static struct { RnBuffer *b; bool used, zeroed; } zero_bufs[NZERO]; static uint32_t zero_n;   // zeroed: at least once, so its stale records are gone
static bool count_copy(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_COUNT_COPY") != NULL; return v; }
// true: b's records are safe to draw from (it was zeroed before this frame's writers); false: not zeroed yet (the
// whole frame it is first seen in)
static bool zero_known(RnBuffer *b) {
    bool known = false;
    pthread_mutex_lock(&ind_mu);
    uint32_t i = 0; while (i < zero_n && zero_bufs[i].b != b) i++;
    if (i < zero_n) { known = zero_bufs[i].zeroed; zero_bufs[i].used = true; }
    else if (zero_n < NZERO) {
        zero_bufs[zero_n].b = b; zero_bufs[zero_n].zeroed = false; zero_bufs[zero_n++].used = true;
        RN_LOG("indirect count draws: record buffer %p (%llu bytes, usage 0x%x) is zeroed after each frame that draws from it\n", (void *)b, (unsigned long long)b->size, b->usage);
    } else { static _Atomic int said; if (!said++) RN_LOG("indirect count draws: more than %d record buffers: the rest draw nothing\n", NZERO); }
    pthread_mutex_unlock(&ind_mu);
    return known;
}
// rn_swap.m, in the present's blit (Metal 4): zero the record buffers the frame drew from
static _Atomic uint64_t ind_frame;   // engine frames submitted so far (rn_frame.m: not presents, a loading screen may show none)
void rn_ind_frame_tick(void) { ind_frame++; }
void rn_ind_frame_end(void *blit) {
    if (!zero_n) return;
    id<MTLBlitCommandEncoder> b = (__bridge id<MTLBlitCommandEncoder>)blit;
    pthread_mutex_lock(&ind_mu);
    for (uint32_t i = 0; i < zero_n; i++) {
        RnBuffer *r = zero_bufs[i].b;
        if (!zero_bufs[i].used || !r->mtl) continue;
        zero_bufs[i].used = false; zero_bufs[i].zeroed = true;
        id<MTLBuffer> m = RN_OBJ(id<MTLBuffer>, r->mtl);
        uint64_t len = r->offset < m.length ? MIN(r->size, m.length - r->offset) : 0;
        if (len) [b fillBuffer:m range:NSMakeRange(r->offset, len) value:0];
    }
    pthread_mutex_unlock(&ind_mu);
}
void rn_ind_forget(RnBuffer *b) {
    pthread_mutex_lock(&ind_mu);
    for (uint32_t i = 0; i < zero_n; i++) if (zero_bufs[i].b == b) { zero_bufs[i] = zero_bufs[--zero_n]; break; }
    for (uint32_t i = 0; i < ind_n; i++) if (ind_bufs[i].b == b) { ind_bufs[i] = ind_bufs[--ind_n]; break; }
    for (uint32_t i = 0; i < cnt_n;) if (cnt_draws[i].args == b || cnt_draws[i].cnt == b) { rn_defer_retire(cnt_draws[i].copy); cnt_draws[i] = cnt_draws[--cnt_n]; } else i++;
    pthread_mutex_unlock(&ind_mu);
}
// rn_pass.m, before a render pass's encoder is made: check the records of every buffer known
void rn_ind_guard(RnCmd *cmd) {
    uint64_t key = 1;   // this pass's targets
    {
        MTLRenderPassDescriptor *rp = (__bridge MTLRenderPassDescriptor *)cmd->pend_rp;
        key += (uint64_t)(uintptr_t)(__bridge void *)rp.depthAttachment.texture * 31 + (uint64_t)(uintptr_t)(__bridge void *)rp.colorAttachments[0].texture;
        uint64_t f = 0x9e3779b97f4a7c15ull;
        id<MTLTexture> dt = rp.depthAttachment.texture;
        f = (f ^ (dt ? dt.pixelFormat : 0) ^ (uint64_t)(dt ? dt.sampleCount : 0) << 20) * 0x100000001b3ull;
        for (uint32_t i = 0; i < 8; i++) { id<MTLTexture> t = rp.colorAttachments[i].texture; f = (f ^ (t ? t.pixelFormat : 0) ^ (uint64_t)(t ? t.sampleCount : 0) << 20) * 0x100000001b3ull; }
        cmd->ind_fkey = f;
    }
    cmd->ind_key = key; cmd->ind_trial = cmd->ind_used = false;
    if (!ind_n && !cnt_n) return;
    id<MTLComputePipelineState> pso = ind_n ? ind_pso() : nil;
    IndBuf bufs[8]; uint32_t n = 0;
    struct { uint64_t rec, dst, cnt; uint32_t max; } cd[NCNT]; uint32_t ncd = 0;
    pthread_mutex_lock(&ind_mu);
    for (uint32_t i = 0; pso && i < ind_n; i++) if (!ind_bufs[i].off && ind_bufs[i].n) bufs[n++] = ind_bufs[i];
    for (uint32_t i = 0; i < cnt_n; i++) {
        CntDraw *c = &cnt_draws[i];
        if (c->key != key || !c->args->mtl || !c->cnt->mtl) continue;
        cd[ncd].rec = RN_OBJ(id<MTLBuffer>, c->args->mtl).gpuAddress + c->args->offset + c->aoff;
        cd[ncd].cnt = RN_OBJ(id<MTLBuffer>, c->cnt->mtl).gpuAddress + c->cnt->offset + c->coff;
        cd[ncd].dst = RN_OBJ(id<MTLBuffer>, c->copy).gpuAddress; cd[ncd++].max = c->max;
    }
    pthread_mutex_unlock(&ind_mu);
    if (!n && !ncd) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (__bridge_transfer id<MTLComputeCommandEncoder>)rn_cb_encoder(cmd->mtl, RN_ENC_COMPUTE, nil, cmd->at);
        if (!e) return;
        rn_order_begin_beside(cmd, (__bridge void *)e, RN_ENC_COMPUTE);
        if (ncd) {
            rn_resident_commit();   // (a copy buffer made since this command buffer began)
            [e setComputePipelineState:cnt_pso()];
            for (uint32_t i = 0; i < ncd; i++) {
                uint8_t *cpu; uint64_t lim = rn_ring_gpu(16, &cpu); memcpy(cpu, &cd[i].max, 4);
                rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, cd[i].rec, 0);
                rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, cd[i].dst, 1);
                rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, cd[i].cnt, 2);
                rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, lim, 3);
                rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, cnt_stats.gpuAddress, 4);
                [e dispatchThreadgroups:MTLSizeMake((cd[i].max + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        if (n) [e setComputePipelineState:pso];
        for (uint32_t i = 0; i < n; i++) {
            uint8_t *cpu; uint64_t lim = rn_ring_gpu(16, &cpu); memcpy(cpu, &bufs[i].n, 4);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, bufs[i].addr, 0);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, ind_stats.gpuAddress, 1);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, lim, 2);
            [e dispatchThreadgroups:MTLSizeMake((bufs[i].n + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        rn_order_end((__bridge void *)e, RN_ENC_COMPUTE);
        [e endEncoding];
    }
    if (cnt_stats) {
        static _Atomic uint64_t last; uint64_t now = rn_now(), was = last;
        if (now - was > 3000000000ull && atomic_compare_exchange_strong(&last, &was, now)) {
            const uint32_t *c = rn_contents(cnt_stats);
            static uint32_t p0, p7;
            RN_LOG("indirect count draws: %u records let through (%u triangles) since the last line; so far %u refused, %u counts over their maximum; largest: count %u, %u indices, %u instances, first instance %u; %u calls live\n",
                   c[0] - p0, c[7] - p7, c[1], c[6], c[2], c[3], c[4], c[5], cnt_n);
            if (c[1]) RN_LOG("indirect count draws: the last record refused: %u of %u (maximum %u): count %u instances %u first index %u base vertex %d first instance %u\n",
                             c[13], c[14], c[15], c[8], c[9], c[10], (int32_t)c[11], c[12]);
            p0 = c[0]; p7 = c[7];
        }
    }
    if (!ind_stats) return;
    static _Atomic uint32_t told; const uint32_t *st = rn_contents(ind_stats); uint32_t bad = st[0], was = told;
    if (bad != was && atomic_compare_exchange_strong(&told, &was, bad)) {
        static _Atomic int lines;
        if (lines++ < 40) RN_LOG("indirect draw guard: %u records zeroed so far; the last (record %u): count %u instances %u first index %u base vertex %d first instance %u\n",
                                 bad, st[6], st[1], st[2], st[3], (int32_t)st[4], st[5]);
    }
}

// debugging (RT_RN_DUMP_DRAW=name,name): what a draw of those pipelines hands its shaders - the draw's counts, its
// push values, the records its pushed addresses point at, and each buffer its stages bind (uses 1, 2, 50 and 500)
static void hex_words(char *line, size_t cap, const void *m, uint32_t n) {
    int at = 0; line[0] = 0;
    for (uint32_t i = 0; i < n && at < (int)cap - 12; i++) at += snprintf(line + at, cap - at, "%s%08x", i % 8 ? " " : " | ", ((const uint32_t *)m)[i]);
}
static void dump_draw(const Draw *d, RnSet **sets, uint32_t nset) {
    static const char *list; static int init;
    if (!init) { list = getenv("RT_RN_DUMP_DRAW"); init = 1; }
    if (!list) return;
    RnPipeline *p = d->pipe;
    size_t n = strlen(p->name); const char *f = strstr(list, p->name);
    if (!f || (f[n] && f[n] != ',') || (f != list && f[-1] != ',')) return;
    static struct { RnPipeline *p; uint32_t uses; } seen[32]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    uint32_t i = 0; while (i < 32 && seen[i].p && seen[i].p != p) i++;
    uint32_t use = 0; if (i < 32) { seen[i].p = p; use = ++seen[i].uses; }
    pthread_mutex_unlock(&mu);
    if (use != 1 && use != 2 && use != 50 && use != 500) return;
    extern const void *rn_bda_peek(uint64_t, uint64_t *);
    char line[2048];
    RnBuffer *ib = d->ib ? d->ib : PTR(rd64(d->args + 0x78)), *vb = PTR(rd64(d->args + 0x10));
    RN_LOG("ddump %s use %u: %s count %u instances %u first instance %u idx%d ioff 0x%llx ib size 0x%llx vb size 0x%llx first %d nvb %d push %u flags 0x%x\n", p->name, use,
           d->ind ? "indirect" : "direct", d->ind ? 0 : rd32(d->args + 0x104), d->instances, d->first_instance, d->index32 ? 32 : 16,
           (unsigned long long)(d->ib ? d->ib_off : d->indirect ? 0 : (uint64_t)(int64_t)(int32_t)rd32(d->args + 0x6c)),
           ib ? (unsigned long long)ib->size : 0ull, vb ? (unsigned long long)vb->size : 0ull, d->first, d->nvb, d->npush, d->pflags);
    if (ib && ib->mem && ib->mem->map && !d->ind) {
        uint64_t ioff = d->ib ? d->ib_off : d->indirect ? 0 : (uint64_t)(int64_t)(int32_t)rd32(d->args + 0x6c);
        hex_words(line, sizeof line, (const uint8_t *)ib->mem->map + ib->offset + ioff, 16); RN_LOG("ddump   indices:%s\n", line);
    }
    if (d->ind) {
        const uint8_t *m = d->ind->mem && d->ind->mem->map ? (const uint8_t *)d->ind->mem->map + d->ind->offset + d->ind_off : NULL;
        if (m) hex_words(line, sizeof line, m, 5); else line[0] = 0;
        RN_LOG("ddump   indirect record: buffer %p size 0x%llx usage 0x%x at 0x%llx%s%s\n", (void *)d->ind, (unsigned long long)d->ind->size, d->ind->usage,
               (unsigned long long)d->ind_off, m ? " (count, instances, first index, base vertex, first instance):" : " (not readable here)", line);
    }
    uint32_t np = MIN(d->npush, 64u);
    if (np) { hex_words(line, sizeof line, PTR(d->push), np); RN_LOG("ddump   push:%s\n", line); }
    uint32_t at = 0;
    for (int k = 0; k < 2; k++) {
        if (!(d->pflags & (k ? 0x40 : 0x20))) continue;
        uint64_t a = rd64(d->push + 4ull * at), off = 0, len = 0, left = 0; at += 2;
        bool live = rn_bda_live(a, &off, &len); const void *m = rn_bda_peek(a, &left);
        if (m) hex_words(line, sizeof line, m, (uint32_t)MIN(left / 4, 96ull)); else line[0] = 0;
        RN_LOG("ddump   address %d 0x%llx: %s, offset 0x%llx of 0x%llx%s%s\n", k, (unsigned long long)a, live ? "live" : "NOT LIVE", (unsigned long long)off, (unsigned long long)len, m ? ":" : " (not readable here)", line);
    }
    for (int k = RN_VERT; k <= RN_FRAG; k++) {
        const RnShaderInfo *si = p->stage[k];
        for (uint32_t q = 0; si && q < si->nfield; q++) {
            const RnField *fl = &si->field[q];
            RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
            uint32_t slot = set ? rn_slot_of(set->layout, fl->binding, 0, set->nslot) : UINT32_MAX;
            const RnSlot *sl = slot != UINT32_MAX ? &set->slot[slot] : NULL;
            if (fl->kind != 'b' && fl->kind != 'B') { RN_LOG("ddump   %s %016llx field %u: %c set %u binding %u count %u obj %p\n", k ? "frag" : "vert", (unsigned long long)si->hash, q, fl->kind, fl->set, fl->binding, fl->count, sl ? sl->obj : NULL); continue; }
            RnBuffer *b = sl ? sl->obj : NULL;
            const uint8_t *m = b && b->mem && b->mem->map ? (const uint8_t *)b->mem->map + b->offset + sl->offset : NULL;
            uint64_t room = b ? b->size - MIN(b->size, sl->offset) : 0;
            if (m) hex_words(line, sizeof line, m, (uint32_t)MIN(room / 4, 48ull)); else line[0] = 0;
            RN_LOG("ddump   %s %016llx field %u: %c set %u binding %u: buffer %p size 0x%llx usage 0x%x slot offset 0x%llx range 0x%llx%s%s\n", k ? "frag" : "vert", (unsigned long long)si->hash, q, fl->kind, fl->set, fl->binding,
                   (void *)b, b ? (unsigned long long)b->size : 0ull, b ? b->usage : 0, sl ? (unsigned long long)sl->offset : 0ull, sl ? (unsigned long long)sl->range : 0ull, m ? ":" : b ? " (not readable here)" : " (NONE)", line);
        }
    }
}

bool rn_dbg_stage_wants(const char *name); void rn_dbg_stage(const char *name, void *tex, char kind);   // rn_debug.m
// debugging (RT_RN_CENSUS=seconds): what ran during the second that starts that long after the first draw: every
// pipeline's name with its draws / dispatches (and how many were indirect), logged in the order first seen
static void census(const char *name, int kind, bool ind, uint32_t reps) {
    static int at = -1; if (at < 0) { const char *v = getenv("RT_RN_CENSUS"); at = v ? atoi(v) : 0; }
    if (!at) return;
    static uint64_t t0; static int done; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static struct { const char *name; uint32_t n[2], ind, recs; } e[1024]; static uint32_t ne;
    if (done) return;
    uint64_t now = rn_now();
    pthread_mutex_lock(&mu);
    if (!t0) t0 = now;
    uint64_t from = t0 + (uint64_t)at * 1000000000ull;
    if (now >= from + 1000000000ull && !done) {
        done = 1;
        RN_LOG("census: %u pipelines in one second\n", ne);
        for (uint32_t i = 0; i < ne; i++) RN_LOG("census: %6u draws %6u dispatches (%u indirect, %u records) %s\n", e[i].n[0], e[i].n[1], e[i].ind, e[i].recs, e[i].name);
    } else if (now >= from && !done) {
        uint32_t i = 0; while (i < ne && e[i].name != name) i++;
        if (i == ne && ne < 1024) { e[ne].name = name; ne++; }
        if (i < ne) { e[i].n[kind]++; e[i].ind += ind; e[i].recs += reps; }
    }
    pthread_mutex_unlock(&mu);
}

static void draw(const Draw *d) {
    uint64_t ctx = d->ctx, args = d->args;
    RnCmd *cmd = PTR(rd64(rd64(ctx + DCTX_CMD)));
    if (!cmd || cmd->enc_kind != RN_ENC_RENDER) {
        st.no_enc++;
        static _Atomic int said; if (said++ < 20) RN_LOG("draw skipped outside a pass: %s (cmd %p kind %d)\n", d->pipe ? d->pipe->name : "?", (void *)cmd, cmd ? cmd->enc_kind : -1);
        return;
    }
    RnPipeline *p = d->pipe;
    if (!p || !p->mtl) { st.no_pipe++; cmd->dbg_skipped++; return; }
    {   // debugging (RT_RN_CHECK_SETS): the textures this draw's shaders can read
        RnSet *cs_[RN_SETS] = {0}; uint32_t cn_ = MIN(d->nset, (uint32_t)RN_SETS);
        for (uint32_t i = 0; i < cn_; i++) cs_[i] = PTR(rd64(d->sets + 8ull * i));
        check_sets(p, cs_, cn_, cmd);
        dump_draw(d, cs_, cn_);
    }
    check_push_addresses(p, d->pflags, d->push);
    if (p->vb_mask) {   // every vertex binding the pipeline reads has to be bound by this draw, inside its buffer: a
        // binding left over from another draw (or none) makes the vertex fetch read whatever is there, or fault
        RnBuffer *vb = PTR(rd64(args + 0x10));
        uint32_t have = 0; const char *what = NULL; uint64_t at = 0;
        for (int32_t i = 0; i < d->nvb && d->first + i < 16; i++) {
            RnBuffer *b = d->vbs ? d->vbs[i] : vb;
            if (!b || !b->mtl) continue;
            uint64_t len = ((__bridge id<MTLBuffer>)b->mtl).length;
            have |= 1u << (d->first + i);
            uint64_t off = b->offset + rd64(d->vb_offsets + 8ull * i);
            if ((p->vb_mask & (1u << (d->first + i))) && off >= len) { what = "a vertex buffer offset past the buffer"; at = off; }
        }
        if (d->vbs) vb = d->vbs[0];   // (for the messages below)
        if (!what && (p->vb_mask & ~have)) what = !vb ? "no vertex buffer" : !vb->mtl ? "a vertex buffer without a Metal buffer" : "a vertex binding left unbound";
        if (what) {
            if (!atomic_exchange(&p->vb_said, 1)) RN_LOG("draw %s skipped: %s (needs bindings 0x%x, has 0x%x: first %d count %d, offset 0x%llx)\n", p->name, what, p->vb_mask, have, d->first, d->nvb, (unsigned long long)at);
            cmd->dbg_skipped++; return;
        }
    }
    if (rn_dry()) { dry_draw(d); cmd->dbg_skipped++; return; }
    {   // debugging aid: ~/Library/Caches/IndianaJonesTGC-recomp/skip holds "pipeline-name mode" (mode 0 all, 1 indirect only, 2 direct only)
        const char *skip = rn_dbg_skip_name(); int mode = rn_dbg_skip_mode();
        if (skip[0] && rn_dbg_skip_match(p->name) && (mode == 0 || (mode == 1) == (d->ind != NULL))) { cmd->dbg_skipped++; return; }
    }
    uint32_t count = d->ind ? 1 : rd32(args + 0x104);
    RnBuffer *ib = d->ib ? d->ib : PTR(rd64(args + 0x78));
    if (!count || !ib || !ib->mtl || (d->ind && !d->ind->mtl)) { cmd->dbg_skipped++; return; }
    if (d->ind && !d->ind_own && !ind_known(d->ind, d->ind_off)) { cmd->dbg_skipped++; return; }
    id<MTLRenderCommandEncoder> __unsafe_unretained e = RN_OBJ(id<MTLRenderCommandEncoder>, rn_render_enc(cmd));   // cmd holds it
    if (!e) { st.no_enc++; return; }
    @autoreleasepool {
        if (p->structures) rn_order_structures(cmd, p->structures);   // (a shader that traces rays: after the builds)
        // render state, skipping what the previous draw on this encoder already set
        __typeof__(cmd->rs) *rs = &cmd->rs;
        bool all = !rs->valid; rs->valid = true;
        if (all || rs->pipe != p->mtl) { [e setRenderPipelineState:RN_OBJ(id<MTLRenderPipelineState>, p->mtl)]; rs->pipe = p->mtl; }
        // stencil masks: dynamic state, bits 28..35 of the context's state (the engine's own SetStencilCompare/WriteMask calls)
        void *dss = rn_pipeline_dss(p, (uint32_t)(rd64(ctx + DCTX_STATE) >> 28));
        if (all || rs->dss != dss) { [e setDepthStencilState:RN_OBJ(id<MTLDepthStencilState>, dss)]; rs->dss = dss; }
        int cull = d->dyn_raster ? d->cull : p->cull; bool ccw = d->dyn_raster ? d->ccw : p->ccw;
        uint32_t raster = (uint32_t)cull | (uint32_t)ccw << 4 | (uint32_t)p->clip << 5 | (uint32_t)p->fill_lines << 6;
        if (all || rs->raster != raster) {
            [e setCullMode:(MTLCullMode)cull];
            [e setFrontFacingWinding:ccw ? MTLWindingCounterClockwise : MTLWindingClockwise];
            [e setDepthClipMode:p->clip ? MTLDepthClipModeClip : MTLDepthClipModeClamp];
            [e setTriangleFillMode:p->fill_lines ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
            rs->raster = raster;
        }
        // viewport and scissor
        int32_t vp[4] = {(int32_t)rd32(ctx + DCTX_VIEWPORT), (int32_t)rd32(ctx + DCTX_VIEWPORT + 4), (int32_t)rd32(ctx + DCTX_VIEWPORT + 8), (int32_t)rd32(ctx + DCTX_VIEWPORT + 12)};
        if (all || memcmp(rs->vp, vp, sizeof vp)) { [e setViewport:(MTLViewport){vp[0], vp[1], vp[2], vp[3], 0.0, 1.0}]; memcpy(rs->vp, vp, sizeof vp); }
        int32_t sx = MAX((int32_t)rd32(ctx + DCTX_SCISSOR), 0), sy = MAX((int32_t)rd32(ctx + DCTX_SCISSOR + 4), 0);
        int32_t sw = (int32_t)rd32(ctx + DCTX_SCISSOR + 8), sh = (int32_t)rd32(ctx + DCTX_SCISSOR + 12);
        sx = MIN(sx, (int32_t)cmd->rt_w); sy = MIN(sy, (int32_t)cmd->rt_h);
        sw = MAX(MIN(sw, (int32_t)cmd->rt_w - sx), 0); sh = MAX(MIN(sh, (int32_t)cmd->rt_h - sy), 0);
        if (!sw || !sh) { cmd->dbg_skipped++; return; }
        int32_t sc[4] = {sx, sy, sw, sh};
        if (all || memcmp(rs->sc, sc, sizeof sc)) {
            [e setScissorRect:(MTLScissorRect){(NSUInteger)sx, (NSUInteger)sy, (NSUInteger)sw, (NSUInteger)sh}]; memcpy(rs->sc, sc, sizeof sc);
        }
        uint32_t bits = rd32(ctx + DCTX_STATE);
        float bias[2] = {0, 0};
        if (p->depth_bias && (bits & 0x1000)) bias[0] = *(float *)PTR(ctx + DCTX_BIAS_CONST), bias[1] = *(float *)PTR(ctx + DCTX_BIAS_SLOPE);
        if (all || memcmp(rs->bias, bias, sizeof bias)) { [e setDepthBias:bias[0] slopeScale:bias[1] clamp:0]; memcpy(rs->bias, bias, sizeof bias); }
        uint32_t sref = (bits >> 20) & 0xff;
        if (all || rs->sref != sref) { [e setStencilReferenceValue:sref]; rs->sref = sref; }
        if (p->blend_const) [e setBlendColorRed:p->blend[0] green:p->blend[1] blue:p->blend[2] alpha:p->blend[3]];
        // vertex buffers
        RnBuffer *vb0 = PTR(rd64(args + 0x10));
        for (int32_t i = 0; i < d->nvb && d->first + i < 16; i++) {
            RnBuffer *vb = d->vbs ? d->vbs[i] : vb0;
            if (!vb || !vb->mtl) continue;
            if (vb->gpu_of != vb->mtl) { vb->gpu = ((__bridge id<MTLBuffer>)vb->mtl).gpuAddress; vb->gpu_of = vb->mtl; }   // cached, as for descriptors
            uint64_t off = vb->offset + rd64(d->vb_offsets + 8ull * i);
            rn_bind_address((__bridge void *)e, cmd->at, RN_VERT, vb->gpu + off, RN_VB_INDEX(d->first + i));
        }
        // descriptor sets
        RnSet *sets[RN_SETS] = {0};
        uint32_t nset = MIN(d->nset, (uint32_t)RN_SETS);
        for (uint32_t i = 0; i < nset; i++) sets[i] = PTR(rd64(d->sets + 8ull * i));
        if (p->stage[RN_VERT]) bind_sets(e, cmd->at, p->stage[RN_VERT], RN_VERT, sets, nset);
        if (p->stage[RN_FRAG]) bind_sets(e, cmd->at, p->stage[RN_FRAG], RN_FRAG, sets, nset);
        { extern void rn_nan_draw_sets(RnCmd *, const char *, RnSet **, uint32_t); rn_nan_draw_sets(cmd, p->name, sets, nset); }   // debugging: rn_nan.m
        // push constants (the struct can be larger than what the engine pushes: the rest reads zero)
        uint32_t npush = MIN(d->npush, 64u);
        uint32_t push[64] = {0};
        if (npush) memcpy(push, PTR(d->push), 4ull * npush);
        uint64_t push_at = 0;   // one copy in the ring for both stages
        for (int k = RN_VERT; k <= RN_FRAG; k++) {
            const RnShaderInfo *si = p->stage[k];
            if (!si || si->push_index < 0) continue;
            if (!push_at) { uint8_t *cpu; id<MTLBuffer> __unsafe_unretained pb; uint64_t pa = ring_alloc(sizeof push, &cpu, &pb); push_at = ring_address(pb, pa); memcpy(cpu, push, sizeof push); }
            rn_bind_address((__bridge void *)e, cmd->at, k, push_at, (uint32_t)si->push_index);
        }
        // the draw
        uint64_t ioff = d->ib ? d->ib_off : d->indirect ? 0 : (uint64_t)(int64_t)(int32_t)rd32(args + 0x6c);
        MTLIndexType it = d->index32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
        id<MTLBuffer> __unsafe_unretained ibm = RN_OBJ(id<MTLBuffer>, ib->mtl);
        {
            uint64_t start = ib->offset + ioff, len = ibm.length > start ? ibm.length - start : 0;
            id<MTL4RenderCommandEncoder> __unsafe_unretained e4 = (__bridge id<MTL4RenderCommandEncoder>)(__bridge void *)e;
            if (d->icb) {   // every record the GPU counted, in one call (icb_encode)
                [e4 executeCommandsInBuffer:(__bridge id<MTLIndirectCommandBuffer>)d->icb indirectBuffer:d->icb_range];
                cmd->rs.valid = false;   // (what the encoder's state is after it is not relied on)
            } else if (d->ind) {
                uint64_t rec = RN_OBJ(id<MTLBuffer>, d->ind->mtl).gpuAddress + d->ind->offset + d->ind_off, ia = ibm.gpuAddress + start;
                uint32_t reps = MAX(d->ind_reps, 1u);
                for (uint32_t r = 0; r < reps; r++, rec += 20)
                    [e4 drawIndexedPrimitives:(MTLPrimitiveType)p->prim indexType:it indexBuffer:ia indexBufferLength:len indirectBuffer:rec];
            }
            else
                [e4 drawIndexedPrimitives:(MTLPrimitiveType)p->prim indexCount:count indexType:it indexBuffer:ibm.gpuAddress + start indexBufferLength:len
                            instanceCount:MAX(d->instances, 1u) baseVertex:d->base_vertex baseInstance:d->first_instance];
        }
    }
    cmd->dbg_draws++;
    census(p->name, 0, d->ind != NULL, d->ind_reps);
    { extern void rn_nan_draw(RnCmd *, const char *); rn_nan_draw(cmd, p->name); }   // debugging: rn_nan.m
    if (rn_dbg_stage_wants(p->name)) { for (int i = 0; i < 8; i++) if (cmd->dbg_tex[i]) rn_dbg_stage(p->name, cmd->dbg_tex[i], 'c'); if (cmd->dbg_depth) rn_dbg_stage(p->name, cmd->dbg_depth, 'd'); }
    rn_trail(cmd, p->name);
    rn_prof_name(cmd, p->name);
    if (++st.draws % (rn_trace ? 5000 : 200000) == 0)
        RN_LOG("draws: %llu (skipped: %llu outside a pass, %llu without a pipeline)\n", st.draws, st.no_enc, st.no_pipe);
}

static uint32_t push_dwords(uint64_t prog) {   // what the draw bodies push: 2 dwords per prog+0x8d8 flag 0x20 / 0x40, then prog+0xa30 more
    uint8_t f = rd8(prog + 0x8d8);
    int32_t extra = (int32_t)rd32(prog + 0xa30);
    return (f & 0x20 ? 2 : 0) + (f & 0x40 ? 2 : 0) + (uint32_t)MAX(extra, 0);
}

// the indexed draw body (chunk 140b6a55f), at its vkCmdDrawIndexed call (140b6ad08): ctx (rbx), record (r14), program
// (r13), frame (rbp, rsp), index type (esi: VK_INDEX_TYPE_UINT16 / UINT32). Pipeline [rbp-0x70], sets [rsp+0x40] /
// [rsp+0x48] (from set 0), vertex buffers first [rbp-0x80] count [rbp-0x7c] offsets [rbp-0x10] (biased by +0x04),
// push values [rbp-0x30]: 2 dwords per prog+0x8d8 flag 0x20 / 0x40, then prog+0xa30 more; instances [rbp+0x198],
// first instance [rbp+0x1a0].
void rn_draw_indexed(uint64_t ctx, uint64_t args, uint64_t prog, uint64_t rbp, uint64_t rsp, uint64_t index32) {
    uint32_t npush = push_dwords(prog);
    Draw d = {ctx, PTR(rd64(rbp - 0x70)), args, rbp - 0x10, (int32_t)rd32(rbp - 0x80), (int32_t)rd32(rbp - 0x7c),
              rd64(rbp - 0x60) != 0, index32 != 0, rbp - 0x30, rd64(rsp + 0x40), rd32(rsp + 0x48)};   // [rbp-0x60] set: index offset 0
    d.npush = npush; d.instances = rd32(rbp + 0x198); d.first_instance = rd32(rbp + 0x1a0);
    d.pflags = rd8(prog + 0x8d8);
    draw(&d);
}

// the multi-draw body (chunk 140b68c39: draws with the bound pipeline ctx+0x1f8), at its vkCmdDrawIndexed call
// (140b692e8), once per record (0x198 bytes; rsi = record+0x6c): ctx (rbx), frame (rbp, rsp), index type (r12d).
// Vertex buffers first [rbp-0x6c] count [rbp-0x70] offsets [rbp+0x10], [rbp-0x58] set: index offset 0, push values
// [rbp-0x18] (prog [rbp-0x48]), sets [rsp+0x50] / [rsp+0x58], instances [rbp+0x1c8], first instance [rbp+0x1d0].
void rn_draw_indexed_multi(uint64_t ctx, uint64_t rec, uint64_t rbp, uint64_t rsp, uint64_t index32) {
    Draw d = {ctx, PTR(rd64(ctx + 0x1f8)), rec, rbp + 0x10, (int32_t)rd32(rbp - 0x6c), (int32_t)rd32(rbp - 0x70),
              rd64(rbp - 0x58) != 0, index32 != 0, rbp - 0x18, rd64(rsp + 0x50), rd32(rsp + 0x58)};
    d.npush = push_dwords(rd64(rbp - 0x48)); d.instances = rd32(rbp + 0x1c8); d.first_instance = rd32(rbp + 0x1d0);
    d.pflags = rd8(rd64(rbp - 0x48) + 0x8d8);
    draw(&d);
}

// the indirect draw body (chunk 140b69dee: the bound pipeline ctx+0x1f8), at its DrawIndexedIndirect(Count) calls
// (140b6a47f, 140b6a45a): ctx (rbx), record (r13), prog (r15), frame (rbp, rsp), index type (r14d). Vertex buffers
// first [rbp-0x70] count [rsp+0x40] offsets [rbp+0x00]; an index buffer holder [rbp-0x60] (+0x10 buffer, offset 0)
// replaces the record's if set; push values [rbp-0x20]; sets [rsp+0x50] / [rsp+0x58]; the draw arguments' holder
// [rbp-0x40] (+0x04 offset, +0x10 buffer) plus [rbp+0x178], 20-byte records: [rbp+0x180] of them, or (count variant)
// up to [rbp+0x1a0] with the count in holder [rbp-0x50] (+0x04 offset, +0x10 buffer).
// ---------------- indirect count draws from indirect command buffers (Metal 4) ----------------
// vkCmdDrawIndexedIndirectCount: up to max draws from 20-byte records, as many as a count the GPU wrote. Metal has
// no such draw, and one Metal draw per record slot is tens of thousands of calls a frame that mostly draw nothing.
// So a kernel reads the count and encodes that many records into a slice of an indirect command buffer, writes the
// slice's range, and the pass runs the range with one executeCommandsInBuffer: exactly the draws the engine asked
// for. The kernel has to run before the pass, and the call is only known while the pass is being recorded: the
// pass gets a Metal command buffer of its own and the kernels one committed just before it (rn_cmd_split,
// rn_cmd_pre_enc in rn_frame.m). Only passes known to issue count draws are split (by their targets: icb_keys); the
// first time a pass is seen issuing one, that call draws nothing. RT_RN_NO_ICB=1: the draws per slot above.
#define ICB_CMDS 65536u      // commands in one indirect command buffer (about 700 bytes each: 45 MB)
#define ICB_KEEP 4           // frames before one is used again (longer than any frame is in flight)
// One indirect command buffer a frame, ICB_KEEP of them in turn. A call's commands are taken from it on the GPU, as
// many as its count says (an atomic at ctr + 4 * slot, zeroed when the slot's turn comes): a slice of maxDrawCount
// commands a call, as the CPU would have to take, is a quarter of a million commands a frame, nearly all unused.
static struct { void *icb; uint64_t frame; } icbs[ICB_KEEP];
// (icb_keys: the passes that issue count draws, below)
static id<MTLBuffer> icb_stats;   // shared: [0] records run, [1] calls, [2] records refused, [3] counts over their maximum, [4] calls with no commands left; [8..]: the slots' counters
static _Atomic uint64_t icb_slots;   // record slots the calls had room for
static bool icb_on(void) { static int v = -1; if (v < 0) v = !getenv("RT_RN_NO_ICB") && !count_copy(); return v; }
// [0] takes a call's commands and writes its range (one thread); [1] / [2] encode them (16 / 32 bit indices)
static id<MTLComputePipelineState> icb_pso(int which) {
    static id<MTLComputePipelineState> pso[3]; static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Icb { command_buffer cb; };\n"
            "struct P { uint max, prim, cap, id; };\n"
            "kernel void rn_icb_take(device const uint *cnt [[buffer(1)]], constant P &p [[buffer(2)]], device uint *range [[buffer(4)]],\n"
            "                        device atomic_uint *st [[buffer(6)]], device atomic_uint *ctr [[buffer(7)]], uint3 tid [[thread_position_in_grid]]) {\n"
            "  if (tid.x != 0u) return;\n"
            "  uint n = min(cnt[0], p.max);\n"
            "  uint base = atomic_fetch_add_explicit(ctr, n, memory_order_relaxed);\n"
            "  if (base > p.cap || n > p.cap - base) { base = 0u; n = 0u; atomic_fetch_add_explicit(&st[4], 1u, memory_order_relaxed); }\n"
            "  range[0] = base; range[1] = n;\n"
            "  atomic_fetch_add_explicit(&st[0], n, memory_order_relaxed); atomic_fetch_add_explicit(&st[1], 1u, memory_order_relaxed);\n"
            "  if (cnt[0] > p.max) atomic_fetch_add_explicit(&st[3], 1u, memory_order_relaxed);\n"
            "}\n"
            "#define K(NAME, T) kernel void NAME(device const uint *rec [[buffer(0)]], constant P &p [[buffer(2)]], device Icb &icb [[buffer(3)]], \\\n"
            "    device const uint *range [[buffer(4)]], device const T *idx [[buffer(5)]], device atomic_uint *st [[buffer(6)]], \\\n"
            "    uint3 tid [[thread_position_in_grid]]) { \\\n"
            "  if (tid.x >= range[1]) return; \\\n"
            "  device const uint *r = rec + tid.x * 5u; \\\n"
            "  uint count = r[0], inst = r[1], first = r[2], fi = r[4]; int base = int(r[3]); \\\n"
            "  render_command c(icb.cb, range[0] + tid.x); \\\n"
            "  /* (not the first instance: Indy's MOTOR packs flags into its high bits, a draw ID below) */ \\\n"
            "  bool bad = count > (1u << 24) || inst > (1u << 20) || first > (3u << 30) || base > (1 << 28) || base < -(1 << 28); \\\n"
            "  uint nbad = bad ? atomic_fetch_add_explicit(&st[2], 1u, memory_order_relaxed) : 1u; \\\n"
            "  if (bad && nbad == 0u) { atomic_store_explicit(&st[12], p.id, memory_order_relaxed); for (uint k = 0u; k < 5u; k++) atomic_store_explicit(&st[13u + k], r[k], memory_order_relaxed); \\\n"
            "    atomic_store_explicit(&st[18], tid.x, memory_order_relaxed); atomic_store_explicit(&st[19], range[1], memory_order_relaxed); } \\\n"
            "  if (bad && nbad % 4096u == 0u) { \\\n"
            "    for (uint k = 0u; k < 5u; k++) atomic_store_explicit(&st[24u + k], r[k], memory_order_relaxed); \\\n"
            "    atomic_store_explicit(&st[29], tid.x, memory_order_relaxed); atomic_store_explicit(&st[30], range[1], memory_order_relaxed); } \\\n"
            "  if (bad || count == 0u || inst == 0u) { c.reset(); return; } \\\n"
            "  c.draw_indexed_primitives(primitive_type(p.prim), count, idx + first, inst, base, fi); \\\n"
            "}\n"
            "K(rn_icb16, ushort)\nK(rn_icb32, uint)\n";
        NSError *e = nil;
        id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
        NSArray<NSString *> *names = @[@"rn_icb_take", @"rn_icb16", @"rn_icb32"];
        bool ok = lib != nil;
        for (int i = 0; lib && i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            pso[i] = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
            ok = ok && pso[i];
        }
        if (ok) { icb_stats = [d newBufferWithLength:128 options:MTLResourceStorageModeShared]; rn_resident((__bridge void *)icb_stats, true); rn_resident_commit(); }
        else pso[0] = pso[1] = pso[2] = nil;
        RN_LOG("indirect count draws: indirect command buffers %s\n", ok ? "on" : e.localizedDescription.UTF8String);
    });
    return pso[which];
}
// RT_RN_ICB_EACH=1: a barrier and the second kernel right after each call's first kernel (the old way)
static bool icb_each(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_ICB_EACH") != NULL; return v; }
// a count draw's second kernel, waiting to be encoded (rn_icb_flush): the addresses it reads and writes
struct RnIcbJob { uint64_t rec, params, icb, range, index; uint32_t groups; bool index32; };
// The pass that issued count draws ends: its calls' second kernels, after one barrier for all the first ones.
void rn_icb_flush(RnCmd *cmd) {
    if (!cmd->nicb_jobs) return;
    id<MTL4ComputeCommandEncoder> __unsafe_unretained e = (__bridge id<MTL4ComputeCommandEncoder>)cmd->pre_enc;
    uint32_t n = cmd->nicb_jobs;
    cmd->nicb_jobs = 0;
    if (!e) return;
    rn_count_site(1); rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);   // (every range, before the kernels that read them)
    for (uint32_t i = 0; i < n; i++) {
        const struct RnIcbJob *j = &cmd->icb_jobs[i];
        rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, j->rec, 0);
        rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, j->params, 2);
        rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, j->icb, 3);
        rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, j->range, 4);
        rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, j->index, 5);
        rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, icb_stats.gpuAddress, 6);
        [e setComputePipelineState:icb_pso(j->index32 ? 2 : 1)];
        [e dispatchThreadgroups:MTLSizeMake(j->groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}
// this frame's indirect command buffer (NULL: none) and the address of its counter
static void *icb_frame(uint64_t *ctr) {
    uint64_t now = ind_frame; uint32_t i = (uint32_t)(now % ICB_KEEP);
    pthread_mutex_lock(&ind_mu);
    if (!icbs[i].icb) {
        MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = MTLIndirectCommandTypeDrawIndexed; d.inheritPipelineState = YES; d.inheritBuffers = YES;
        if (@available(macOS 26.0, *)) {
            d.inheritDepthStencilState = YES; d.inheritDepthBias = YES; d.inheritDepthClipMode = YES; d.inheritCullMode = YES;
            d.inheritFrontFacingWinding = YES; d.inheritTriangleFillMode = YES;
        }
        d.maxVertexBufferBindCount = 0; d.maxFragmentBufferBindCount = 0;
        id<MTLIndirectCommandBuffer> b = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newIndirectCommandBufferWithDescriptor:d maxCommandCount:ICB_CMDS options:MTLResourceStorageModePrivate];
        if (b) { icbs[i].icb = RN_RETAIN(b); icbs[i].frame = UINT64_MAX; rn_resident((__bridge void *)b, true); RN_LOG("indirect count draws: indirect command buffer %u of %u (%u commands)\n", i + 1, ICB_KEEP, ICB_CMDS); }
    }
    void *got = icbs[i].icb;
    if (got && icbs[i].frame != now) {   // its counter starts over: the frame that used it last has to have run
        // (frame k here is the k + 1st submitted; one more, for a command buffer recorded as that submit was made)
        extern bool rn_frame_wait(uint64_t, uint32_t);
        uint64_t k = icbs[i].frame;
        if (k != UINT64_MAX && !rn_frame_wait(MIN(k + 2, now), 1000)) {
            static int said; if (said++ < 20) RN_LOG("indirect count draws: indirect command buffer %u is still in use after a second\n", i + 1);
            got = NULL;
        } else { icbs[i].frame = now; (((uint32_t *)rn_contents(icb_stats)))[8 + i] = 0; }
    }
    pthread_mutex_unlock(&ind_mu);
    *ctr = icb_stats.gpuAddress + 4 * (8 + i);
    return got;
}
// The passes that issue count draws, known by their targets. The engine makes new targets whenever the resolution
// changes (dynamic resolution), so a pass is also known by its targets' formats: a pass with the formats of one that
// issued count draws is split the first time it is seen too (else its count draws, the player's own model among
// them, would draw nothing for a frame at every new size), and one split that way that issued none is not again.
// Each list keeps its newest entries (a full one drops its oldest: targets are remade without end under DRS).
typedef struct { uint64_t k[1024]; uint32_t n, next, cap; } KeySet;
static KeySet icb_keys = {.cap = 1024}, icb_fkeys = {.cap = 256}, icb_not = {.cap = 1024};
static bool keyset_has(const KeySet *s, uint64_t k) { for (uint32_t i = 0; i < s->n; i++) if (s->k[i] == k) return true; return false; }
static void keyset_add(KeySet *s, uint64_t k) {
    if (keyset_has(s, k)) return;
    if (s->n < s->cap) s->k[s->n++] = k; else { s->k[s->next] = k; s->next = (s->next + 1) % s->cap; }
}
// (ind_mu not held) a pass (cmd's open one) issued a count draw before it was split
static void icb_learn(RnCmd *cmd) {
    pthread_mutex_lock(&ind_mu);
    bool fnew = !keyset_has(&icb_fkeys, cmd->ind_fkey);
    keyset_add(&icb_keys, cmd->ind_key); keyset_add(&icb_fkeys, cmd->ind_fkey);
    uint32_t n = icb_keys.n, nf = icb_fkeys.n;
    pthread_mutex_unlock(&ind_mu);
    if (fnew) RN_LOG("indirect count draws: a pass (targets %llx, formats %llx) issues them: passes like it are split from now on (%u targets, %u formats)\n",
                     (unsigned long long)cmd->ind_key, (unsigned long long)cmd->ind_fkey, n, nf);
}
// rn_pass.m, as a render pass's encoder is about to be made: one that issues count draws gets its own command buffer
void rn_ind_pass(RnCmd *cmd) {
    if (!icb_on()) return;
    pthread_mutex_lock(&ind_mu);
    bool known = keyset_has(&icb_keys, cmd->ind_key);
    bool trial = !known && keyset_has(&icb_fkeys, cmd->ind_fkey) && !keyset_has(&icb_not, cmd->ind_key);
    pthread_mutex_unlock(&ind_mu);
    if ((known || trial) && rn_cmd_split(cmd)) cmd->ind_trial = trial;
}
// rn_cmd_pre_end, the split pass is over: one split for its formats alone that issued no count draws is not again
void rn_ind_pass_end(RnCmd *cmd) {
    if (!cmd->ind_trial) return;
    cmd->ind_trial = false;
    pthread_mutex_lock(&ind_mu);
    if (cmd->ind_used) keyset_add(&icb_keys, cmd->ind_key); else keyset_add(&icb_not, cmd->ind_key);
    pthread_mutex_unlock(&ind_mu);
}
// One count call: its records (max of them at rec, the count at cnt) into an indirect command buffer, by a kernel
// that runs before cmd's open pass. false: not possible here (the call draws nothing). The draw then runs d->icb.
// (debugging) what each count draw call was, by the id its kernel gets: the first refused record names one
#define CALLS 65536
static struct { const char *pipe; RnBuffer *args, *cnt; uint64_t aoff, coff, frame; uint32_t max; bool sparse; } calls[CALLS];
static _Atomic uint32_t call_next;
// (debugging) the buffers count draws read records and counts from, and the dispatches that bind them
static RnBuffer *rec_bufs[64]; static _Atomic uint32_t nrec_bufs;
static void rec_buf_note(RnBuffer *b) {
    uint32_t n = nrec_bufs; for (uint32_t i = 0; i < n; i++) if (rec_bufs[i] == b) return;
    if (n < 64) { rec_bufs[n] = b; nrec_bufs = n + 1; }
}
static void rec_writer_note(const char *pipe, RnSet **sets, uint32_t nset) {
    static const char *seen[64]; static uint32_t nseen; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    uint32_t nr = nrec_bufs; if (!nr) return;
    bool hit = false;
    for (uint32_t s = 0; s < nset && !hit; s++) { RnSet *set = sets[s]; if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot && !hit; k++) { const RnSlot *sl = &set->slot[k];
            if (sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) continue;
            for (uint32_t i = 0; i < nr; i++) if (sl->obj == rec_bufs[i]) hit = true; } }
    if (!hit) return;
    pthread_mutex_lock(&mu);
    bool known = false; for (uint32_t i = 0; i < nseen; i++) known |= seen[i] == pipe;
    if (!known && nseen < 64) {
        seen[nseen++] = pipe;
        char line[2048]; int at = snprintf(line, sizeof line, "count draw records: dispatch %s binds:", pipe ? pipe : "?");
        for (uint32_t s = 0; s < nset; s++) { RnSet *set = sets[s]; if (!set || set->nslot > 256) continue;
            for (uint32_t k = 0; k < set->nslot && at < (int)sizeof line - 120; k++) { const RnSlot *sl = &set->slot[k];
                if (sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
                    sl->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) continue;
                RnBuffer *b = sl->obj; if (!b) continue;
                bool rec = false; for (uint32_t i = 0; i < nr; i++) rec |= b == rec_bufs[i];
                at += snprintf(line + at, sizeof line - at, " [%u.%u %s%s %p %lluKB+0x%llx %s%s]", s, k, sl->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || sl->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ? "u" : "s",
                               rec ? " RECORDS" : "", (void *)b, (unsigned long long)(b->size >> 10), (unsigned long long)sl->offset,
                               b->mem && b->mem->map ? "cpu" : "gpu", b->sparse ? " sparse" : ""); } }
        RN_LOG("%s\n", line);
    }
    pthread_mutex_unlock(&mu);
}
void rn_rec_writer_note(const char *pipe, RnSet **sets, uint32_t nset) { rec_writer_note(pipe, sets, nset); }
// (debugging) RT_RN_BINDS_OF=hash,hash: the buffers a dispatch with such a pipeline binds, a line for each new combination
static void binds_of(const char *pipe, RnSet **sets, uint32_t nset) {
    static const char *list; static int init; if (!init) { list = getenv("RT_RN_BINDS_OF"); init = 1; }
    if (!list || !pipe || strlen(pipe) < 17) return;
    char h[17]; memcpy(h, pipe + 1, 16); h[16] = 0; if (!strstr(list, h)) return;
    static uint64_t seen[512]; static int nseen, said; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    char line[3000]; int at = 0; uint64_t key = (uint64_t)(uintptr_t)pipe;
    for (uint32_t s = 0; s < nset; s++) { RnSet *set = sets[s]; if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot && at < (int)sizeof line - 160; k++) { const RnSlot *sl = &set->slot[k];
            if (sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) continue;
            RnBuffer *b = sl->obj; if (!b) continue;
            key = key * 1099511628211ull ^ (uintptr_t)b ^ sl->offset;
            at += snprintf(line + at, sizeof line - at, " [%u.%u %p 0x%llx bytes, at 0x%llx + 0x%llx, memory %p + 0x%llx]", s, k, (void *)b, (unsigned long long)b->size, (unsigned long long)sl->offset,
                           (unsigned long long)sl->range, (void *)b->mem, (unsigned long long)b->heap_off); } }
    pthread_mutex_lock(&mu);
    bool known = false; for (int i = 0; i < nseen; i++) known |= seen[i] == key;
    if (!known && nseen < 512) { seen[nseen++] = key; if (said++ < 60) RN_LOG("binds of %s:%s\n", pipe, line); }
    pthread_mutex_unlock(&mu);
}
// (debugging) RT_RN_REC_SCAN=1: before each dispatch that binds a big record buffer, count the records in all of it
// with an absurd index count; the pass between two scans whose count went up wrote them
#define SCANS 65536
static struct { const char *pipe; RnBuffer *buf; uint64_t frame; } scans[SCANS];
static id<MTLBuffer> scan_out; static id<MTLComputePipelineState> scan_pso; static _Atomic uint64_t scan_next;
static bool rec_scan_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_REC_SCAN") != NULL; return v; }
static void rec_scan(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void rn_rec_scan(device const uint *rec [[buffer(0)]], device atomic_uint *out [[buffer(1)]], constant uint &n [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
            "  if (tid >= n) return; if (rec[tid * 5u] > (1u << 24)) atomic_fetch_add_explicit(out, 1u, memory_order_relaxed); }\n";
        NSError *err = nil; id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&err];
        id<MTLFunction> f = [lib newFunctionWithName:@"rn_rec_scan"];
        scan_pso = f ? [d newComputePipelineStateWithFunction:f error:&err] : nil;
        scan_out = [d newBufferWithLength:4 * SCANS options:MTLResourceStorageModeShared];
        rn_resident((__bridge void *)scan_out, true); rn_resident_commit();
        RN_LOG("record scan: %s\n", scan_pso ? "on" : err.localizedDescription.UTF8String);
    });
    if (!scan_pso) return;
    uint32_t nr = nrec_bufs;
    for (uint32_t si = 0; si < nset; si++) { RnSet *set = sets[si]; if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot; k++) { const RnSlot *sl = &set->slot[k]; RnBuffer *b = sl->obj;
            if (sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !b || !b->mtl || b->size < (1u << 20)) continue;
            bool rec = false; for (uint32_t i = 0; i < nr; i++) rec |= b == rec_bufs[i];
            if (!rec) continue;
            if (getenv("RT_RN_REC_SCAN")[0] == '2') { rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE); return; }   // (the barrier alone)
            uint64_t slot = scan_next++ % SCANS;
            scans[slot].pipe = pipe; scans[slot].buf = b; scans[slot].frame = ind_frame;
            (((uint32_t *)rn_contents(scan_out)))[slot] = 0;
            uint32_t n = (uint32_t)(b->size / 20); uint8_t *cpu; uint64_t na = rn_ring_gpu(16, &cpu); memcpy(cpu, &n, 4);
            rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
            [e setComputePipelineState:scan_pso];
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, RN_OBJ(id<MTLBuffer>, b->mtl).gpuAddress + b->offset, 0);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, scan_out.gpuAddress + 4 * slot, 1);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, na, 2);
            [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
        } }
}
// (debugging) RT_RN_IN_SNAP=1: about once a second, just before the culling pass (5f0d1155426fb25f), its storage
// buffers (not the records it writes) are copied out and scanned on the CPU: words that look like the garbage in the bad
// records (0xAAAA...., 0xB6DB....), and 4 KB blocks changed since the last snapshot. The buffer the garbage shows up in
// first is the culling pass's bad input.
enum { INS_SLOTS = 32 };
static struct { id<MTLBuffer> back; uint64_t size; uint64_t *hash; uint32_t nhash; uint64_t junk; RnBuffer *src; } ins[INS_SLOTS];
static _Atomic int ins_busy;
static bool ins_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_IN_SNAP") != NULL; return v; }
static void in_snap(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset) {
    static uint64_t last; static uint32_t n_snap;
    if (!pipe || !strstr(pipe, "5f0d1155426fb25f") || !cmd->mtl) return;
    uint64_t now = rn_now();
    if (now - last < 1000000000ull || atomic_exchange(&ins_busy, 1)) return;
    last = now; uint32_t snap_no = ++n_snap;
    id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
    RnSet *set = nset ? sets[0] : NULL;
    if (!set) { ins_busy = 0; return; }
    uint32_t nr = nrec_bufs; bool any = false;
    uint64_t sizes[INS_SLOTS] = {0};
    for (uint32_t k = 0; k < set->nslot && k < INS_SLOTS; k++) {
        const RnSlot *sl = &set->slot[k]; RnBuffer *b = sl->obj;
        if ((sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) || !b || !b->mtl) continue;
        bool rec = false; for (uint32_t i = 0; i < nr; i++) rec |= b == rec_bufs[i];
        if (rec) continue;
        uint64_t off = b->offset + sl->offset, size = sl->range == VK_WHOLE_SIZE || sl->range > b->size - sl->offset ? b->size - sl->offset : sl->range;
        size = MIN(size, (uint64_t)96 << 20) & ~3ull;
        if (!size) continue;
        if (ins[k].size < size) {
            if (ins[k].back) rn_resident((__bridge void *)ins[k].back, false);
            ins[k].back = [d newBufferWithLength:size options:MTLResourceStorageModeShared];
            rn_resident((__bridge void *)ins[k].back, true); ins[k].size = size;
            free(ins[k].hash); ins[k].nhash = 0; ins[k].hash = calloc((size + 4095) / 4096, 8);
        }
        if (ins[k].src != b) { ins[k].src = b; ins[k].nhash = 0; }
        if (!any) { rn_resident_commit(); rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE); any = true; }
        [e copyFromBuffer:RN_OBJ(id<MTLBuffer>, b->mtl) sourceOffset:off toBuffer:ins[k].back destinationOffset:0 size:size];
        sizes[k] = size;
    }
    if (!any) { ins_busy = 0; return; }
    rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
    uint64_t *sz = malloc(sizeof sizes); memcpy(sz, sizes, sizeof sizes);
    rn_cb_done(cmd->mtl, ^(double start, double end, NSError *error) {
        char line[2048]; int at = 0; bool news = false;
        for (uint32_t k = 0; k < INS_SLOTS; k++) {
            if (!sz[k]) continue;
            const uint32_t *w = rn_contents(ins[k].back); uint64_t nw = sz[k] / 4, junk = 0, first_junk = UINT64_MAX;
            for (uint64_t i = 0; i < nw; i++) { uint32_t h = w[i] >> 16; if (h == 0xAAAA || h == 0xB6DB || h == 0xAAAB) { if (!junk++) first_junk = i; } }
            uint32_t nb = (uint32_t)((sz[k] + 4095) / 4096), changed = 0;
            for (uint32_t bi = 0; bi < nb; bi++) {
                const uint8_t *p = (const uint8_t *)w + 4096ull * bi; uint64_t len = MIN(4096ull, sz[k] - 4096ull * bi), h = 1469598103934665603ull;
                for (uint64_t i = 0; i < len; i += 8) h = (h ^ *(const uint64_t *)(p + i)) * 1099511628211ull;
                if (ins[k].nhash && ins[k].hash[bi] != h) changed++;
                ins[k].hash[bi] = h;
            }
            bool fresh = ins[k].nhash == 0; ins[k].nhash = nb;
            if (junk != ins[k].junk) news = true;
            if (at < 1900) at += snprintf(line + at, sizeof line - at, " [%u: %lluKB junk %llu%s chg %u/%u]", k, (unsigned long long)(sz[k] >> 10), (unsigned long long)junk, fresh ? " new" : "", changed, nb);
            if (junk > ins[k].junk && first_junk != UINT64_MAX) {
                const uint32_t *q = w + (first_junk & ~7ull);
                RN_LOG("input snapshot %u: binding %u (%p) has %llu garbage-looking words (was %llu); first at 0x%llx: %08x %08x %08x %08x %08x %08x %08x %08x\n", snap_no, k, (void *)ins[k].src,
                       (unsigned long long)junk, (unsigned long long)ins[k].junk, (unsigned long long)(first_junk * 4), q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
            }
            ins[k].junk = junk;
        }
        if (news || snap_no % 20 == 1) RN_LOG("input snapshot %u t=%.1f:%s\n", snap_no, rn_now() / 1e9, line);
        free(sz); ins_busy = 0;
    });
}
// (debugging) RT_RN_GEO_SCAN=1: once a second, for one frame, before every dispatch that binds sparse geometry buffer 1
// or 2 (the 32 MB pools), a kernel counts words like 0xAAAA.... in all of it. Where the count goes up between two
// dispatches, the first of them (or what ran between them) wrote the garbage the culling pass then reads.
enum { GEO_SCANS = 4096 };
static struct { const char *pipe; uint64_t frame, round; int buf; } geo[GEO_SCANS];
static id<MTLBuffer> geo_out; static id<MTLComputePipelineState> geo_pso; static _Atomic uint64_t geo_next, geo_done;
static uint64_t geo_round, geo_frame = UINT64_MAX;
static bool geo_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_GEO_SCAN") != NULL; return v; }
static void geo_scan(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset) {
    static dispatch_once_t once; static uint64_t last_t;
    dispatch_once(&once, ^{
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void rn_geo_scan(device const uint *w [[buffer(0)]], device atomic_uint *out [[buffer(1)]], constant uint &n [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
            "  if (tid >= n) return; uint h = w[tid] >> 16; if (h == 0xAAAAu) atomic_fetch_add_explicit(out, 1u, memory_order_relaxed); }\n";
        NSError *err = nil; id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&err];
        id<MTLFunction> f = [lib newFunctionWithName:@"rn_geo_scan"];
        geo_pso = f ? [d newComputePipelineStateWithFunction:f error:&err] : nil;
        geo_out = [d newBufferWithLength:4 * GEO_SCANS options:MTLResourceStorageModeShared];
        rn_resident((__bridge void *)geo_out, true); rn_resident_commit();
        RN_LOG("geometry scan: %s\n", geo_pso ? "on" : err.localizedDescription.UTF8String);
    });
    if (!geo_pso) return;
    uint64_t now = rn_now();
    if (geo_frame != ind_frame) {   // a new frame: a round starts if a second has gone by and the last round is read
        if (now - last_t > 1000000000ull && geo_done == geo_next) { last_t = now; geo_round++; geo_frame = ind_frame; }
        else return;
    }
    for (uint32_t si = 0; si < nset; si++) { RnSet *set = sets[si]; if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot; k++) { const RnSlot *sl = &set->slot[k]; RnBuffer *b = sl->obj;
            if ((sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) || !b || !b->mtl) continue;
            extern int rn_sparse_index(void *); int bi = rn_sparse_index(b->mtl);
            if (bi != 1 && bi != 2) continue;
            uint64_t slot = geo_next % GEO_SCANS;
            if (geo_next - geo_done >= GEO_SCANS) return;
            geo[slot].pipe = pipe; geo[slot].frame = ind_frame; geo[slot].round = geo_round; geo[slot].buf = bi;
            (((uint32_t *)rn_contents(geo_out)))[slot] = 0;
            uint32_t n = (uint32_t)(RN_OBJ(id<MTLBuffer>, b->mtl).length / 4); uint8_t *cpu; uint64_t na = rn_ring_gpu(16, &cpu); memcpy(cpu, &n, 4);
            rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
            [e setComputePipelineState:geo_pso];
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, RN_OBJ(id<MTLBuffer>, b->mtl).gpuAddress, 0);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, geo_out.gpuAddress + 4 * slot, 1);
            rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, na, 2);
            [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
            geo_next++;
        } }
}
// at the periodic log: rounds 4+ frames old, in order; per buffer, the dispatches between which the count went up
static void geo_report(void) {
    static uint32_t last[3]; static const char *lastpipe[3]; static int said; static uint64_t last_round;
    while (geo_done < geo_next) {
        uint64_t slot = geo_done % GEO_SCANS;
        if (geo[slot].frame + 4 > ind_frame) break;
        uint32_t v = (((const uint32_t *)rn_contents(geo_out)))[slot]; int bi = geo[slot].buf;
        if (geo[slot].round != last_round) { last_round = geo[slot].round; lastpipe[1] = lastpipe[2] = "(start of round)"; }
        if (v > last[bi] && said < 60) { said++;
            RN_LOG("geometry scan: buffer %d went from %u to %u 0xAAAA words (round %llu): between %s and %s\n", bi, last[bi], v, (unsigned long long)geo[slot].round,
                   lastpipe[bi] ? lastpipe[bi] : "-", geo[slot].pipe ? geo[slot].pipe : "-"); }
        last[bi] = v; lastpipe[bi] = geo[slot].pipe; geo_done++;
    }
}
// (debugging) RT_RN_WORD_WATCH=<byte offset in hex>: one word of sparse geometry buffer 0 (the mesh table entry whose
// index count goes bad), copied out before every dispatch that binds the buffer, in one frame a second. Logged where it
// changes, with the dispatches either side.
enum { WW_SLOTS = 8192 };
static struct { const char *pipe; uint64_t frame; } ww[WW_SLOTS];
static id<MTLBuffer> ww_out; static _Atomic uint64_t ww_next, ww_done; static uint64_t ww_frame = UINT64_MAX, ww_off;
static bool ww_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("RT_RN_WORD_WATCH"); v = e != NULL; if (e) ww_off = strtoull(e, NULL, 16) & ~3ull; } return v; }
static void word_watch(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset) {
    static uint64_t last_t;
    if (!ww_out) { ww_out = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:4 * WW_SLOTS options:MTLResourceStorageModeShared];
                   rn_resident((__bridge void *)ww_out, true); rn_resident_commit(); RN_LOG("word watch: buffer 0 at 0x%llx\n", (unsigned long long)ww_off); }
    uint64_t now = rn_now();
    if (ww_frame != ind_frame) {
        if (now - last_t > 1000000000ull && ww_done == ww_next) { last_t = now; ww_frame = ind_frame; } else return;
    }
    for (uint32_t si = 0; si < nset; si++) { RnSet *set = sets[si]; if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot; k++) { const RnSlot *sl = &set->slot[k]; RnBuffer *b = sl->obj;
            if ((sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && sl->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) || !b || !b->mtl) continue;
            extern int rn_sparse_index(void *); if (rn_sparse_index(b->mtl) != 0) continue;
            if (ww_next - ww_done >= WW_SLOTS) return;
            uint64_t slot = ww_next % WW_SLOTS; ww[slot].pipe = pipe; ww[slot].frame = ind_frame;
            rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
            [e copyFromBuffer:RN_OBJ(id<MTLBuffer>, b->mtl) sourceOffset:ww_off toBuffer:ww_out destinationOffset:4 * slot size:4];
            rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
            ww_next++; return;
        } }
}
static void word_watch_report(void) {
    static uint32_t last; static const char *lastpipe = "-"; static int said; static bool started;
    while (ww_done < ww_next) {
        uint64_t slot = ww_done % WW_SLOTS;
        if (ww[slot].frame + 4 > ind_frame) break;
        uint32_t v = (((const uint32_t *)rn_contents(ww_out)))[slot];
        if ((!started || v != last) && said < 80) { said++;
            RN_LOG("word watch: t=%.1f frame %llu: 0x%08x -> 0x%08x between %s and %s\n", rn_now() / 1e9, (unsigned long long)ww[slot].frame, last, v, lastpipe, ww[slot].pipe ? ww[slot].pipe : "-"); }
        started = true; last = v; lastpipe = ww[slot].pipe ? ww[slot].pipe : "-"; ww_done++;
    }
}
// (debugging) RT_RN_TABLE_WATCH=1: once a second, before the culling pass, the first 256 KB of sparse buffer 0 (the mesh
// table its index counts come from, 80-byte entries) copied out; entries whose index count turned absurd are logged with
// their bytes before and after and the copies that wrote them since the last look
static id<MTLBuffer> tw_back[2]; static double tw_t[2]; static _Atomic int tw_busy; static int tw_cur;
static bool tw_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_TABLE_WATCH") != NULL; return v; }
static void table_watch(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset) {
    static uint64_t last;
    if (!pipe || !strstr(pipe, "5f0d1155426fb25f") || !cmd->mtl) return;
    uint64_t now = rn_now();
    if (now - last < 1000000000ull || atomic_exchange(&tw_busy, 1)) return;
    RnBuffer *b0 = NULL;
    for (uint32_t si = 0; si < nset && !b0; si++) { RnSet *set = sets[si]; if (!set || set->nslot > 256) continue;
        for (uint32_t k = 0; k < set->nslot; k++) { RnBuffer *b = set->slot[k].obj; extern int rn_sparse_index(void *);
            if (set->slot[k].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && b && b->mtl && rn_sparse_index(b->mtl) == 0) { b0 = b; break; } } }
    if (!b0) { tw_busy = 0; return; }
    last = now;
    if (!tw_back[0]) for (int i = 0; i < 2; i++) { tw_back[i] = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:256u << 10 options:MTLResourceStorageModeShared];
                                                   rn_resident((__bridge void *)tw_back[i], true); }
    rn_resident_commit();
    int cur = tw_cur; tw_cur ^= 1;
    rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
    [e copyFromBuffer:RN_OBJ(id<MTLBuffer>, b0->mtl) sourceOffset:0 toBuffer:tw_back[cur] destinationOffset:0 size:256u << 10];
    rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
    double t = now / 1e9;
    rn_cb_done(cmd->mtl, ^(double start, double end, NSError *error) {
        static int said; static bool have_prev;
        const uint8_t *now_b = rn_contents(tw_back[cur]), *prev_b = rn_contents(tw_back[cur ^ 1]);
        uint32_t bad = 0, newbad = 0;
        for (uint32_t i = 0; i < (256u << 10) / 80; i++) {
            uint32_t m7 = *(const uint32_t *)(now_b + 80ull * i + 28), p7 = *(const uint32_t *)(prev_b + 80ull * i + 28);
            if (m7 <= (1u << 24)) continue;
            bad++;
            if (have_prev && p7 <= (1u << 24) && said < 30) { said++; newbad++;
                const uint32_t *a = (const uint32_t *)(prev_b + 80ull * i), *z = (const uint32_t *)(now_b + 80ull * i);
                RN_LOG("table watch: t=%.1f entry %u went bad: index count 0x%08x -> 0x%08x\n", t, i, p7, m7);
                RN_LOG("table watch:   before %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
                       a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12],a[13],a[14],a[15],a[16],a[17],a[18],a[19]);
                RN_LOG("table watch:   after  %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
                       z[0],z[1],z[2],z[3],z[4],z[5],z[6],z[7],z[8],z[9],z[10],z[11],z[12],z[13],z[14],z[15],z[16],z[17],z[18],z[19]);
                extern void rn_table_copies(uint64_t, uint64_t, double); rn_table_copies(80ull * i, 80, tw_t[cur ^ 1] - 0.5);
            }
        }
        static uint32_t last_bad; if (bad != last_bad) { RN_LOG("table watch: t=%.1f %u entries with an absurd index count (%u new)\n", t, bad, newbad); last_bad = bad; }
        tw_t[cur] = t; have_prev = true; tw_busy = 0;
    });
}
// (debugging) RT_RN_OR_HUNT=1: before every compute dispatch, a kernel counts words of the mesh table (the first 256 KB of
// sparse buffer 0) whose top half is 0xAAAA, the mark of the view-mask OR that ruins its entries. The dispatch before the
// count first goes up is the writer (or what ran between it and the next dispatch: a render pass, a copy).
enum { OH_SLOTS = 1u << 20 };
static struct { const char *pipe; uint64_t frame; double t; } oh[OH_SLOTS];
static id<MTLComputePipelineState> oh_pso;
static id<MTLBuffer> oh_out; static uint64_t oh_next, oh_done; static pthread_mutex_t oh_mu = PTHREAD_MUTEX_INITIALIZER;
static bool oh_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_OR_HUNT") != NULL; return v; }
static void or_hunt(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void rn_hash_scan(device const uint *w [[buffer(0)]], device atomic_uint *out [[buffer(1)]], constant uint &n [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"
            "  if (tid >= n) return; uint v = w[tid]; if (v) atomic_fetch_xor_explicit(out, v * (tid * 2u + 1u) * 2654435761u, memory_order_relaxed); }\n";
        NSError *err = nil; id<MTLDevice> d = RN_OBJ(id<MTLDevice>, rn_gpu.mtl);
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&err];
        id<MTLFunction> f = [lib newFunctionWithName:@"rn_hash_scan"];
        oh_pso = f ? [d newComputePipelineStateWithFunction:f error:&err] : nil;
        if (!oh_pso) RN_LOG("or hunt: %s\n", err.localizedDescription.UTF8String);
    });
    if (!oh_pso) return;
    extern void *rn_sparse_mtl(int); void *b0 = rn_sparse_mtl(0);
    if (!b0) return;
    if (!oh_out) { oh_out = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:4 * OH_SLOTS options:MTLResourceStorageModeShared];
                   rn_resident((__bridge void *)oh_out, true); rn_resident_commit(); RN_LOG("or hunt: on\n"); }
    pthread_mutex_lock(&oh_mu);
    if (oh_next - oh_done >= OH_SLOTS) { pthread_mutex_unlock(&oh_mu); return; }
    uint64_t slot = oh_next % OH_SLOTS; oh_next++;
    oh[slot].pipe = pipe; oh[slot].frame = ind_frame; oh[slot].t = rn_now() / 1e9;
    pthread_mutex_unlock(&oh_mu);
    (((uint32_t *)rn_contents(oh_out)))[slot] = 0;
    uint32_t n = (256u << 10) / 4; uint8_t *cpu; uint64_t na = rn_ring_gpu(16, &cpu); memcpy(cpu, &n, 4);
    rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
    [e setComputePipelineState:oh_pso];
    rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, RN_OBJ(id<MTLBuffer>, b0).gpuAddress, 0);
    rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, oh_out.gpuAddress + 4 * slot, 1);
    rn_bind_address((__bridge void *)e, cmd->at, RN_COMP, na, 2);
    [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);
}
static void or_hunt_report(void) {
    static uint32_t last; static const char *lastpipe = "-"; static uint64_t lastframe; static int said;
    pthread_mutex_lock(&oh_mu);
    while (oh_done < oh_next) {
        uint64_t slot = oh_done % OH_SLOTS;
        if (oh[slot].frame + 4 > ind_frame) break;
        uint32_t v = (((const uint32_t *)rn_contents(oh_out)))[slot];
        if (v != last && said < 400) { said++;
            RN_LOG("or hunt: t=%.2f mesh table checksum %08x -> %08x between %s (frame %llu) and %s (frame %llu)\n", oh[slot].t, last, v, lastpipe, (unsigned long long)lastframe,
                   oh[slot].pipe ? oh[slot].pipe : "-", (unsigned long long)oh[slot].frame); }
        last = v; lastpipe = oh[slot].pipe ? oh[slot].pipe : "-"; lastframe = oh[slot].frame; oh_done++;
    }
    pthread_mutex_unlock(&oh_mu);
}
// at the periodic log: walk the scans finished (older than 4 frames) in order; report where a buffer's count went up
static void rec_scan_report(void) {
    static uint64_t done; static RnBuffer *bufs[16]; static uint32_t last[16]; static const char *lastpipe[16]; static int said;
    uint64_t upto = scan_next;
    for (; done < upto && said < 30; done++) {
        uint64_t slot = done % SCANS;
        if (scans[slot].frame + 4 > ind_frame) break;
        uint32_t v = (((const uint32_t *)rn_contents(scan_out)))[slot];
        int bi = 0; while (bi < 16 && bufs[bi] && bufs[bi] != scans[slot].buf) bi++;
        if (bi == 16) continue;
        if (!bufs[bi]) { bufs[bi] = scans[slot].buf; last[bi] = v; lastpipe[bi] = scans[slot].pipe; continue; }
        if (v > last[bi] + 16) { said++;
            RN_LOG("record scan: buffer %p: %u -> %u bad records between the scan before %s and the one before %s (frame %llu)\n",
                   (void *)bufs[bi], last[bi], v, lastpipe[bi] ? lastpipe[bi] : "?", scans[slot].pipe ? scans[slot].pipe : "?", (unsigned long long)scans[slot].frame); }
        last[bi] = v; lastpipe[bi] = scans[slot].pipe;
    }
    if (upto - done > SCANS / 2) done = upto - SCANS / 4;
}
static RnBuffer *call_args, *call_cnt; static uint64_t call_aoff, call_coff;   // (count_draw, for the next icb_encode; one thread records a command buffer)
static bool icb_encode(RnCmd *cmd, Draw *d, uint64_t rec, uint64_t cnt, uint32_t max) {
    if (!cmd->pre_ok) {   // (this pass, and passes like it, are split from now on)
        static _Atomic int said;
        if (said++ < 64) RN_LOG("indirect count draws: frame %llu: %s drew nothing (a pass not split, %ux%u)\n", (unsigned long long)ind_frame, d->pipe ? d->pipe->name : "?", cmd->rt_w, cmd->rt_h);
        icb_learn(cmd); return false;
    }
    cmd->ind_used = true;
    RnPipeline *p = d->pipe;
    RnBuffer *ib = d->ib ? d->ib : PTR(rd64(d->args + 0x78));
    if (!p || !ib || !ib->mtl || !icb_pso(0)) return false;
    uint64_t ioff = d->ib ? d->ib_off : d->indirect ? 0 : (uint64_t)(int64_t)(int32_t)rd32(d->args + 0x6c);
    uint64_t ctr;
    void *icb = icb_frame(&ctr);
    id<MTL4ComputeCommandEncoder> __unsafe_unretained e = (__bridge id<MTL4ComputeCommandEncoder>)rn_cmd_pre_enc(cmd);
    if (!icb || !e) return false;
    rn_resident_commit();   // (an indirect command buffer made just now)
    uint8_t *cpu;
    uint32_t call = call_next++;
    { __typeof__(calls[0]) *k = &calls[call % CALLS]; k->pipe = p->name; k->args = call_args; k->cnt = call_cnt; k->aoff = call_aoff; k->coff = call_coff;
      k->frame = ind_frame; k->max = max; k->sparse = call_args && call_args->sparse; }
    uint32_t prm[4] = {max, (uint32_t)p->prim, ICB_CMDS, call};
    uint64_t pa = rn_ring_gpu(16, &cpu); memcpy(cpu, prm, sizeof prm);
    MTLResourceID rid = ((__bridge id<MTLIndirectCommandBuffer>)icb).gpuResourceID;
    uint64_t ia = rn_ring_gpu(16, &cpu); memcpy(cpu, &rid, sizeof rid);
    uint64_t ra = rn_ring_gpu(16, &cpu); memset(cpu, 0, 16);   // (nothing runs if the kernels never do)
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, rec, 0);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, cnt, 1);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, pa, 2);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, ia, 3);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, ra, 4);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, RN_OBJ(id<MTLBuffer>, ib->mtl).gpuAddress + ib->offset + ioff, 5);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, icb_stats.gpuAddress, 6);
    rn_bind_address((__bridge void *)e, cmd->pre_at, RN_COMP, ctr, 7);
    [e setComputePipelineState:icb_pso(0)];   // the call's commands and range
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    if (icb_each()) {
        rn_count_site(1); rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE);   // (the range, before the kernel that reads it)
        [e setComputePipelineState:icb_pso(d->index32 ? 2 : 1)];
        [e dispatchThreadgroups:MTLSizeMake((max + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        // The second kernel reads the range the first one writes, so it waits for it. The first kernels of different
        // calls touch nothing of each other's but the shared counters (atomics), so they all run first, then one
        // barrier, then all the second kernels (rn_icb_flush, when the pass ends).
        if (cmd->nicb_jobs == cmd->cicb_jobs) {
            cmd->cicb_jobs = cmd->cicb_jobs ? cmd->cicb_jobs * 2 : 64;
            cmd->icb_jobs = realloc(cmd->icb_jobs, cmd->cicb_jobs * sizeof *cmd->icb_jobs);
        }
        struct RnIcbJob *j = &cmd->icb_jobs[cmd->nicb_jobs++];
        j->rec = rec; j->params = pa; j->icb = ia; j->range = ra;
        j->index = RN_OBJ(id<MTLBuffer>, ib->mtl).gpuAddress + ib->offset + ioff;
        j->groups = (max + 63) / 64; j->index32 = d->index32;
    }
    d->icb = icb; d->icb_range = ra;
    icb_slots += max;
    static _Atomic uint64_t last; uint64_t now = rn_now(), was = last;
    if (now - was > 3000000000ull && atomic_compare_exchange_strong(&last, &was, now)) {
        const uint32_t *c = rn_contents(icb_stats);
        static uint32_t p0, p1; static uint64_t ps, pf;
        uint64_t sl = icb_slots, fr = ind_frame, frames = fr > pf ? fr - pf : 1;
        RN_LOG("indirect count draws: t=%.1f a frame: %u calls, %u records run of %llu slots; so far %u records refused, %u counts over their maximum, %u calls with no commands left\n",
               now / 1e9, (uint32_t)((c[1] - p1) / frames), (uint32_t)((c[0] - p0) / frames), (unsigned long long)((sl - ps) / frames), c[2], c[3], c[4]);
        if (rec_scan_on() && scan_out) rec_scan_report();
        if (geo_on() && geo_out) geo_report();
        if (oh_on() && oh_out) or_hunt_report();
        { extern void rn_list_check_tick(void); rn_list_check_tick(); }
        if (ww_on() && ww_out) word_watch_report();
        static bool told;
        if (c[2] && !told) {
            told = true;
            uint32_t call = c[12]; __typeof__(calls[0]) *k = &calls[call % CALLS];
            bool fresh = call_next - call < CALLS;
            RN_LOG("indirect count draws: the FIRST refused record: call %u (%s, frame %llu, now %llu): %s, records in buffer %p (%llu bytes%s) at 0x%llx, count in %p at 0x%llx, maximum %u; "
                   "record %u of %u: count %u instances %u first index %u base vertex %d first instance 0x%x\n",
                   call, fresh ? "known" : "too old", (unsigned long long)k->frame, (unsigned long long)ind_frame, fresh && k->pipe ? k->pipe : "?",
                   (void *)k->args, k->args ? (unsigned long long)k->args->size : 0ull, k->sparse ? ", sparse" : "", (unsigned long long)k->aoff,
                   (void *)k->cnt, (unsigned long long)k->coff, k->max, c[18], c[19], c[13], c[14], c[15], (int32_t)c[16], c[17]);
            if (fresh && k->args) RN_LOG("indirect count draws: that record buffer: memory %p type %u, %s, usage 0x%x; its count buffer: memory %p type %u, %s\n",
                (void *)k->args->mem, k->args->mem ? k->args->mem->type : 99, k->args->mem && k->args->mem->map ? "CPU-visible" : "GPU only", k->args->usage,
                k->cnt ? (void *)k->cnt->mem : NULL, k->cnt && k->cnt->mem ? k->cnt->mem->type : 99, k->cnt && k->cnt->mem && k->cnt->mem->map ? "CPU-visible" : "GPU only");
            if (fresh && k->args && k->args->sparse) rn_sparse_check(k->args->mtl, k->args->offset + k->aoff, 20ull * k->max, "the refused call's records");
        }
        if (c[2]) RN_LOG("indirect count draws: a refused record (one in 4096): count %u instances %u first index %u base vertex %d first instance %u, record %u of %u\n",
                         c[24], c[25], c[26], (int32_t)c[27], c[28], c[29], c[30]);
        p0 = c[0]; p1 = c[1]; ps = sl; pf = fr;
    }
    return true;
}

// An indirect count draw (vkCmdDrawIndexedIndirectCount): up to max 20-byte records at args_+aoff, as many as the
// count at cnt_+coff says. d holds everything else the draw needs (ind / ind_off are set here).
static void count_draw(Draw *dp, uint64_t ctx, RnBuffer *args_, uint64_t aoff, RnBuffer *cnt_, uint64_t coff, uint32_t max) {
    Draw d = *dp;
    d.ind = args_; d.ind_off = aoff;
    if (rn_dry()) { draw(&d); return; }   // (its checks, on the engine's own first record)
    if (icb_on()) {   // the records the GPU counted, from an indirect command buffer
        static int off = -1; if (off < 0) off = getenv("RT_RN_NO_COUNT_DRAWS") != NULL;
        RnCmd *cmd = PTR(rd64(rd64(ctx + DCTX_CMD)));
        if (off || !args_->mtl || !cnt_->mtl || aoff + 20ull * max > args_->size || coff + 4 > cnt_->size) return;
        if (!cmd || cmd->enc_kind != RN_ENC_RENDER || !rn_render_enc(cmd)) return;
        if (max > CNT_MAX) { static _Atomic int said; if (!said++) RN_LOG("indirect count draws: a call of up to %u draws: only %u drawn\n", max, CNT_MAX); max = CNT_MAX; }
        call_args = args_; call_cnt = cnt_; call_aoff = aoff; call_coff = coff; rec_buf_note(args_); rec_buf_note(cnt_);
        if (!icb_encode(cmd, &d, RN_OBJ(id<MTLBuffer>, args_->mtl).gpuAddress + args_->offset + aoff,
                        RN_OBJ(id<MTLBuffer>, cnt_->mtl).gpuAddress + cnt_->offset + coff, max)) return;
        d.ind_own = true;
        draw(&d);
        return;
    }
    if (!count_copy()) {   // every record of the range, from the engine's buffer: the ones past the count are zero
        if (!getenv("RT_RN_NO_COUNT_DRAWS") && aoff + 20ull * max <= args_->size && zero_known(args_)) {
            if (max > CNT_MAX) { static _Atomic int said; if (!said++) RN_LOG("indirect count draws: a call of up to %u draws: only %u drawn\n", max, CNT_MAX); }
            d.ind_own = true; d.ind_reps = MIN(max, CNT_MAX);
            draw(&d);
        }
        return;
    }
    RnCmd *cmd = PTR(rd64(rd64(ctx + DCTX_CMD)));
    if (!cmd || cmd->enc_kind != RN_ENC_RENDER || !rn_render_enc(cmd)) return;   // (the encoder: its pass's targets are the call's key)
    RnBuffer copy;
    if (!cnt_entry(args_, aoff, cnt_, coff, max, cmd->ind_key, &copy)) return;
    static int look = -1; if (look < 0) look = getenv("RT_RN_COUNT_LOOK") != NULL;   // the copies and their statistics only: nothing drawn
    if (look) return;
    d.ind = &copy; d.ind_own = true; d.ind_off = 0; d.ind_reps = MIN(max, CNT_MAX);
    draw(&d);
}

typedef struct { int32_t argh, ibh, cnth, max, vboff, first, extra, count, push; bool nvb_rsp; int32_t nvb, pipe; } IndFrame;   // where a body keeps each (rbp-relative; nvb: rsp-relative if nvb_rsp; pipe 0: the bound one, ctx+0x1f8)
static void indirect_body(const IndFrame *F, uint64_t ctx, uint64_t args, uint64_t prog, uint64_t rbp, uint64_t rsp, uint64_t index32, uint32_t with_count) {
    uint64_t argh = rd64(rbp + F->argh), ibh = rd64(rbp + F->ibh);
    if (!argh) return;
    if (with_count) {   // (cnt_entry: the records are drawn from a copy the GPU trims to the count)
        uint64_t cnth = rd64(rbp + F->cnth); uint32_t max = rd32(rbp + F->max);
        RnBuffer *args_ = PTR(rd64(argh + 0x10)), *cnt_ = cnth ? PTR(rd64(cnth + 0x10)) : NULL;
        if (!args_ || !cnt_ || !max) return;
        uint64_t aoff = (uint64_t)(int64_t)(int32_t)(rd32(argh + 4) + rd32(rbp + F->extra)), coff = rd32(cnth + 4);
        Draw d = {ctx, PTR(rd64(F->pipe ? rbp + F->pipe : ctx + 0x1f8)), args, rbp + F->vboff, (int32_t)rd32(rbp + F->first), (int32_t)rd32(F->nvb_rsp ? rsp + F->nvb : rbp + F->nvb),
                  ibh != 0, index32 != 0, rbp + F->push, rd64(rsp + 0x50), rd32(rsp + 0x58),
                  ibh ? PTR(rd64(ibh + 0x10)) : NULL, 0, args_, aoff};
        d.npush = push_dwords(prog); d.pflags = rd8(prog + 0x8d8);
        count_draw(&d, ctx, args_, aoff, cnt_, coff, max);
        return;
    }
    Draw d = {ctx, PTR(rd64(F->pipe ? rbp + F->pipe : ctx + 0x1f8)), args, rbp + F->vboff, (int32_t)rd32(rbp + F->first), (int32_t)rd32(F->nvb_rsp ? rsp + F->nvb : rbp + F->nvb),
              ibh != 0, index32 != 0, rbp + F->push, rd64(rsp + 0x50), rd32(rsp + 0x58),   // the record's own index buffer keeps its offset
              ibh ? PTR(rd64(ibh + 0x10)) : NULL, 0, PTR(rd64(argh + 0x10)), 0};
    d.npush = push_dwords(prog); d.pflags = rd8(prog + 0x8d8);
    if (!d.ind) return;
    uint64_t base = (uint64_t)(int64_t)(int32_t)(rd32(argh + 4) + rd32(rbp + F->extra));
    uint32_t n = rd32(rbp + F->count);
    if (base + 20ull * n > d.ind->size) { static _Atomic int said; if (!said++) RN_LOG("indirect draws: %u records at 0x%llx, past the end of their buffer (0x%llx bytes): not drawn\n", n, (unsigned long long)base, (unsigned long long)d.ind->size); return; }
    for (uint32_t i = 0; i < n; i++) { d.ind_off = base + 20ull * i; draw(&d); }
}

void rn_draw_indexed_indirect(uint64_t ctx, uint64_t args, uint64_t prog, uint64_t rbp, uint64_t rsp, uint64_t index32, uint32_t with_count) {
    static const IndFrame F = {-0x40, -0x60, -0x50, 0x1a0, 0x00, -0x70, 0x178, 0x180, -0x20, true, 0x40};
    indirect_body(&F, ctx, args, prog, rbp, rsp, index32, with_count);
}
// the second indirect draw body (chunk ending at 140b69be3, reached in levels), at its DrawIndexedIndirect(Count) calls
// (140b69bdd, 140b69bc2): ctx (rbx), record (r13), prog (r12), index type (r14d); the same things at other places in
// its frame: arguments' holder [rbp-0x38] plus [rbp+0x188], [rbp+0x190] records or up to [rbp+0x1b0] with the count in
// holder [rbp-0x48]; index buffer holder [rbp-0x50]; vertex buffers first [rbp-0x70] count [rbp-0x6c] offsets
// [rbp+0x10]; push values [rbp-0x18]; sets [rsp+0x50] / [rsp+0x58]. Its pipeline is [rbp-0x68]: the body only stores
// it as the bound one (ctx+0x1f8) after the draw.
void rn_draw_indexed_indirect2(uint64_t ctx, uint64_t args, uint64_t prog, uint64_t rbp, uint64_t rsp, uint64_t index32, uint32_t with_count) {
    static const IndFrame F = {-0x38, -0x50, -0x48, 0x1b0, 0x10, -0x70, 0x188, 0x190, -0x18, false, -0x6c, -0x68};
    indirect_body(&F, ctx, args, prog, rbp, rsp, index32, with_count);
}

// ---------------- compute ----------------
// the dispatch body (chunk 140b6e30d), at its dispatch calls (140b6e3cf indirect, 140b6e3e2): ctx (rbx), pipeline
// (r12), program flags (r15+0x8d8), frame (rbp). Sets [rbp-0x79] / [rbp-0x71], push values [rbp-0x31]: 2 dwords per
// flag 0x20 / 0x40, then (ctx+0x1f0)+0xa30 more; groups [rbp-0x3d] / [rbp-0x41] / [rbp+0x67]; indirect: holder r13
// (+0x04 offset, +0x10 buffer) plus [rbp+0x77].
static struct { _Atomic uint64_t n, skipped; } cs;
// dry run: what this dispatch would ask of the GPU (its group counts, or its indirect arguments where the CPU can
// read them): over 2^26 threads, or an indirect buffer that is missing or too short, is logged (3 times a pipeline)
static void dry_dispatch(RnPipeline *p, uint64_t rbp, uint64_t holder) {
    const RnShaderInfo *si = p->stage[RN_COMP];
    uint64_t tg = si ? (uint64_t)MAX(si->wg[0], 1u) * MAX(si->wg[1], 1u) * MAX(si->wg[2], 1u) : 1;
    uint32_t g[3] = {0}; const char *what = NULL; bool known = true;
    if (holder) {
        RnBuffer *b = PTR(rd64(holder + 0x10));
        uint64_t off = (uint64_t)(int64_t)(int32_t)(rd32(holder + 4) + rd32(rbp + 0x77));
        if (!b || !b->mtl) what = "indirect buffer missing";
        else if (b->offset + off + 12 > ((__bridge id<MTLBuffer>)b->mtl).length) what = "indirect arguments past the buffer";
        else if (b->mem && b->mem->map) memcpy(g, (const uint8_t *)b->mem->map + b->offset + off, 12);
        else known = false;   // GPU-written arguments: not readable here
    } else { g[0] = rd32(rbp - 0x3d); g[1] = rd32(rbp - 0x41); g[2] = rd32(rbp + 0x67); }
    if (!what && known && (uint64_t)g[0] * g[1] * g[2] * tg > (1ull << 26)) what = "over 2^26 threads";
    if (what && p->dry_bad++ < 3)
        RN_LOG("dry: dispatch %s: %s (%u x %u x %u groups of %llu%s)\n", p->name, what, g[0], g[1], g[2], (unsigned long long)tg, holder ? ", indirect" : "");
}

// (debugging) RT_RN_LIST_CHECK=1: the instance lists' offsets and counts (the 320-byte buffer 467026ae clears, b9ec9eee
// lays out, 897846e5 counts up as it fills the lists and 8f3b1e6b reads) and the dispatch's own size, copied out before
// each dispatch of the four, with no barrier of ours. When a list runs past its room: the sequence that led to it.
#define LC_SLOTS 8192u
#define LC_SIZE 384u
static struct { const char *pipe; uint64_t frame; void *cmd; uint32_t groups[3]; bool ind; uint64_t push; uint32_t push2; uint64_t indoff; } lc[LC_SLOTS];
static id<MTLBuffer> lc_out; static uint64_t lc_next, lc_done; static pthread_mutex_t lc_mu = PTHREAD_MUTEX_INITIALIZER;
static int lc_on(void) { static int v = -1; if (v < 0) v = getenv("RT_RN_LIST_CHECK") != NULL; return v; }
static void list_check(id<MTL4ComputeCommandEncoder> e, RnCmd *cmd, const char *pipe, RnSet **sets, uint32_t nset, const uint32_t *push, uint32_t npush, RnBuffer *ind, uint64_t ind_off, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!pipe) return;
    int w = strstr(pipe, "467026ae6c0dc3a5") ? 0 : strstr(pipe, "b9ec9eee31b35e88") ? 1 : strstr(pipe, "897846e53434d6dc") ? 2 : strstr(pipe, "8f3b1e6b235bbc20") ? 3 : -1;
    if (w < 0 || !nset || !sets[0]) return;
    RnBuffer *b = NULL;
    for (uint32_t k = 0; k < sets[0]->nslot && k < 256; k++) { RnBuffer *x = sets[0]->slot[k].obj; if (sets[0]->slot[k].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && x && x->size == 0x140) b = x; }
    if (!b || !b->mtl) return;
    pthread_mutex_lock(&lc_mu);
    if (!lc_out) { lc_out = [RN_OBJ(id<MTLDevice>, rn_gpu.mtl) newBufferWithLength:LC_SLOTS * LC_SIZE options:MTLResourceStorageModeShared]; rn_resident((__bridge void *)lc_out, true); rn_resident_commit(); RN_LOG("list check: on\n"); }
    if (lc_next - lc_done >= LC_SLOTS) { pthread_mutex_unlock(&lc_mu); return; }
    uint64_t i = lc_next++ % LC_SLOTS;
    lc[i].pipe = pipe; lc[i].frame = ind_frame; lc[i].cmd = cmd; lc[i].groups[0] = gx; lc[i].groups[1] = gy; lc[i].groups[2] = gz; lc[i].ind = ind != NULL;
    lc[i].push = push && npush >= 2 ? *(const uint64_t *)push : 0; lc[i].push2 = push && npush >= 3 ? push[2] : 0; lc[i].indoff = ind_off;
    pthread_mutex_unlock(&lc_mu);
    [e copyFromBuffer:RN_OBJ(id<MTLBuffer>, b->mtl) sourceOffset:b->offset toBuffer:lc_out destinationOffset:i * LC_SIZE size:0x140];
    if (ind && ind->mtl) [e copyFromBuffer:RN_OBJ(id<MTLBuffer>, ind->mtl) sourceOffset:ind->offset + ind_off toBuffer:lc_out destinationOffset:i * LC_SIZE + 0x140 size:12];
}
static void list_check_line(uint64_t j) {
    uint64_t i = j % LC_SLOTS; const uint32_t *w = (const uint32_t *)(((const uint8_t *)rn_contents(lc_out)) + i * LC_SIZE);
    char s[1400]; int k = 0;
    for (int g = 0; g < 4; g++) { k += snprintf(s + k, sizeof s - k, " |"); for (int q = 0; q < 10; q++) k += snprintf(s + k, sizeof s - k, " %u+%u", w[g * 10 + q], w[40 + g * 10 + q]); }
    RN_LOG("list check: #%llu frame %llu cmd %p %.9s push %llx %x groups %u %u %u%s:%s\n", (unsigned long long)j, (unsigned long long)lc[i].frame, lc[i].cmd, lc[i].pipe, (unsigned long long)lc[i].push, lc[i].push2,
           lc[i].ind ? w[80] : lc[i].groups[0], lc[i].ind ? w[81] : lc[i].groups[1], lc[i].ind ? w[82] : lc[i].groups[2], lc[i].ind ? " (GPU)" : "", s);
}
static void list_check_report(void) {
    static int said, shown;
    pthread_mutex_lock(&lc_mu);
    while (lc_done < lc_next) {
        uint64_t i = lc_done % LC_SLOTS; if (lc[i].frame + 4 > ind_frame) break;
        const uint32_t *w = (const uint32_t *)(((const uint8_t *)rn_contents(lc_out)) + i * LC_SIZE);
        bool bad = false;
        for (int q = 0; q < 40; q++) { if (w[q] + (uint64_t)w[40 + q] > 196608) bad = true; if (q % 10 < 9 && w[q] + (uint64_t)w[40 + q] > w[q + 1] && w[40 + q]) bad = true; }
        if (lc_done > 6000 && shown < 24) { shown++; list_check_line(lc_done); }   // (what a good frame looks like)
        if (bad && said < 3) { said++; RN_LOG("list check: t=%.2f a list past its room at #%llu; the dispatches before and after:\n", rn_now() / 1e9, (unsigned long long)lc_done);
            for (uint64_t j = lc_done > 24 ? lc_done - 24 : 0; j < lc_done + 6 && j < lc_next; j++) list_check_line(j);
        }
        lc_done++;
    }
    pthread_mutex_unlock(&lc_mu);
}

// One compute dispatch, from plain arguments: the indirect arguments at ind+ind_off when ind is set, else gx x gy x gz
// groups. ctx is the draw context (for the debug aids); dry_rbp / dry_holder: id Tech 8's frame, for dry_dispatch.
static void dispatch_core(RnCmd *cmd, RnPipeline *p, uint64_t ctx, uint8_t f, RnSet **sets, uint32_t nset,
                          const uint32_t *push_src, uint32_t npush_all, RnBuffer *ind, uint64_t ind_off,
                          uint32_t gx, uint32_t gy, uint32_t gz, uint64_t dry_rbp, uint64_t dry_holder) {
    if (!cmd || !cmd->mtl || !p || !p->compute || !p->mtl) {
        cs.skipped++;
        static _Atomic int said; if (said++ < 20) RN_LOG("dispatch skipped: %s (cmd %p mtl %p pipe %p)\n", p ? p->name : "?", (void *)cmd, cmd ? cmd->mtl : NULL, (void *)p);
        return;
    }
    check_sets(p, sets, nset, NULL);   // debugging (RT_RN_CHECK_SETS): what this dispatch's shader can read
    check_push_addresses(p, f, (uint64_t)(uintptr_t)push_src);
    if (rn_dry()) { if (dry_rbp) dry_dispatch(p, dry_rbp, dry_holder); cs.skipped++; return; }
    if (rn_dbg_skip_name()[0] && rn_dbg_skip_match(p->name)) return;   // debugging aid (see draw)
    @autoreleasepool {
        if ((cmd->enc || cmd->pend_rp) && cmd->enc_kind != RN_ENC_COMPUTE) {
            rn_enc_end(cmd);
        }
        if (cmd->enc && rn_trace_split(cmd->enc, p->name)) rn_enc_end(cmd);
        if (cmd->enc && rn_prof_on() && cmd->prof >= 0 && !rn_prof_same(cmd, p->name)) rn_enc_end(cmd);   // profiling: one encoder per compute pipeline
        if (!cmd->enc) {
            id<MTLComputeCommandEncoder> ce = (__bridge_transfer id<MTLComputeCommandEncoder>)rn_prof_compute_encoder(cmd);
            cmd->enc = RN_RETAIN(ce); cmd->enc_kind = RN_ENC_COMPUTE;
            rn_clamp_reset(cmd);
            rn_order_begin_dispatches(cmd, cmd->enc);
            cmd->dbg_ctx = ctx; cmd->dbg_draws = cmd->dbg_skipped = 0; memset(cmd->dbg_tex, 0, sizeof cmd->dbg_tex); cmd->dbg_depth = NULL;
        }
        id<MTLComputeCommandEncoder> e = RN_OBJ(id<MTLComputeCommandEncoder>, cmd->enc);
        cmd->comp_dirty = true;   // (the engine's next barrier is encoded: rn_cmd_barrier)
        { static int db = -1; if (db < 0) db = getenv("RT_RN_DISPATCH_BARRIER") != NULL;   // (debugging) every dispatch after everything before it
          if (db) { rn_clamp_reset(cmd); rn_enc_barrier((__bridge void *)e, RN_ENC_COMPUTE); } }
        uint64_t clamped = 0;   // (before this dispatch's own pipeline and bindings: the clamp uses the table too)
        if (ind && ind->mtl) clamped = rn_clamp_groups((__bridge void *)e, cmd, ind, ind_off);
        if (rec_scan_on()) rec_scan((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset);
        if (oh_on()) or_hunt((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset);
        binds_of(p->name, sets, nset);
        if (lc_on()) list_check((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset, push_src, npush_all, ind, ind_off, gx, gy, gz);
        if (tw_on()) table_watch((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset);
        if (ww_on()) word_watch((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset);
        if (geo_on()) geo_scan((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset);
        if (ins_on()) in_snap((__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e, cmd, p->name, sets, nset);
        if (p->structures) rn_order_structures(cmd, p->structures);   // (it traces rays: after the builds)
        const RnShaderInfo *si = p->stage[RN_COMP];
        [e setComputePipelineState:RN_OBJ(id<MTLComputePipelineState>, p->mtl)];
        { extern bool rn_nan_before_dispatch(RnCmd *, void *, const char *, const RnShaderInfo *, RnSet **, uint32_t, uint32_t, uint32_t, uint32_t);   // debugging: rn_nan.m
          if (rn_nan_before_dispatch(cmd, (__bridge void *)e, p->name, si, sets, nset, ind ? 0 : gx, ind ? 0 : gy, ind ? 0 : gz))
              [e setComputePipelineState:RN_OBJ(id<MTLComputePipelineState>, p->mtl)]; }
        if (cmd->built && cmd->beside) order_writes(cmd, si, sets, nset);
        bind_sets(e, cmd->at, si, RN_COMP, sets, nset);
        rec_writer_note(p->name, sets, nset);
        if (si->push_index >= 0) {
            uint32_t npush = MIN(npush_all, 64u), push[64] = {0};
            if (npush) memcpy(push, push_src, 4ull * npush);
            rn_bind_bytes((__bridge void *)e, cmd->at, RN_COMP, push, sizeof push, (uint32_t)si->push_index);
        }
        MTLSize tg = MTLSizeMake(MAX(si->wg[0], 1u), MAX(si->wg[1], 1u), MAX(si->wg[2], 1u));
        if (ind) {
            if (!ind->mtl) { cs.skipped++; return; }
            id<MTLBuffer> __unsafe_unretained m = RN_OBJ(id<MTLBuffer>, ind->mtl);
            if (ind->mem && ind->mem->map) {   // CPU-visible arguments: a runaway size stalls the GPU until it is reset
                const uint32_t *g = (const uint32_t *)((const uint8_t *)ind->mem->map + ind->offset + ind_off);
                if ((uint64_t)g[0] * g[1] * g[2] > (1u << 22)) { static _Atomic int said; if (said++ < 8) RN_LOG("dispatch %s: indirect %u x %u x %u groups\n", p->name, g[0], g[1], g[2]); }
            }
            [(__bridge id<MTL4ComputeCommandEncoder>)(__bridge void *)e dispatchThreadgroupsWithIndirectBuffer:clamped ?: m.gpuAddress + ind->offset + ind_off threadsPerThreadgroup:tg];
        } else {
            if ((uint64_t)gx * gy * gz > (1u << 22)) { static _Atomic int said; if (said++ < 8) RN_LOG("dispatch %s: %u x %u x %u groups\n", p->name, gx, gy, gz); }
            if (gx && gy && gz) [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:tg];
        }
        { extern void rn_nan_after_dispatch(RnCmd *, void *, const char *, const RnShaderInfo *, RnSet **, uint32_t);   // debugging: rn_nan.m
          rn_nan_after_dispatch(cmd, (__bridge void *)e, p->name, si, sets, nset); }
        cmd->dbg_draws++;
        census(p->name, 1, ind != NULL, 0);
        if (rn_dbg_stage_wants(p->name)) for (uint32_t fi = 0; fi < si->nfield; fi++) {   // RT_RN_STAGES: the textures it writes
            const RnField *fl = &si->field[fi];
            RnSet *set = fl->set < nset ? sets[fl->set] : NULL;
            if (!set || fl->count != 1 || fl->kind != 'w') continue;
            uint32_t slot = rn_slot_of(set->layout, fl->binding, 0, set->nslot);
            RnImageView *v = slot != UINT32_MAX ? set->slot[slot].obj : NULL;
            if (v && v->magic == RN_VIEW_MAGIC && v->tex) rn_dbg_stage(p->name, v->tex, 'w');
        }
        rn_trail(cmd, p->name);
        rn_prof_name(cmd, p->name);
    }
    if (++cs.n % (rn_trace ? 2000 : 50000) == 0) RN_LOG("dispatches: %llu (%llu skipped)\n", cs.n, cs.skipped);
}

void rn_dispatch(uint64_t ctx, uint64_t pipe, uint64_t flags_at, uint64_t rbp, uint64_t holder) {
    RnCmd *cmd = PTR(rd64(rd64(ctx + DCTX_CMD)));
    uint8_t f = rd8(flags_at + 0x8d8);
    int32_t extra = (int32_t)rd32(rd64(ctx + 0x1f0) + 0xa30);
    uint32_t npush_all = (f & 0x20 ? 2 : 0) + (f & 0x40 ? 2 : 0) + (uint32_t)MAX(extra, 0);
    RnSet *sets[RN_SETS] = {0};
    uint32_t nset = MIN(rd32(rbp - 0x71), (uint32_t)RN_SETS);
    uint64_t list = rd64(rbp - 0x79);
    for (uint32_t i = 0; i < nset; i++) sets[i] = PTR(rd64(list + 8ull * i));
    RnBuffer *ind = holder ? PTR(rd64(holder + 0x10)) : NULL;
    uint64_t ind_off = holder ? (uint64_t)(int64_t)(int32_t)(rd32(holder + 4) + rd32(rbp + 0x77)) : 0;
    if (holder && !ind) { cs.skipped++; return; }
    dispatch_core(cmd, PTR(pipe), ctx, f, sets, nset, PTR(rbp - 0x31), npush_all, ind, ind_off,
                  holder ? 0 : rd32(rbp - 0x3d), holder ? 0 : rd32(rbp - 0x41), holder ? 0 : rd32(rbp + 0x67), rbp, holder);
}

// ---------------- Indy's MOTOR: vkCmdDrawIndexed ----------------
// draw() reads the dynamic state from an id Tech 8 draw context and the counts from its draw record; a Vulkan draw
// has them in the command buffer's state (rn_vk_indy.m), so it gets a context and record made from that state.
#include "rn_vk_indy.h"
// The context and record a Vulkan draw's state makes (the caller's frame holds them while the draw runs)
typedef struct { _Alignas(16) uint8_t ctx[0x500]; _Alignas(16) uint8_t rec[0x110]; uint64_t cmd_slot; } VkDrawFrame;
static void vk_draw_setup(RnCmd *cmd, RnVkState *vk, VkDrawFrame *f, Draw *d) {
    memset(f, 0, sizeof *f);
    f->cmd_slot = (uint64_t)(uintptr_t)cmd;
    *(uint64_t *)(f->ctx + DCTX_CMD) = (uint64_t)(uintptr_t)&f->cmd_slot;
    uint64_t state = (uint64_t)(vk->depth_bias ? 0x1000 : 0) | (uint64_t)(vk->stencil_reference & 0xff) << 20 |
                     (uint64_t)((vk->stencil_compare_mask | vk->stencil_write_mask) & 0xff) << 28;
    *(uint64_t *)(f->ctx + DCTX_STATE) = state;
    *(float *)(f->ctx + DCTX_BIAS_CONST) = vk->depth_bias_constant;
    *(float *)(f->ctx + DCTX_BIAS_SLOPE) = vk->depth_bias_slope;
    memcpy(f->ctx + DCTX_SCISSOR, vk->scissor, sizeof vk->scissor);
    memcpy(f->ctx + DCTX_VIEWPORT, vk->viewport, sizeof vk->viewport);
    int32_t nvb = 0;
    for (int32_t b = 0; b < 16; b++) if (vk->vb[b]) nvb = b + 1;
    memset(d, 0, sizeof *d);
    d->ctx = (uint64_t)(uintptr_t)f->ctx; d->pipe = vk->graphics; d->args = (uint64_t)(uintptr_t)f->rec;
    d->vb_offsets = (uint64_t)(uintptr_t)vk->vb_offset; d->first = 0; d->nvb = nvb; d->vbs = vk->vb;
    d->index32 = vk->index32;
    d->push = (uint64_t)(uintptr_t)vk->push; d->npush = vk->push_dwords;
    d->sets = (uint64_t)(uintptr_t)vk->graphics_sets; d->nset = RN_SETS;
    d->ib = vk->ib; d->ib_off = vk->ib_offset;
    d->dyn_raster = vk->dyn_raster; d->cull = vk->cull; d->ccw = vk->ccw;
}
// debugging (RT_RN_TARGET_CENSUS=<seconds>,<w>x<h>): every draw into a target of that size during one frame, that
// many seconds after the first draw - pipeline, counts, scissor and viewport
static void target_census(RnCmd *cmd, RnVkState *vk, const char *kind, uint32_t count, uint32_t inst) {
    static int init; static uint32_t secs, w, h; static uint64_t t0, frame = UINT64_MAX; static _Atomic int n;
    if (!init) { const char *e = getenv("RT_RN_TARGET_CENSUS"); init = 1; if (e) sscanf(e, "%u,%ux%u", &secs, &w, &h); t0 = rn_now(); }
    if (!w || cmd->rt_w != w || cmd->rt_h != h || rn_now() - t0 < (uint64_t)secs * 1000000000ull) return;
    if (frame == UINT64_MAX) frame = ind_frame;
    if (ind_frame != frame || n++ > 400) return;
    RnPipeline *p = vk->graphics;
    RN_LOG("census: %s %s count %u inst %u scissor %d,%d %dx%d viewport %d,%d %dx%d\n", kind, p ? p->name : "?", count, inst,
           vk->scissor[0], vk->scissor[1], vk->scissor[2], vk->scissor[3], vk->viewport[0], vk->viewport[1], vk->viewport[2], vk->viewport[3]);
    for (int b = 0; b < 4; b++) {   // the first bytes of each bound vertex buffer, where the CPU can see them
        RnBuffer *vb = vk->vb[b];
        if (!vb || !vb->mtl) continue;
        id<MTLBuffer> m = RN_OBJ(id<MTLBuffer>, vb->mtl);
        if (m.storageMode != MTLStorageModeShared) { RN_LOG("  vb%d: not shared\n", b); continue; }
        uint64_t o = vb->offset + vk->vb_offset[b];
        if (o + 96 > m.length) continue;
        char line[1024]; const uint32_t *w = (const uint32_t *)(((const uint8_t *)rn_contents(m)) + o); int at = 0;
        for (int i = 0; i < 24; i++) at += snprintf(line + at, sizeof line - at, "%s%08x", i % 8 ? " " : " | ", w[i]);
        RN_LOG("  vb%d at +%llu:%s\n", b, (unsigned long long)vk->vb_offset[b], line);
    }
    // the second pushed address's record (Indy's UI shaders: colour matrix rows, offset, texture indices, scale)
    extern const void *rn_bda_peek(uint64_t, uint64_t *);
    uint64_t a = vk->push_dwords >= 4 ? ((uint64_t)vk->push[2] | (uint64_t)vk->push[3] << 32) : 0, left = 0;
    const float *m = a ? rn_bda_peek(a, &left) : NULL;
    if (m && left >= 124) {
        const uint32_t *u = (const uint32_t *)m;
        RN_LOG("  record: m0 %x %x %x %x | rows %.3g %.3g %.3g %.3g / %.3g %.3g %.3g %.3g / %.3g %.3g %.3g %.3g / %.3g %.3g %.3g %.3g | add %.3g %.3g %.3g %.3g | m6 %.3g %.3g %.3g %.3g | tex %u mask %u scale %.3g\n",
               u[0], u[1], u[2], u[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15], m[16], m[17], m[18], m[19],
               m[20], m[21], m[22], m[23], m[24], m[25], m[26], m[27], u[28], u[29], m[30]);
        // what set 3's bindless array (binding 0) holds at the texture and mask indices
        RnSet *set = PTR(vk->graphics_sets[3]);
        for (int k = 0; k < 2 && set && set->layout && set->layout->nbind; k++) {
            uint32_t at = set->layout->first[0] + u[28 + k];
            RnImageView *v = at < set->nslot ? (RnImageView *)set->slot[at].obj : NULL;
            id<MTLTexture> t = v && v->magic == RN_VIEW_MAGIC && v->tex ? RN_OBJ(id<MTLTexture>, v->tex) : nil;
            RN_LOG("  %s %u: slot %u of %u: %s %lux%lu fmt %lu type %lu mips %lu swizzle %d%d%d%d\n", k ? "mask" : "tex", u[28 + k], at, set->nslot,
                   t ? "texture" : v ? "a view with no texture" : "empty", (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat,
                   (unsigned long)t.textureType, (unsigned long)t.mipmapLevelCount, t.swizzle.red, t.swizzle.green, t.swizzle.blue, t.swizzle.alpha);
        }
    } else if (a) RN_LOG("  record at %llx not readable\n", (unsigned long long)a);
}
void rn_vk_draw_indexed(RnCmd *cmd, RnVkState *vk, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                        int32_t vertex_offset, uint32_t first_instance) {
    target_census(cmd, vk, "indexed", index_count, instance_count);
    if (!vk->graphics) { st.no_pipe++; return; }
    if (!vk->ib) { cmd->dbg_skipped++; return; }
    VkDrawFrame f; Draw d;
    vk_draw_setup(cmd, vk, &f, &d);
    *(uint32_t *)(f.rec + 0x104) = index_count;
    d.ib_off = vk->ib_offset + (uint64_t)first_index * (vk->index32 ? 4 : 2);
    d.instances = instance_count; d.first_instance = first_instance; d.base_vertex = vertex_offset;
    draw(&d);
}
// vkCmdDrawIndexedIndirect(Count): VkDrawIndexedIndirectCommand records (20 bytes; another stride is not drawn).
// cnt NULL: n records; else up to n, as many as the count at cnt+cnt_off says.
void rn_vk_draw_indexed_indirect(RnCmd *cmd, RnVkState *vk, RnBuffer *args, uint64_t off, RnBuffer *cnt, uint64_t cnt_off,
                                 uint32_t n, uint32_t stride) {
    target_census(cmd, vk, cnt ? "indirect-count" : "indirect", n, 0);
    if (!vk->graphics) { st.no_pipe++; return; }
    if (!vk->ib || !args || !n) { cmd->dbg_skipped++; return; }
    if (n > 1 && stride != 20) {
        static _Atomic int said; if (!said++) RN_LOG("vk: indirect draws with a %u-byte stride: not drawn\n", stride);
        return;
    }
    VkDrawFrame f; Draw d;
    vk_draw_setup(cmd, vk, &f, &d);
    d.indirect = true;
    if (cnt) { count_draw(&d, d.ctx, args, off, cnt, cnt_off, n); return; }
    d.ind = args;
    if (off + 20ull * n > args->size) { static _Atomic int said; if (!said++) RN_LOG("vk: indirect draws past the end of their buffer: not drawn\n"); return; }
    for (uint32_t i = 0; i < n; i++) { d.ind_off = off + 20ull * i; draw(&d); }
}

// ---------------- Indy's MOTOR: vkCmdDispatch / vkCmdDispatchIndirect ----------------
void rn_vk_dispatch(RnCmd *cmd, RnVkState *vk, RnBuffer *ind, uint64_t ind_off, uint32_t gx, uint32_t gy, uint32_t gz) {
    RnSet *sets[RN_SETS];
    for (uint32_t i = 0; i < RN_SETS; i++) sets[i] = PTR(vk->compute_sets[i]);
    {   // debugging: the final pass's constants (its push constant: their device address)
        static const char *want; static int init; if (!init) { want = getenv("RT_RN_PEEK_PUSH"); init = 1; }
        RnPipeline *p = vk->compute;
        static uint64_t last;
        if (want && p && strstr(p->name, want) && rn_now() - last > 1000000000ull) {
            last = rn_now();
            extern const void *rn_bda_peek(uint64_t, uint64_t *);
            uint64_t a = (uint64_t)vk->push[0] | (uint64_t)vk->push[1] << 32, left = 0;
            const uint8_t *m = rn_bda_peek(a, &left);
            static int sets_said;
            for (uint32_t si = 0; si < 2 && sets_said < 2; si++) {   // each image in its sets 0 and 1
                RnSet *set = PTR(vk->compute_sets[si]);
                for (uint32_t k = 0; set && k < set->nslot && k < 16; k++) {
                    RnSlot *sl = &set->slot[k];
                    RnImageView *v = (RnImageView *)sl->obj;
                    bool img = sl->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || sl->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || sl->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    id<MTLTexture> t = img && v && v->magic == RN_VIEW_MAGIC && v->tex ? RN_OBJ(id<MTLTexture>, v->tex) : nil;
                    RN_LOG("peek %s: set %u slot %u type %d: %s %lux%lu fmt %lu swizzle %d%d%d%d%s\n", p->name, si, k, sl->type, t ? "texture" : "-",
                           (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat, t.swizzle.red, t.swizzle.green, t.swizzle.blue, t.swizzle.alpha,
                           t.parentTexture ? " (a view)" : "");
                }
            }
            sets_said++;
            if (!m || left < 200) RN_LOG("peek %s: constants at %llx not readable (push %u dwords)\n", p->name, (unsigned long long)a, vk->push_dwords);
            else {
                const float *f = (const float *)m; const uint32_t *u = (const uint32_t *)m;
                RN_LOG("peek %s: m4 %g %g %g %g m5 %g %g %g flags(m14) 0x%x m15 %g m16..m20 %g %g %g %g %g m12 %d m13 %u m22 %u\n", p->name,
                       f[16], f[17], f[18], f[19], f[20], f[21], f[22], u[41], f[42], f[43], f[44], f[45], f[46], f[47], (int)u[39], u[40], u[49]);
            }
        }
    }
    dispatch_core(cmd, vk->compute, 0, 0, sets, RN_SETS, vk->push, vk->push_dwords, ind, ind_off, gx, gy, gz, 0, 0);
    if (rn_block_views) rn_block_mark(cmd, sets, RN_SETS);
}

void rn_list_check_tick(void) { if (lc_on() && lc_out) list_check_report(); }
